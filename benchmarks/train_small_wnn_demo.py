"""
Local Small Model Training & WNN Conversion Demo (MNIST 784 -> 128 -> 10)
========================================================================
1. Trains a small continuous MLP on MNIST (60k train / 10k test).
2. Converts it to:
   (a) Scaled Integer WNN (8-bit & 4-bit)
   (b) Pure Discrete Hamilton-Quota WNN (0 matrix float weights)
3. Runs post-training calibration (1D per-neuron alpha + KL distillation)
   and reports accuracy, memory footprint, and training time.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MNIST_PATH = r"D:\AnkurProjects\CustomNetwork\CustomNetwork\CustomNeuralNetwork\MathematicalWeighlessNetwork\data_cache\mnist.npz"


def hamilton_counts(w: torch.Tensor, fan: int) -> torch.Tensor:
    a = w.abs()
    share = a / a.sum(1, keepdim=True).clamp_min(1e-12) * fan
    base = share.floor()
    rest = (fan - base.sum(1)).long()
    frac = share - base
    order = frac.argsort(1, descending=True)
    bonus = torch.zeros_like(base)
    for j in range(len(w)):
        bonus[j, order[j, :rest[j]]] = 1
    return (base + bonus).long()


class DiscreteLinearWNN(nn.Module):
    def __init__(self, linear: nn.Linear, fan_in: int = 64, calibrate_alpha: bool = True):
        super().__init__()
        w = linear.weight.data.cpu()
        self.out_features, self.in_features = w.shape
        self.fan_in = min(fan_in, self.in_features)
        c = hamilton_counts(w, self.fan_in).numpy()
        w_sign = (w < 0).numpy()

        wiring = np.zeros((self.out_features, self.fan_in), dtype=np.int64)
        assign = np.ones((self.out_features, self.fan_in), dtype=np.float32)
        for j in range(self.out_features):
            nz = np.flatnonzero(c[j])
            idx = np.repeat(nz, c[j, nz])
            wiring[j] = idx
            assign[j] = np.where(w_sign[j, idx], -1.0, 1.0)

        self.register_buffer("wiring", torch.from_numpy(wiring))
        self.register_buffer("assign", torch.from_numpy(assign))
        # Initialize 1D per-neuron scale from L1 row norm / fan_in
        init_alpha = w.abs().sum(dim=1) / float(self.fan_in)
        if calibrate_alpha:
            self.alpha = nn.Parameter(init_alpha)
        else:
            self.register_buffer("alpha", init_alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gathered = x[:, self.wiring]              # [B, out, fan_in]
        raw = (gathered * self.assign).sum(dim=2) # [B, out] (0 dense GEMMs)
        return raw * self.alpha


class ScaledIntLinear(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int = 8):
        super().__init__()
        w = linear.weight.data.float()
        max_val = float(2 ** (bits - 1) - 1)
        scale = (w.abs().amax(dim=1, keepdim=True) / max_val).clamp_min(1e-8)
        w_int = (w / scale).round().clamp(-max_val, max_val).to(torch.int8)
        self.register_buffer("w_int", w_int)
        self.register_buffer("alpha", scale.squeeze(1))
        self.bits = bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.w_int.float().T) * self.alpha


def eval_acc(model, x, y):
    model.eval()
    with torch.no_grad():
        preds = model(x).argmax(dim=1)
        return (preds == y).float().mean().item() * 100.0


def main():
    d = np.load(MNIST_PATH)
    x_tr = torch.from_numpy(d["x_train"].reshape(-1, 784).astype(np.float32) / 255.0)
    y_tr = torch.from_numpy(d["y_train"].astype(np.int64))
    x_te = torch.from_numpy(d["x_test"].reshape(-1, 784).astype(np.float32) / 255.0)
    y_te = torch.from_numpy(d["y_test"].astype(np.int64))

    # 1. Train continuous MLP teacher
    teacher = nn.Sequential(nn.Linear(784, 128, bias=False), nn.ReLU(), nn.Linear(128, 10, bias=False))
    opt = torch.optim.Adam(teacher.parameters(), lr=3e-3)
    t0 = time.perf_counter()
    for ep in range(5):
        perm = torch.randperm(len(x_tr))
        for i in range(0, len(x_tr), 512):
            idx = perm[i:i + 512]
            loss = F.cross_entropy(teacher(x_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    t_train = time.perf_counter() - t0
    acc_teacher = eval_acc(teacher, x_te, y_te)
    fp32_kb = sum(p.numel() * 4 for p in teacher.parameters()) / 1024.0
    print(f"[1] Continuous FP32 Teacher (5 epochs in {t_train:.2f}s): Test Acc = {acc_teacher:.2f}% | RAM = {fp32_kb:.1f} KB")

    # 2. Scaled Integer WNN (8-bit & 4-bit, zero-shot)
    for bits in (8, 4):
        m_int = nn.Sequential(ScaledIntLinear(teacher[0], bits), nn.ReLU(), ScaledIntLinear(teacher[2], bits))
        acc_int = eval_acc(m_int, x_te, y_te)
        int_kb = sum(l.w_int.numel() * (bits / 8.0) + l.alpha.numel() * 4 for l in m_int if isinstance(l, ScaledIntLinear)) / 1024.0
        print(f"[2] ScaledInt WNN ({bits}-bit, zero-shot): Test Acc = {acc_int:.2f}% | RAM = {int_kb:.1f} KB ({fp32_kb/int_kb:.1f}x smaller)")

    # 3. Pure Discrete Hamilton-Quota WNN (fan_in=64)
    wnn = nn.Sequential(
        DiscreteLinearWNN(teacher[0], fan_in=64, calibrate_alpha=True),
        nn.ReLU(),
        DiscreteLinearWNN(teacher[2], fan_in=64, calibrate_alpha=True),
    )
    acc_before = eval_acc(wnn, x_te, y_te)
    print(f"[3] Discrete Hamilton WNN (fan_in=64, BEFORE post-training): Test Acc = {acc_before:.2f}%")

    # 4. Post-training calibration of 1D alpha via KL distillation (2 epochs, only 138 scalars!)
    opt_cal = torch.optim.Adam(wnn.parameters(), lr=2e-2)
    t1 = time.perf_counter()
    for ep in range(3):
        perm = torch.randperm(len(x_tr))
        for i in range(0, len(x_tr), 512):
            idx = perm[i:i + 512]
            with torch.no_grad():
                t_probs = F.softmax(teacher(x_tr[idx]), dim=-1)
            loss = F.kl_div(F.log_softmax(wnn(x_tr[idx]), dim=-1), t_probs, reduction="batchmean")
            opt_cal.zero_grad()
            loss.backward()
            opt_cal.step()
    t_cal = time.perf_counter() - t1
    acc_after = eval_acc(wnn, x_te, y_te)
    print(f"[4] Discrete Hamilton WNN (AFTER 3-epoch 1D alpha KL calibration in {t_cal:.2f}s): Test Acc = {acc_after:.2f}% (+{acc_after - acc_before:.2f}%)")


if __name__ == "__main__":
    main()
