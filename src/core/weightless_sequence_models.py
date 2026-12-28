"""
Weightless Generative Sequence Models (Transformer, RNN, Mamba, Samba)
=====================================================================
Architectural Contracts:
  - Strictly 0 Learned Float Weights (only discrete integer wiring and function IDs).
  - Strictly 0 Float Matrix Multiplications (GEMM) in projections.
  - Autoregressive Causal Next-Token Text Generation.

Four Generative Sequence Architectures Implemented:
1. WeightlessTransformerLM: Causal Multi-Head Self-Attention + Weightless FFN.
2. WeightlessRNNLM: Recurrent hidden state transition cell.
3. WeightlessMambaLM: Selective State-Space Model (S6) with input-dependent gates.
4. WeightlessSambaLM: Hybrid architecture combining Mamba recurrence + Attention.
"""

import sys  # gitleaks:allow
import math
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in [_ROOT, _ROOT / "core", _ROOT / "legacy_wnn", _HERE]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import expressions as ex
from core.conv2d_weightless_network import RELU, NEG_RELU

TANH = ("tanh", ex.X)
NEG_TANH = ("neg", TANH)


def _counts(w: torch.Tensor, fan: int) -> torch.Tensor:
    """Hamilton largest-remainder quota allocation for exact integer connections."""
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


class DiscreteWeightlessProjection(nn.Module):
    """
    Zero-Float Discrete Projection Layer:
    Replaces nn.Linear(n_in, n_out) with integer wiring and symbolic formula banks.
    Inference gathers discrete indices and sums (0 Float GEMMs).
    """
    def __init__(self, n_in: int, n_out: int, fan_in: int = 32, bank: Optional[List] = None):
        super().__init__()
        self.n_in = n_in
        self.n_out = n_out
        self.fan_in = min(fan_in, n_in)
        self.denom = math.sqrt(self.fan_in)

        # Discrete integer state (0 learned float weights!)
        self.register_buffer("wiring", torch.randint(0, n_in, (n_out, self.fan_in), dtype=torch.long))
        self.register_buffer("assign", torch.randint(0, 2, (n_out, self.fan_in), dtype=torch.long))

        self.bank = bank or [ex.X, ex.NEG_X]
        self.scales = [ex.norm_scale(f) for f in self.bank]

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        return self

    def n_edges(self) -> int:
        return self.wiring.numel()

    def stored_float_weights(self) -> int:
        return 0

    def from_weights(self, w: torch.Tensor):
        """Converts continuous weight matrix w [n_out, n_in] into integer counts."""
        import numpy as np
        with torch.no_grad():
            w_cpu = w.detach().cpu()
            c = _counts(w_cpu, self.fan_in).numpy()
            w_sign = (w_cpu < 0).numpy().astype(np.int64)

            wiring_np = np.zeros((self.n_out, self.fan_in), dtype=np.int64)
            assign_np = np.zeros((self.n_out, self.fan_in), dtype=np.int64)

            for j in range(self.n_out):
                nz = np.flatnonzero(c[j])
                cnts = c[j, nz]
                idx_repeated = np.repeat(nz, cnts)
                wiring_np[j] = idx_repeated
                assign_np[j] = w_sign[j, idx_repeated]

            self.wiring.copy_(torch.from_numpy(wiring_np).long().to(self.wiring.device))
            self.assign.copy_(torch.from_numpy(assign_np).long().to(self.assign.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [..., n_in]
        Returns: [..., n_out]
        """
        orig_shape = x.shape
        flat_x = x.reshape(-1, self.n_in)
        N = flat_x.shape[0]

        # Bank evaluation: [N, K, n_in]
        b_outs = torch.stack([
            (ex.evaluate(f, flat_x.clamp(-4.0, 4.0)) / s).clamp(-8.0, 8.0)
            for f, s in zip(self.bank, self.scales)
        ], dim=1)

        # Output neurons gather from discrete wiring (vectorized discrete gathering, 0 float GEMMs)
        b_flat = b_outs.reshape(N, len(self.bank) * self.n_in)
        flat_idx = self.assign * self.n_in + self.wiring
        out = b_flat[:, flat_idx].sum(dim=-1) / self.denom

        out_shape = list(orig_shape[:-1]) + [self.n_out]
        return out.reshape(out_shape)


# =========================================================================
# 1. Weightless Causal Transformer Language Model
# =========================================================================
class WeightlessCausalAttention:
    """
    Causal Multi-Head Attention with Strictly 0 Learned Float Weights.
    Q, K, V and Out projections are discrete weightless layers.
    """
    def __init__(self, d_model: int = 128, n_heads: int = 4, fan_in: int = 32):
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.fan_in = fan_in

        # Projections for Q, K, V and Out
        self.q_proj = DiscreteWeightlessProjection(d_model, d_model, fan_in=fan_in)
        self.k_proj = DiscreteWeightlessProjection(d_model, d_model, fan_in=fan_in)
        self.v_proj = DiscreteWeightlessProjection(d_model, d_model, fan_in=fan_in)
        self.out_proj = DiscreteWeightlessProjection(d_model, d_model, fan_in=fan_in)

    def to(self, device):
        self.q_proj.to(device)
        self.k_proj.to(device)
        self.v_proj.to(device)
        self.out_proj.to(device)
        return self

    def n_edges(self) -> int:
        return self.q_proj.n_edges() + self.k_proj.n_edges() + self.v_proj.n_edges() + self.out_proj.n_edges()

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        """
        x: [B, T, d_model]
        Returns: [B, T, d_model]
        """
        B, T, D = x.shape
        q = self.q_proj.forward(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # [B, H, T, d_k]
        k = self.k_proj.forward(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj.forward(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)  # [B, H, T, T]

        if causal:
            mask = torch.triu(torch.full((T, T), -1e9, device=x.device), diagonal=1)
            scores = scores + mask

        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, v)  # [B, H, T, d_k]

        context = context.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj.forward(context)


class WeightlessTransformerLM:
    """
    Exact Replica of Autoregressive Causal Transformer with 0 Float Weights.
    - Causal Multi-Head Self-Attention (Weightless Projections)
    - Weightless Feedforward Block (RELU Bank)
    - Parameter-Free Layer Normalization & Residuals
    """
    def __init__(self, vocab_size: int = 128, d_model: int = 128, n_heads: int = 4, d_ff: int = 256, fan_in: int = 32, max_len: int = 128, device: str = "cpu"):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.device = torch.device(device)

        # Fixed discrete token & positional codebook (0 learned float weights!)
        g = torch.Generator().manual_seed(42)
        self.tok_codes = (torch.randint(0, 2, (vocab_size, d_model), generator=g) * 2 - 1).float().to(self.device)
        self.pos_codes = (torch.randint(0, 2, (max_len, d_model), generator=g) * 2 - 1).float().to(self.device)

        # Transformer Block 1: Attention
        self.attn = WeightlessCausalAttention(d_model=d_model, n_heads=n_heads, fan_in=fan_in).to(self.device)

        # Transformer Block 2: FFN (Intermediate RELU, Output +x/-x)
        self.ffn_1 = DiscreteWeightlessProjection(d_model, d_ff, fan_in=fan_in, bank=[RELU, NEG_RELU]).to(self.device)
        self.ffn_2 = DiscreteWeightlessProjection(d_ff, d_model, fan_in=fan_in, bank=[ex.X, ex.NEG_X]).to(self.device)

        # Vocabulary Head
        self.lm_head = DiscreteWeightlessProjection(d_model, vocab_size, fan_in=fan_in).to(self.device)

    def to(self, device):
        self.device = torch.device(device)
        self.tok_codes = self.tok_codes.to(self.device)
        self.pos_codes = self.pos_codes.to(self.device)
        self.attn.to(self.device)
        self.ffn_1.to(self.device)
        self.ffn_2.to(self.device)
        self.lm_head.to(self.device)
        return self

    def n_edges(self) -> int:
        return self.attn.n_edges() + self.ffn_1.n_edges() + self.ffn_2.n_edges() + self.lm_head.n_edges()

    def stored_float_weights(self) -> int:
        return 0

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids: [B, T]
        Returns: logits [B, T, vocab_size]
        """
        B, T = token_ids.shape
        assert T <= self.max_len

        # 1. Discrete Embedding + Positional Encoding
        x = (self.tok_codes[token_ids] + self.pos_codes[:T].unsqueeze(0)) / math.sqrt(2)
        x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-5)

        # 2. Causal Multi-Head Self-Attention + Residual + Norm
        attn_out = self.attn.forward(x, causal=True)
        x1 = x + attn_out
        x1 = (x1 - x1.mean(dim=-1, keepdim=True)) / (x1.std(dim=-1, keepdim=True) + 1e-5)

        # 3. Weightless FFN + Residual + Norm
        h_ffn = self.ffn_1.forward(x1)
        h_ffn = (h_ffn - h_ffn.mean(dim=-1, keepdim=True)) / (h_ffn.std(dim=-1, keepdim=True) + 1e-5)
        ffn_out = self.ffn_2.forward(h_ffn)
        x2 = x1 + ffn_out
        x2 = (x2 - x2.mean(dim=-1, keepdim=True)) / (x2.std(dim=-1, keepdim=True) + 1e-5)

        # 4. LM Head (0 Float Weights)
        logits = self.lm_head.forward(x2) * 4.0
        return logits

    def generate(self, prompt_ids: List[int], max_new_tokens: int = 30, temperature: float = 0.8) -> List[int]:
        """Autoregressive next-token generation."""
        generated = list(prompt_ids)
        for _ in range(max_new_tokens):
            inp = torch.tensor([generated[-self.max_len:]], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = self.forward(inp)[0, -1] / max(1e-4, temperature)
                probs = torch.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).item()
                generated.append(next_tok)
        return generated


# =========================================================================
# 2. Weightless Recurrent Neural Network (RNN) Language Model
# =========================================================================
class WeightlessRNNLM:
    """
    Zero-Float Recurrent Neural Network (RNN) Language Model.
    Recurrent hidden state h_t = tanh(norm(W_h [x_t, h_{t-1}])) using discrete integer wiring.
    """
    def __init__(self, vocab_size: int = 128, d_model: int = 128, d_hidden: int = 128, fan_in: int = 32, device: str = "cpu"):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.device = torch.device(device)

        # Fixed discrete token codes
        g = torch.Generator().manual_seed(43)
        self.tok_codes = (torch.randint(0, 2, (vocab_size, d_model), generator=g) * 2 - 1).float().to(self.device)

        # Recurrent transition: reads [x_t, h_{t-1}] -> h_t
        self.rnn_cell = DiscreteWeightlessProjection(d_model + d_hidden, d_hidden, fan_in=fan_in, bank=[TANH, NEG_TANH]).to(self.device)

        # Vocabulary Head
        self.lm_head = DiscreteWeightlessProjection(d_hidden, vocab_size, fan_in=fan_in).to(self.device)

    def to(self, device):
        self.device = torch.device(device)
        self.tok_codes = self.tok_codes.to(self.device)
        self.rnn_cell.to(self.device)
        self.lm_head.to(self.device)
        return self

    def n_edges(self) -> int:
        return self.rnn_cell.n_edges() + self.lm_head.n_edges()

    def stored_float_weights(self) -> int:
        return 0

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids: [B, T]
        Returns: logits [B, T, vocab_size]
        """
        B, T = token_ids.shape
        x = self.tok_codes[token_ids]  # [B, T, d_model]

        h = torch.zeros((B, self.d_hidden), device=self.device)
        all_logits = []

        for t in range(T):
            u_t = torch.cat([x[:, t], h], dim=-1)
            h_next = self.rnn_cell.forward(u_t)
            h = (h_next - h_next.mean(dim=-1, keepdim=True)) / (h_next.std(dim=-1, keepdim=True) + 1e-5)
            logits_t = self.lm_head.forward(h) * 4.0
            all_logits.append(logits_t.unsqueeze(1))

        return torch.cat(all_logits, dim=1)

    def generate(self, prompt_ids: List[int], max_new_tokens: int = 30, temperature: float = 0.8) -> List[int]:
        generated = list(prompt_ids)
        h = torch.zeros((1, self.d_hidden), device=self.device)

        # Warm up hidden state on prompt
        for tok in prompt_ids:
            x_t = self.tok_codes[tok].unsqueeze(0)
            u_t = torch.cat([x_t, h], dim=-1)
            h = self.rnn_cell.forward(u_t)
            h = (h - h.mean(dim=-1, keepdim=True)) / (h.std(dim=-1, keepdim=True) + 1e-5)

        for _ in range(max_new_tokens):
            logits = self.lm_head.forward(h)[0] / max(1e-4, temperature)
            probs = torch.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1).item()
            generated.append(next_tok)

            x_t = self.tok_codes[next_tok].unsqueeze(0)
            u_t = torch.cat([x_t, h], dim=-1)
            h = self.rnn_cell.forward(u_t)
            h = (h - h.mean(dim=-1, keepdim=True)) / (h.std(dim=-1, keepdim=True) + 1e-5)

        return generated


# =========================================================================
# 3. Weightless Mamba (Selective State-Space Model / S6 Equivalent)
# =========================================================================
class WeightlessMambaLM:
    """
    Zero-Float Selective State-Space (Mamba / S6) Language Model.
    Linear state-space recurrence h_t = A h_{t-1} + B_t x_t, y_t = C_t h_t
    where B(x), C(x), Delta(x) are input-dependent selective projections with 0 float weights.
    """
    def __init__(self, vocab_size: int = 128, d_model: int = 128, d_state: int = 16, fan_in: int = 32, device: str = "cpu"):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_state = d_state
        self.device = torch.device(device)

        # Fixed discrete token codes
        g = torch.Generator().manual_seed(44)
        self.tok_codes = (torch.randint(0, 2, (vocab_size, d_model), generator=g) * 2 - 1).float().to(self.device)

        # Diagonal state matrix A: fixed log-spaced decay parameters (not learned float weights!)
        self.A_log = torch.arange(1, d_state + 1, dtype=torch.float32, device=self.device)

        # Selective Input Projections: B(x) and C(x)
        self.proj_B = DiscreteWeightlessProjection(d_model, d_state, fan_in=fan_in).to(self.device)
        self.proj_C = DiscreteWeightlessProjection(d_model, d_state, fan_in=fan_in).to(self.device)
        self.proj_Delta = DiscreteWeightlessProjection(d_model, d_model, fan_in=fan_in).to(self.device)

        # Output projection
        self.lm_head = DiscreteWeightlessProjection(d_model, vocab_size, fan_in=fan_in).to(self.device)

    def to(self, device):
        self.device = torch.device(device)
        self.tok_codes = self.tok_codes.to(self.device)
        self.A_log = self.A_log.to(self.device)
        self.proj_B.to(self.device)
        self.proj_C.to(self.device)
        self.proj_Delta.to(self.device)
        self.lm_head.to(self.device)
        return self

    def n_edges(self) -> int:
        return self.proj_B.n_edges() + self.proj_C.n_edges() + self.proj_Delta.n_edges() + self.lm_head.n_edges()

    def stored_float_weights(self) -> int:
        return 0

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids: [B, T]
        Returns: logits [B, T, vocab_size]
        """
        B, T = token_ids.shape
        x = self.tok_codes[token_ids]  # [B, T, d_model]

        # Selective Gates (0 float weights in projections)
        B_gate = self.proj_B.forward(x)       # [B, T, d_state]
        C_gate = self.proj_C.forward(x)       # [B, T, d_state]
        delta = F.softplus(self.proj_Delta.forward(x)) # [B, T, d_model]

        # Recurrent state h: [B, d_model, d_state]
        h = torch.zeros((B, self.d_model, self.d_state), device=self.device)
        all_logits = []

        for t in range(T):
            # Discretize continuous state decay: A_bar = exp(-delta_t * A)
            # delta[:, t]: [B, d_model, 1]
            # A_log: [1, 1, d_state]
            A_bar = torch.exp(-delta[:, t, :, None] * self.A_log[None, None, :]) # [B, d_model, d_state]
            B_bar = delta[:, t, :, None] * B_gate[:, t, None, :]                # [B, d_model, d_state]

            # Linear state update: h_t = A_bar * h_{t-1} + B_bar * x_t
            h = A_bar * h + B_bar * x[:, t, :, None]

            # Output: y_t = sum_n C_{t, n} * h_{t, :, n}
            y_t = (h * C_gate[:, t, None, :]).sum(dim=-1) # [B, d_model]
            y_norm = (y_t - y_t.mean(dim=-1, keepdim=True)) / (y_t.std(dim=-1, keepdim=True) + 1e-5)

            logits_t = self.lm_head.forward(y_norm) * 4.0
            all_logits.append(logits_t.unsqueeze(1))

        return torch.cat(all_logits, dim=1)

    def generate(self, prompt_ids: List[int], max_new_tokens: int = 30, temperature: float = 0.8) -> List[int]:
        generated = list(prompt_ids)
        for _ in range(max_new_tokens):
            inp = torch.tensor([generated], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = self.forward(inp)[0, -1] / max(1e-4, temperature)
                probs = torch.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).item()
                generated.append(next_tok)
        return generated


# =========================================================================
# 4. Weightless Samba (Hybrid Mamba + Attention Language Model)
# =========================================================================
class WeightlessSambaLM:
    """
    Zero-Float Samba Architecture (Hybrid Mamba + Multi-Head Attention).
    Layer 1: Weightless Mamba (Selective State Space for linear time compression).
    Layer 2: Weightless Causal Self-Attention (Exact associative sequence memory).
    0 Learned Float Weights throughout.
    """
    def __init__(self, vocab_size: int = 128, d_model: int = 128, n_heads: int = 4, d_state: int = 16, fan_in: int = 32, max_len: int = 128, device: str = "cpu"):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.device = torch.device(device)

        # Fixed discrete token & positional codebook
        g = torch.Generator().manual_seed(45)
        self.tok_codes = (torch.randint(0, 2, (vocab_size, d_model), generator=g) * 2 - 1).float().to(self.device)
        self.pos_codes = (torch.randint(0, 2, (max_len, d_model), generator=g) * 2 - 1).float().to(self.device)

        # 1. Mamba Selective SSM Layer
        self.mamba = WeightlessMambaLM(vocab_size=vocab_size, d_model=d_model, d_state=d_state, fan_in=fan_in, device=device)

        # 2. Causal Attention Layer
        self.attn = WeightlessCausalAttention(d_model=d_model, n_heads=n_heads, fan_in=fan_in).to(self.device)

        # Final Vocabulary Head
        self.lm_head = DiscreteWeightlessProjection(d_model, vocab_size, fan_in=fan_in).to(self.device)

    def to(self, device):
        self.device = torch.device(device)
        self.tok_codes = self.tok_codes.to(self.device)
        self.pos_codes = self.pos_codes.to(self.device)
        self.mamba.to(self.device)
        self.attn.to(self.device)
        self.lm_head.to(self.device)
        return self

    def n_edges(self) -> int:
        return self.mamba.n_edges() + self.attn.n_edges() + self.lm_head.n_edges()

    def stored_float_weights(self) -> int:
        return 0

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T = token_ids.shape
        x = (self.tok_codes[token_ids] + self.pos_codes[:T].unsqueeze(0)) / math.sqrt(2)
        x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-5)

        # Layer 1: Mamba State-Space update
        B_gate = self.mamba.proj_B.forward(x)
        C_gate = self.mamba.proj_C.forward(x)
        delta = F.softplus(self.mamba.proj_Delta.forward(x))

        h = torch.zeros((B, self.d_model, self.mamba.d_state), device=self.device)
        mamba_outs = []
        for t in range(T):
            A_bar = torch.exp(-delta[:, t, :, None] * self.mamba.A_log[None, None, :])
            B_bar = delta[:, t, :, None] * B_gate[:, t, None, :]
            h = A_bar * h + B_bar * x[:, t, :, None]
            y_t = (h * C_gate[:, t, None, :]).sum(dim=-1)
            mamba_outs.append(y_t.unsqueeze(1))

        h_mamba = torch.cat(mamba_outs, dim=1)
        x1 = x + h_mamba
        x1 = (x1 - x1.mean(dim=-1, keepdim=True)) / (x1.std(dim=-1, keepdim=True) + 1e-5)

        # Layer 2: Causal Attention update
        h_attn = self.attn.forward(x1, causal=True)
        x2 = x1 + h_attn
        x2 = (x2 - x2.mean(dim=-1, keepdim=True)) / (x2.std(dim=-1, keepdim=True) + 1e-5)

        # Vocabulary Logits
        return self.lm_head.forward(x2) * 4.0

    def generate(self, prompt_ids: List[int], max_new_tokens: int = 30, temperature: float = 0.8) -> List[int]:
        generated = list(prompt_ids)
        for _ in range(max_new_tokens):
            inp = torch.tensor([generated[-self.max_len:]], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = self.forward(inp)[0, -1] / max(1e-4, temperature)
                probs = torch.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).item()
                generated.append(next_tok)
        return generated
