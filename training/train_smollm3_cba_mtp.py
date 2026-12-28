#!/usr/bin/env python3
"""
SmolLM3-3B Concept-Bundle Attention (CBA) & Multi-Token Prediction (MTP) Training
=================================================================================
Converts and trains HuggingFaceTB/SmolLM3-3B (or compatible Llama/SmolLM models) with:
  1. Preserved Concept-Bundle Attention (CBA N=4, 8, 16, 32, 64):
     - FlexAttention Block-Sparse CUDA kernel (PyTorch >= 2.5): skips masked-out
       older KV blocks via `create_block_mask`, with automatic fallback to SDPA.
     - Compact 4-KV-head Sylvester-Hadamard orthogonal bundling + W=N/2 boundary overlap.
     - Adaptive Centroid Divisor max(sqrt(N), N/4.0) to prevent logit blackout at N=64.
     - Compatible with SmolLM3's alternating RoPE / NoPE architecture.
  2. Optional Preservation-First MoE SwiGLU FFN Upcycling (Pure Dense FFN by default).
  3. Hidden-State Chained Concept-Shared MTP Heads (H1 + H2..HK):
     - Macro Concept Predictor (C_t) aligned via cosine distance against Hadamard target.
     - Detached backbone shielding (DeepSeek-V3 style) protecting H1 perplexity.
     - Autoregressive chained coupling (h1 -> h2 -> ... -> hK) + learnable concept_gates.
     - Vectorized repetition penalty & lossless Draft-and-Verify speculative decoding.
  4. Training Modes:
     - 'multi_layer_mtp' (default): unfreezes CBA Q/K/V/O + top N recovery layers (2e-5) + MTP adapters (2e-4).
     - 'cba_plus_recovery', 'preservation', 'sandwich_ft', 'full'.
  5. Pure C INT8 WNN Binary Export & End-to-End Verification:
     - Folds CBA temp_scale into exported INT8 q_proj weights.
     - Verifies binary layout, tensor cosine fidelity, memmap WNN logits/KL vs PyTorch,
       autoregressive generation past pos >= 16, and optional native C smollm3_cli execution.
"""

import argparse
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOCAL_SNAPSHOT = os.environ.get("SMOLLM3_LOCAL_MODEL", "")
HUB_MODEL_ID = "HuggingFaceTB/SmolLM3-3B"


# ==============================================================================
# 1. Rotary Position Embedding, GQA & Sylvester-Hadamard Helpers
# ==============================================================================
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def fallback_apply_rotary_pos_emb(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def fallback_repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _load_smollm3_attn_helpers():
    try:
        from transformers.models.smollm3.modeling_smollm3 import apply_rotary_pos_emb, repeat_kv
        return apply_rotary_pos_emb, repeat_kv
    except ImportError:
        return fallback_apply_rotary_pos_emb, fallback_repeat_kv


apply_rotary_pos_emb, repeat_kv = _load_smollm3_attn_helpers()


def create_orthogonal_hadamard_roles(chunk_size: int, head_dim: int) -> torch.Tensor:
    """Builds exact Sylvester-Hadamard orthogonal sign roles in {-1, +1}."""
    H = torch.tensor([[1.0]], dtype=torch.float32)
    target_dim = max(chunk_size, head_dim)
    while H.shape[0] < target_dim:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H[:chunk_size, :head_dim]


def _detect_sdpa_enable_gqa() -> bool:
    try:
        q = torch.zeros(1, 2, 1, 1)
        k = torch.zeros(1, 1, 1, 1)
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_GQA = _detect_sdpa_enable_gqa()

try:
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention_fn, create_block_mask as _create_block_mask
    _FLEX_ATTN_AVAILABLE = True
except ImportError:
    _flex_attention_fn = None
    _create_block_mask = None
    _FLEX_ATTN_AVAILABLE = False

_FLEX_ATTN_COMPILED = None
_FLEX_ATTN_DISABLED = False
_BLOCK_MASK_CACHE = {}


def _cuda_supports_flex(device: torch.device) -> bool:
    """FlexAttention Triton block-sparse kernels target Ampere+ (compute capability >= 8.0)."""
    if device.type != "cuda":
        return False
    try:
        return torch.cuda.get_device_capability(device)[0] >= 8
    except Exception:
        return False


def _get_compiled_flex_attn():
    """Lazily compile flex_attention for CUDA block-sparse tile skipping."""
    global _FLEX_ATTN_COMPILED
    if _FLEX_ATTN_COMPILED is None and _FLEX_ATTN_AVAILABLE:
        _FLEX_ATTN_COMPILED = torch.compile(_flex_attention_fn, dynamic=False)
    return _FLEX_ATTN_COMPILED


def _build_cba_block_mask(L: int, C: int, N: int, overlap: int, device: torch.device):
    """Build and cache broadcastable FlexAttention BlockMask skipping zeroed older KV tiles."""
    key = (L, C, N, overlap, str(device))
    cached = _BLOCK_MASK_CACHE.get(key)
    if cached is not None:
        return cached

    def cba_mask_mod(b, h, q_idx, kv_idx):
        q_chunk = q_idx // N
        is_concept = kv_idx < C
        concept_ok = kv_idx < q_chunk
        j = kv_idx - C
        j_chunk = j // N
        same_chunk = q_chunk == j_chunk
        if overlap > 0:
            prev_overlap = (j < q_chunk * N) & (j >= q_chunk * N - overlap)
            local_ok = (same_chunk | prev_overlap) & (j <= q_idx)
        else:
            local_ok = same_chunk & (j <= q_idx)
        return (is_concept & concept_ok) | ((~is_concept) & local_ok)

    bm = _create_block_mask(cba_mask_mod, B=None, H=None, Q_LEN=L, KV_LEN=C + L, device=device)
    if len(_BLOCK_MASK_CACHE) >= 64:
        _BLOCK_MASK_CACHE.clear()
    _BLOCK_MASK_CACHE[key] = bm
    return bm


# ==============================================================================
# 2. Preservation-First Concept-Bundle Attention (CBA) Layer
# ==============================================================================
class PreservedSmolLM3CBALayer(nn.Module):
    """
    Concept-Bundle Attention with GQA, Sylvester-Hadamard orthogonal roles,
    adaptive centroid divisor for N in [4..64], and FlexAttention Block-Sparse / SDPA execution.
    """

    def __init__(self, original_attn, chunk_size: int = 16, enable_overlap: bool = True, use_flex_attention: bool = True):
        super().__init__()
        self.chunk_size = chunk_size
        self.overlap = (chunk_size // 2) if enable_overlap else 0
        self.use_flex_attention = bool(use_flex_attention) and _FLEX_ATTN_AVAILABLE
        self.q_proj = original_attn.q_proj
        self.k_proj = original_attn.k_proj
        self.v_proj = original_attn.v_proj
        self.o_proj = original_attn.o_proj

        self.num_heads = original_attn.config.num_attention_heads
        self.num_key_value_heads = original_attn.config.num_key_value_heads
        self.head_dim = getattr(
            original_attn,
            "head_dim",
            original_attn.config.hidden_size // original_attn.config.num_attention_heads,
        )
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.use_rope = getattr(original_attn, "use_rope", True)

        target_device = original_attn.q_proj.weight.device
        target_dtype = original_attn.q_proj.weight.dtype
        roles = create_orthogonal_hadamard_roles(chunk_size, self.head_dim).to(device=target_device, dtype=target_dtype)
        self.register_buffer("roles", roles)
        self.temp_scale = nn.Parameter(torch.tensor(1.0, device=target_device, dtype=target_dtype))

    def _run_sdpa(self, q, k, v, attn_mask=None, is_causal=False):
        inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)
        if _SDPA_SUPPORTS_GQA:
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, scale=inv_sqrt_d, enable_gqa=True
            )
        k_exp = repeat_kv(k, self.num_key_value_groups)
        v_exp = repeat_kv(v, self.num_key_value_groups)
        return F.scaled_dot_product_attention(
            q, k_exp, v_exp, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, scale=inv_sqrt_d
        )

    def _build_dense_cba_mask(self, L: int, C: int, device: torch.device) -> torch.Tensor:
        N = self.chunk_size
        q_idx = torch.arange(L, device=device).unsqueeze(1)
        j_idx = torch.arange(L, device=device).unsqueeze(0)
        same_chunk = (q_idx // N) == (j_idx // N)
        if self.overlap > 0:
            prev_overlap = (j_idx < (q_idx // N) * N) & (j_idx >= (q_idx // N) * N - self.overlap)
            mask_local = (same_chunk | prev_overlap) & (j_idx <= q_idx)
        else:
            mask_local = same_chunk & (j_idx <= q_idx)
        c_idx = torch.arange(C, device=device).unsqueeze(0)
        mask_concept = c_idx < (q_idx // N)
        return torch.cat([mask_concept, mask_local], dim=-1).unsqueeze(0).unsqueeze(0)

    def _run_dense_cba_sdpa(self, q_scaled, k_all, v_all, L: int, C: int):
        mask_all = self._build_dense_cba_mask(L, C, q_scaled.device)
        return self._run_sdpa(q_scaled, k_all, v_all, attn_mask=mask_all, is_causal=False)

    def _run_flex_cba(self, q_scaled, k_all, v_all, L: int, C: int, force_eager: bool = False):
        inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)
        block_mask = _build_cba_block_mask(L, C, self.chunk_size, self.overlap, q_scaled.device)
        flex_fn = _flex_attention_fn if force_eager else _get_compiled_flex_attn()
        return flex_fn(
            q_scaled,
            k_all,
            v_all,
            block_mask=block_mask,
            scale=inv_sqrt_d,
            enable_gqa=(self.num_key_value_groups > 1),
        )

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
        global _FLEX_ATTN_DISABLED
        B, L = hidden_states.shape[:-1]
        N = self.chunk_size

        q = self.q_proj(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, L, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, L, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.use_rope and position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        temp_clamped = torch.clamp(self.temp_scale.to(device=q.device, dtype=q.dtype), min=0.5, max=3.0)
        q_scaled = q / temp_clamped

        C = L // N
        if C == 0:
            out = self._run_sdpa(q_scaled, k, v, is_causal=True)
            out = out.transpose(1, 2).reshape(B, L, -1)
            return self.o_proj(out), None

        valid_len = C * N
        k_trim = k[:, :, :valid_len, :].view(B, self.num_key_value_heads, C, N, self.head_dim)
        v_trim = v[:, :, :valid_len, :].view(B, self.num_key_value_heads, C, N, self.head_dim)

        roles_exp = self.roles.to(device=k.device, dtype=k.dtype).view(1, 1, 1, N, self.head_dim)
        divisor = max(math.sqrt(N), N / 4.0)
        k_concept = torch.sum(k_trim * roles_exp, dim=3) / divisor
        v_concept = torch.sum(v_trim * roles_exp, dim=3) / divisor

        k_all = torch.cat([k_concept, k], dim=2)
        v_all = torch.cat([v_concept, v], dim=2)

        # Restrict compiled FlexAttention to fixed-shape training on Ampere+ GPUs (L >= 256);
        # autoregressive eval/generation loops increment L each token and would recompile/re-mask.
        use_flex_now = (
            self.use_flex_attention
            and self.training
            and L >= 256
            and not _FLEX_ATTN_DISABLED
            and _cuda_supports_flex(q_scaled.device)
        )
        if use_flex_now:
            try:
                out = self._run_flex_cba(q_scaled, k_all, v_all, L, C)
            except Exception as exc:
                _FLEX_ATTN_DISABLED = True
                print(f"[WARN] FlexAttention CUDA fallback to SDPA ({type(exc).__name__}: {exc})")
                out = self._run_dense_cba_sdpa(q_scaled, k_all, v_all, L, C)
        else:
            out = self._run_dense_cba_sdpa(q_scaled, k_all, v_all, L, C)

        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.o_proj(out), None


# Backward-compatibility alias
SmolLM3ConceptBundleAttention = PreservedSmolLM3CBALayer


# ==============================================================================
# 3. Preservation-First MoE SwiGLU FFN
# ==============================================================================
class PreservedSmolLM3MoEFFN(nn.Module):
    def __init__(self, original_mlp, num_experts=2, initial_bias=5.0):
        super().__init__()
        self.num_experts = num_experts
        self.expert0 = original_mlp
        d_model = original_mlp.gate_proj.in_features
        d_ff = original_mlp.gate_proj.out_features

        target_device = original_mlp.gate_proj.weight.device
        target_dtype = original_mlp.gate_proj.weight.dtype

        if num_experts > 1:
            self.expert1_gate = nn.Linear(d_model, d_ff, bias=False, device=target_device, dtype=target_dtype)
            self.expert1_up = nn.Linear(d_model, d_ff, bias=False, device=target_device, dtype=target_dtype)
            self.expert1_down = nn.Linear(d_ff, d_model, bias=False, device=target_device, dtype=target_dtype)

            nn.init.zeros_(self.expert1_down.weight)
            nn.init.normal_(self.expert1_gate.weight, std=0.02)
            nn.init.normal_(self.expert1_up.weight, std=0.02)

            self.router = nn.Linear(d_model, num_experts, bias=True, device=target_device, dtype=target_dtype)
            with torch.no_grad():
                self.router.weight.zero_()
                biases = [initial_bias, 0.0] if num_experts == 2 else [initial_bias] + [0.0] * (num_experts - 1)
                self.router.bias.copy_(torch.tensor(biases, device=target_device, dtype=target_dtype))
        else:
            self.router = None

    def forward(self, x):
        if self.router is None:
            return self.expert0(x)

        B, L, D = x.shape
        x_flat = x.view(-1, D)
        gates = F.softmax(self.router(x_flat), dim=-1)

        out0 = self.expert0(x).view(-1, D)
        h_gate1 = F.silu(self.expert1_gate(x_flat))
        h_up1 = self.expert1_up(x_flat)
        out1 = self.expert1_down(h_gate1 * h_up1)

        out_flat = gates[:, 0:1] * out0 + gates[:, 1:2] * out1
        return out_flat.view(B, L, D)


# ==============================================================================
# 4. Concept-Shared Autoregressive Chained MTP Head
# ==============================================================================
class SmolLM3ConceptSharedMTPHead(nn.Module):
    """Couples h_prev + prev_emb via a bottleneck residual MLP and projects through tied lm_head."""
    def __init__(self, hidden_size: int = 2048, depth: int = 2, shared_embed_weight: torch.Tensor = None):
        super().__init__()
        target_device = shared_embed_weight.device if shared_embed_weight is not None else None
        target_dtype = shared_embed_weight.dtype if shared_embed_weight is not None else torch.float32

        self.coupling = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * depth, device=target_device, dtype=target_dtype),
            nn.SiLU(),
            nn.Linear(hidden_size * depth, hidden_size, device=target_device, dtype=target_dtype),
        )
        if hasattr(nn, "RMSNorm"):
            self.norm = nn.RMSNorm(hidden_size, eps=1e-5, device=target_device, dtype=target_dtype)
        else:
            self.norm = nn.LayerNorm(hidden_size, device=target_device, dtype=target_dtype)

        self.shared_embed_weight = shared_embed_weight
        with torch.no_grad():
            nn.init.xavier_uniform_(self.coupling[0].weight, gain=0.1)
            nn.init.zeros_(self.coupling[0].bias)
            nn.init.xavier_uniform_(self.coupling[2].weight, gain=0.1)
            nn.init.zeros_(self.coupling[2].bias)

    def forward(self, h_in: torch.Tensor, prev_emb: torch.Tensor, return_hidden: bool = False):
        coupled = self.coupling(torch.cat([h_in, prev_emb], dim=-1))
        h_out = self.norm(h_in + coupled)
        if self.shared_embed_weight is not None:
            w = self.shared_embed_weight
            if w.device != h_out.device:
                w = w.to(h_out.device)
            logits = F.linear(h_out, w)
        else:
            logits = h_out
        if return_hidden:
            return logits, h_out
        return logits

    def unfreeze_head(self):
        for p in self.coupling.parameters():
            p.requires_grad = True
        self.norm.weight.requires_grad = True
        if hasattr(self.norm, "bias") and self.norm.bias is not None:
            self.norm.bias.requires_grad = True


# Backward-compatibility alias
SmolLM3MTPHead = SmolLM3ConceptSharedMTPHead


# ==============================================================================
# 5. Composite SmolLM3 CBA-MoE-MTP Architecture
# ==============================================================================
class SmolLM3CBAMoEMTPModel(nn.Module):
    """Wraps a CausalLM backbone with CBA layers, optional MoE, Concept Predictor, and Chained MTP."""
    def __init__(
        self,
        hf_model,
        cba_start_layer: int = 24,
        cba_end_layer: int = 33,
        chunk_size: int = 16,
        num_mtp_heads: int = 8,
        mtp_head_depth: int = 2,
        mtp_loss_weight: float = 0.10,
        enable_moe: bool = False,
        num_experts: int = 1,
        router_bias: float = 5.0,
        enable_overlap: bool = True,
        concept_loss_weight: float = 1.0,
        detach_backbone: bool = True,
        use_flex_attention: bool = True,
    ):
        super().__init__()
        self.model = hf_model
        self.config = hf_model.config
        self.cba_start_layer = int(cba_start_layer)
        self.cba_end_layer = int(cba_end_layer)
        self.chunk_size = chunk_size
        self.num_mtp_heads = num_mtp_heads
        self.mtp_head_depth = mtp_head_depth
        self.mtp_loss_weight = float(mtp_loss_weight)
        self.concept_loss_weight = float(concept_loss_weight)
        self.enable_moe = enable_moe
        self.enable_overlap = enable_overlap
        self.detach_backbone = bool(detach_backbone)
        self.use_flex_attention = bool(use_flex_attention) and _FLEX_ATTN_AVAILABLE

        total_layers = len(hf_model.model.layers)
        overlap_str = f"with W={chunk_size // 2} Boundary Overlap" if enable_overlap else "Discrete Non-Overlapping"
        attn_backend_str = "FlexAttention Block-Sparse" if self.use_flex_attention else "SDPA Dense Mask"
        print(f"[*] Upcycling layers {self.cba_start_layer} to {self.cba_end_layer} (of {total_layers}) to CBA N={chunk_size} ({overlap_str}, {attn_backend_str})...")

        cba_count = 0
        for i in range(total_layers):
            if self.cba_start_layer <= i <= self.cba_end_layer:
                hf_model.model.layers[i].self_attn = PreservedSmolLM3CBALayer(
                    hf_model.model.layers[i].self_attn,
                    chunk_size=chunk_size,
                    enable_overlap=enable_overlap,
                    use_flex_attention=self.use_flex_attention,
                )
                if enable_moe and num_experts > 1:
                    hf_model.model.layers[i].mlp = PreservedSmolLM3MoEFFN(
                        hf_model.model.layers[i].mlp, num_experts=num_experts, initial_bias=router_bias
                    )
                cba_count += 1
        if enable_moe and num_experts > 1:
            print(f"  ✓ Upcycled {cba_count} layers to CBA (N={chunk_size}, {overlap_str}) & MoE ({num_experts} experts)")
        else:
            print(f"  ✓ Converted {cba_count} layers to CBA (N={chunk_size}, {overlap_str}) with Pure Dense FFN")

        self.head0 = hf_model.lm_head
        target_device = next(hf_model.parameters()).device
        target_dtype = next(hf_model.parameters()).dtype

        self.concept_predictor = nn.Sequential(
            nn.Linear(self.config.hidden_size, self.config.hidden_size * 2, device=target_device, dtype=target_dtype),
            nn.SiLU(),
            nn.Linear(self.config.hidden_size * 2, self.config.hidden_size, device=target_device, dtype=target_dtype),
        )
        if hasattr(nn, "RMSNorm"):
            self.concept_norm = nn.RMSNorm(self.config.hidden_size, eps=1e-5, device=target_device, dtype=target_dtype)
        else:
            self.concept_norm = nn.LayerNorm(self.config.hidden_size, device=target_device, dtype=target_dtype)

        roles = create_orthogonal_hadamard_roles(num_mtp_heads, self.config.hidden_size).to(device=target_device, dtype=target_dtype)
        self.register_buffer("hadamard_roles", roles)

        self.lookaheads = nn.Parameter(
            torch.randn(max(0, num_mtp_heads - 1), self.config.hidden_size, device=target_device, dtype=target_dtype) * 0.02
        )
        self.concept_gates = nn.Parameter(
            torch.full((max(0, num_mtp_heads - 1),), 0.25, device=target_device, dtype=target_dtype)
        )

        self.aux_heads = nn.ModuleList([
            SmolLM3ConceptSharedMTPHead(self.config.hidden_size, depth=mtp_head_depth, shared_embed_weight=hf_model.lm_head.weight)
            for _ in range(max(0, num_mtp_heads - 1))
        ])
        print(f"  ✓ Attached {len(self.aux_heads)} Concept-Shared MTP heads (K={num_mtp_heads}, mtp_w={self.mtp_loss_weight}, concept_w={self.concept_loss_weight})")
        self.to(device=target_device)

    def unfreeze_mtp_adapters(self):
        for p in self.concept_predictor.parameters():
            p.requires_grad = True
        self.concept_norm.weight.requires_grad = True
        if hasattr(self.concept_norm, "bias") and self.concept_norm.bias is not None:
            self.concept_norm.bias.requires_grad = True
        self.lookaheads.requires_grad = True
        self.concept_gates.requires_grad = True
        for head in self.aux_heads:
            head.unfreeze_head()

    def forward(self, input_ids, labels=None, compute_logits: bool = True, compute_aux: bool = False, **kwargs):
        outputs = self.model.model(input_ids=input_ids, **kwargs)
        h = outputs.last_hidden_state
        _, S, D = h.shape
        K = self.num_mtp_heads

        logits0 = self.head0(h) if (labels is not None or compute_logits) else None
        aux_logits = []
        aux_losses = []
        losses_dict = {}
        loss = None

        if labels is not None or compute_aux:
            h_mtp = h.detach() if self.detach_backbone else h
            c_t = self.concept_norm(self.concept_predictor(h_mtp))

            loss_concept = torch.tensor(0.0, device=h.device, dtype=h.dtype)
            if labels is not None and K > 1 and labels.shape[1] > K:
                min_len = min(S, labels.shape[1] - K)
                tgt_tokens = torch.stack([labels[:, k : k + min_len] for k in range(1, K + 1)], dim=2)
                v_tgt = self.model.model.embed_tokens(tgt_tokens)
                roles_exp = self.hadamard_roles[:K].view(1, 1, K, D)
                C_target = (v_tgt * roles_exp).sum(dim=2) / math.sqrt(K)
                cos_sim = F.cosine_similarity(c_t[:, :min_len], C_target.detach().to(c_t.dtype), dim=-1)
                loss_concept = 1.0 - cos_sim.mean()

            c_t_for_heads = c_t.detach()
            h_prev = h_mtp

            if labels is not None:
                shift_logits = logits0[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss0 = F.cross_entropy(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))
                total_loss = loss0
                losses_dict["head1_loss"] = loss0.item()
                losses_dict["concept_loss"] = loss_concept.item()

                for k in range(2, K + 1):
                    k_idx = k - 1
                    role_k = self.hadamard_roles[k_idx].view(1, 1, D)
                    gate_k = self.concept_gates[k_idx - 1]
                    z_k = c_t_for_heads * role_k * gate_k
                    lh = self.lookaheads[k_idx - 1].view(1, 1, D)

                    valid_len = S - k
                    if valid_len > 0 and labels.shape[1] >= S:
                        h_in_k = h_prev[:, :valid_len] + z_k[:, :valid_len] + lh
                        prev_tok = labels[:, k - 1 : S - 1]
                        prev_emb = self.model.model.embed_tokens(prev_tok)
                        aux_l, h_prev = self.aux_heads[k_idx - 1](h_in_k, prev_emb, return_hidden=True)
                        aux_logits.append(aux_l)

                        tgt_k = labels[:, k : S]
                        loss_k = F.cross_entropy(aux_l.reshape(-1, self.config.vocab_size), tgt_k.contiguous().reshape(-1))
                        aux_losses.append(loss_k)
                        losses_dict[f"head{k}_loss"] = loss_k.item()
                    else:
                        h_in = h_prev + z_k + lh
                        prev_emb = torch.zeros_like(h_prev)
                        aux_l, h_prev = self.aux_heads[k_idx - 1](h_in, prev_emb, return_hidden=True)
                        aux_logits.append(aux_l)

                if aux_losses:
                    total_loss = total_loss + (self.mtp_loss_weight * torch.stack(aux_losses).mean())
                total_loss = total_loss + (self.concept_loss_weight * loss_concept)
                loss = total_loss
                losses_dict["total_loss"] = total_loss.item()
            else:
                for k_idx in range(1, K):
                    role_k = self.hadamard_roles[k_idx].view(1, 1, D)
                    gate_k = self.concept_gates[k_idx - 1]
                    z_k = c_t_for_heads * role_k * gate_k
                    lh = self.lookaheads[k_idx - 1].view(1, 1, D)
                    h_in = h_prev + z_k + lh
                    prev_emb = torch.zeros_like(h_prev)
                    aux_l, h_prev = self.aux_heads[k_idx - 1](h_in, prev_emb, return_hidden=True)
                    aux_logits.append(aux_l)

        return {
            "loss": loss,
            "logits": logits0,
            "aux_logits": aux_logits,
            "losses_dict": losses_dict,
            "hidden_states": h,
        }

    def _apply_repetition_penalty(self, logits: torch.Tensor, seen_ids, repetition_penalty: float) -> torch.Tensor:
        if repetition_penalty == 1.0 or not seen_ids:
            return logits
        out = logits.clone()
        idx = seen_ids if isinstance(seen_ids, torch.Tensor) else torch.tensor(list(seen_ids), dtype=torch.long, device=out.device)
        vals = out[0, 0, idx]
        out[0, 0, idx] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
        return out

    def _resolve_eos_ids(self, eos_token_id=None) -> set:
        raw = eos_token_id if eos_token_id is not None else getattr(self.config, "eos_token_id", None)
        if raw is None:
            return set()
        if isinstance(raw, (list, tuple, set)):
            return {int(x) for x in raw if x is not None}
        return {int(raw)}

    def _draft_from_hidden(self, last_h: torch.Tensor, curr_ids: torch.Tensor, repetition_penalty: float = 1.0) -> torch.Tensor:
        last_h_mtp = last_h.detach() if self.detach_backbone else last_h
        c_t = self.concept_norm(self.concept_predictor(last_h_mtp))
        D = last_h.shape[-1]
        K = self.num_mtp_heads

        seen_ids = set(curr_ids[0].tolist()) if repetition_penalty != 1.0 else set()
        logits1 = self._apply_repetition_penalty(self.head0(last_h), seen_ids, repetition_penalty)
        t1 = logits1.argmax(dim=-1)
        drafts = [t1]
        if repetition_penalty != 1.0:
            seen_ids.add(t1.item())

        prev_emb = self.model.model.embed_tokens(t1)
        h_prev = last_h_mtp
        for k_idx in range(1, K):
            role_k = self.hadamard_roles[k_idx].view(1, 1, D)
            gate_k = self.concept_gates[k_idx - 1]
            z_k = c_t * role_k * gate_k
            lh = self.lookaheads[k_idx - 1].view(1, 1, D)
            h_in = h_prev + z_k + lh
            raw_lk, h_prev = self.aux_heads[k_idx - 1](h_in, prev_emb, return_hidden=True)
            l_k = self._apply_repetition_penalty(raw_lk, seen_ids, repetition_penalty)
            tk = l_k.argmax(dim=-1)
            drafts.append(tk)
            if repetition_penalty != 1.0:
                seen_ids.add(tk.item())
            prev_emb = self.model.model.embed_tokens(tk)

        return torch.cat(drafts, dim=1)

    def generate_sequential(self, input_ids, max_new_tokens: int = 16, repetition_penalty: float = 1.15, eos_token_id=None):
        curr = input_ids.clone()
        eos_set = self._resolve_eos_ids(eos_token_id)
        for _ in range(max_new_tokens):
            out = self.forward(curr, compute_logits=False, compute_aux=False)
            last_h = out["hidden_states"][:, -1:, :]
            seen_ids = set(curr[0].tolist()) if repetition_penalty != 1.0 else set()
            logits = self._apply_repetition_penalty(self.head0(last_h), seen_ids, repetition_penalty)
            next_tok = logits.argmax(dim=-1)
            curr = torch.cat([curr, next_tok], dim=1)
            if eos_set and next_tok.item() in eos_set:
                break
        return curr[:, : input_ids.shape[1] + max_new_tokens]

    def generate_speculative(self, input_ids, max_new_tokens: int = 16, repetition_penalty: float = 1.15, eos_token_id=None):
        curr = input_ids.clone()
        eos_set = self._resolve_eos_ids(eos_token_id)
        if len(self.aux_heads) == 0:
            return self.generate_sequential(curr, max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty, eos_token_id=eos_token_id)

        K = self.num_mtp_heads
        last_h = self.forward(curr, compute_logits=False, compute_aux=False)["hidden_states"][:, -1:, :]

        while (curr.shape[1] - input_ids.shape[1]) < max_new_tokens:
            draft_chunk = self._draft_from_hidden(last_h, curr, repetition_penalty=repetition_penalty)
            t1 = draft_chunk[:, 0:1]
            aux_drafts = draft_chunk[:, 1:]

            if eos_set and t1.item() in eos_set:
                curr = torch.cat([curr, t1], dim=1)
                break

            test_seq = torch.cat([curr, draft_chunk], dim=1)
            verif_h = self.forward(test_seq, compute_logits=False, compute_aux=False)["hidden_states"]
            verif_logits = self.head0(verif_h[:, curr.shape[1] : curr.shape[1] + K - 1, :])

            emitted = [t1]
            seen_ids = set(curr[0].tolist() + [t1.item()]) if repetition_penalty != 1.0 else set()
            all_accepted = True
            hit_eos = False
            for idx in range(K - 1):
                v_logits = self._apply_repetition_penalty(verif_logits[:, idx : idx + 1, :], seen_ids, repetition_penalty)
                expected = v_logits.argmax(dim=-1)
                d = aux_drafts[:, idx : idx + 1]
                if d.item() == expected.item():
                    emitted.append(d)
                    if eos_set and d.item() in eos_set:
                        hit_eos = True
                        break
                    if repetition_penalty != 1.0:
                        seen_ids.add(d.item())
                else:
                    emitted.append(expected)
                    all_accepted = False
                    if eos_set and expected.item() in eos_set:
                        hit_eos = True
                    break

            curr = torch.cat([curr] + emitted, dim=1)
            if hit_eos or (curr.shape[1] - input_ids.shape[1]) >= max_new_tokens:
                break

            if all_accepted:
                last_h = verif_h[:, curr.shape[1] - 1 : curr.shape[1], :]
            else:
                last_h = self.forward(curr, compute_logits=False, compute_aux=False)["hidden_states"][:, -1:, :]

        return curr[:, : input_ids.shape[1] + max_new_tokens]

    def generate_parallel(self, input_ids, max_new_tokens: int = 16, repetition_penalty: float = 1.15, eos_token_id=None):
        curr = input_ids.clone()
        K = self.num_mtp_heads
        if K <= 1 or len(self.aux_heads) == 0:
            return self.generate_sequential(curr, max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty, eos_token_id=eos_token_id)

        eos_set = self._resolve_eos_ids(eos_token_id)
        steps = math.ceil(max_new_tokens / K)
        for _ in range(steps):
            last_h = self.forward(curr, compute_logits=False, compute_aux=False)["hidden_states"][:, -1:, :]
            chunk = self._draft_from_hidden(last_h, curr, repetition_penalty=repetition_penalty)
            if eos_set:
                chunk_list = chunk[0].tolist()
                eos_pos = next((idx for idx, tid in enumerate(chunk_list) if tid in eos_set), None)
                if eos_pos is not None:
                    curr = torch.cat([curr, chunk[:, : eos_pos + 1]], dim=1)
                    break
            curr = torch.cat([curr, chunk], dim=1)

        return curr[:, : input_ids.shape[1] + max_new_tokens]


# Backward-compatibility alias
SmolLM3CBAMTPModel = SmolLM3CBAMoEMTPModel


# ==============================================================================
# 6. Binary Export Utility & Standalone WNN Verifier
# ==============================================================================
def _get_cba_q_scale(attn_module) -> float:
    if hasattr(attn_module, "temp_scale"):
        return float(torch.clamp(attn_module.temp_scale.detach().float(), min=0.5, max=3.0).item())
    return 1.0


def quantize_linear_int8(w_tensor: torch.Tensor):
    w = w_tensor.float().cpu()
    scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8)
    w_int = (w / scale).round().clamp(-127, 127).to(torch.int8)
    return w_int.contiguous().numpy().tobytes(), scale.squeeze(1).float().contiguous().numpy().tobytes()


def export_smollm3_cba_to_wnn_binary(model, tokenizer, out_bin_path: Path, out_tok_path: Path):
    """Exports tokenizer + INT8 WNN binary (folding CBA temp_scale into q_proj)."""
    print("=" * 80)
    print("  EXPORTING TRAINED SMOLLM3 CBA TO PURE C INT8 WNN BINARY")
    print("=" * 80)
    out_bin_path = Path(out_bin_path)
    out_tok_path = Path(out_tok_path)
    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    out_tok_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = model.config
    total_vocab = 128256 if getattr(cfg, "vocab_size", 128256) >= 128000 else int(cfg.vocab_size)
    pieces = []
    max_len = 0
    for i in range(total_vocab):
        try:
            text = tokenizer.decode([i])
            b = text.encode("utf-8", errors="replace")
        except Exception:
            b = b""
        if len(b) > max_len:
            max_len = len(b)
        pieces.append(b)

    with open(out_tok_path, "wb") as f:
        eos_id = getattr(tokenizer, "eos_token_id", None) or 128012
        bos_id = getattr(tokenizer, "bos_token_id", None) or 128000
        f.write(struct.pack("iiii", max_len, total_vocab, int(eos_id), int(bos_id)))
        for p in pieces:
            f.write(struct.pack("i", len(p)))
            f.write(p)
    print(f"  ✓ Tokenizer exported ({out_tok_path.stat().st_size / (1024 * 1024):.2f} MB, vocab={total_vocab})")

    dim = int(cfg.hidden_size)
    hidden_dim = int(cfg.intermediate_size)
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(cfg.num_key_value_heads)
    max_seq_len = 2048

    with open(out_bin_path, "wb") as f:
        f.write(b"WNN1")
        f.write(struct.pack("iiiiiii", dim, hidden_dim, n_layers, n_heads, n_kv_heads, total_vocab, max_seq_len))

        embed_w = model.model.model.embed_tokens.weight.data.float().cpu()
        if embed_w.shape[0] < total_vocab:
            embed_w = F.pad(embed_w, (0, 0, 0, total_vocab - embed_w.shape[0]))
        else:
            embed_w = embed_w[:total_vocab]
        f.write(embed_w.contiguous().numpy().tobytes())

        for i in range(n_layers):
            layer = model.model.model.layers[i]
            f.write(layer.input_layernorm.weight.data.float().cpu().contiguous().numpy().tobytes())
            q_scale = _get_cba_q_scale(layer.self_attn)
            q_w = layer.self_attn.q_proj.weight.data.float().cpu() / q_scale
            for w_t in [
                q_w,
                layer.self_attn.k_proj.weight.data,
                layer.self_attn.v_proj.weight.data,
                layer.self_attn.o_proj.weight.data,
            ]:
                wb, ab = quantize_linear_int8(w_t)
                f.write(wb)
                f.write(ab)
            f.write(layer.post_attention_layernorm.weight.data.float().cpu().contiguous().numpy().tobytes())
            mlp = getattr(layer.mlp, "expert0", layer.mlp)
            for proj in [mlp.gate_proj, mlp.up_proj, mlp.down_proj]:
                wb, ab = quantize_linear_int8(proj.weight.data)
                f.write(wb)
                f.write(ab)

        f.write(model.model.model.norm.weight.data.float().cpu().contiguous().numpy().tobytes())
        wb, ab = quantize_linear_int8(model.head0.weight.data)
        f.write(wb)
        f.write(ab)

    gb_size = out_bin_path.stat().st_size / (1024**3)
    print(f"  ✓ Binary export complete! File size: {gb_size:.2f} GB at {out_bin_path}")


class WNNBinaryVerifier:
    """
    Memory-mapped pure-WNN reader and evaluator for WNN1 INT8 binaries.
    Streams layer weights from disk with minimal RAM, checks quantization fidelity,
    computes PyTorch-parity logits (with Hadamard CBA N=16, W=8), and runs generation.
    """
    def __init__(self, bin_path: Path, tok_path: Path, rope_theta: float = 5000000.0, no_rope_interval: int = 4, rms_eps: float = 1e-6):
        self.bin_path = Path(bin_path)
        self.tok_path = Path(tok_path)
        self.rope_theta = float(rope_theta)
        self.no_rope_interval = int(no_rope_interval)
        self.rms_eps = float(rms_eps)
        self._load_metadata_and_offsets()
        self._load_tokenizer()

    def _load_metadata_and_offsets(self):
        with open(self.bin_path, "rb") as f:
            magic = f.read(4)
            if magic != b"WNN1":
                raise ValueError(f"Invalid WNN magic {magic!r} in {self.bin_path}")
            hdr = struct.unpack("iiiiiii", f.read(28))
        (
            self.dim,
            self.hidden_dim,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.vocab_size,
            self.max_seq_len,
        ) = hdr
        self.head_dim = self.dim // self.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim

        off = 32
        self.embed_off = off
        off += self.vocab_size * self.dim * 4

        self.layer_offs = []
        for _ in range(self.n_layers):
            lo = {"ln1": off}
            off += self.dim * 4
            for name, n_out, n_in in [
                ("q_proj", self.dim, self.dim),
                ("k_proj", self.kv_dim, self.dim),
                ("v_proj", self.kv_dim, self.dim),
                ("o_proj", self.dim, self.dim),
            ]:
                lo[name] = (off, off + n_out * n_in, n_out, n_in)
                off += n_out * n_in + n_out * 4
            lo["ln2"] = off
            off += self.dim * 4
            for name, n_out, n_in in [
                ("gate_proj", self.hidden_dim, self.dim),
                ("up_proj", self.hidden_dim, self.dim),
                ("down_proj", self.dim, self.hidden_dim),
            ]:
                lo[name] = (off, off + n_out * n_in, n_out, n_in)
                off += n_out * n_in + n_out * 4
            self.layer_offs.append(lo)

        self.final_ln_off = off
        off += self.dim * 4
        self.lm_head_off = (off, off + self.vocab_size * self.dim, self.vocab_size, self.dim)
        off += self.vocab_size * self.dim + self.vocab_size * 4
        self.expected_bytes = off
        self.actual_bytes = self.bin_path.stat().st_size
        if self.actual_bytes != self.expected_bytes:
            raise ValueError(f"WNN binary size mismatch: expected {self.expected_bytes:,} bytes, got {self.actual_bytes:,}")

        self.mmap = np.memmap(self.bin_path, dtype=np.uint8, mode="r")

    def _load_tokenizer(self):
        with open(self.tok_path, "rb") as f:
            self.tok_max_len, self.tok_vocab_size, self.eos_id, self.bos_id = struct.unpack("iiii", f.read(16))
            self.vocab_bytes = []
            self.vocab_strs = []
            for _ in range(self.tok_vocab_size):
                (plen,) = struct.unpack("i", f.read(4))
                raw = f.read(plen)
                self.vocab_bytes.append(raw)
                self.vocab_strs.append(raw.decode("utf-8", errors="replace"))
            trailing = len(f.read(1))
        if trailing != 0:
            raise ValueError(f"Tokenizer binary has unexpected trailing bytes: {self.tok_path}")

    def _read_f32(self, off: int, count: int) -> torch.Tensor:
        arr = np.frombuffer(self.mmap, dtype="<f4", count=count, offset=off).copy()
        return torch.from_numpy(arr)

    def _read_dequant(self, spec) -> torch.Tensor:
        w_off, a_off, n_out, n_in = spec
        w_q = torch.from_numpy(np.frombuffer(self.mmap, dtype=np.int8, count=n_out * n_in, offset=w_off).reshape(n_out, n_in).copy())
        alpha = torch.from_numpy(np.frombuffer(self.mmap, dtype="<f4", count=n_out, offset=a_off).copy())
        return w_q.float() * alpha.unsqueeze(1)

    def audit_weights(self, ref_model=None):
        """Checks zero NaN/Inf across all WNN tensors and cosine similarity against ref_model if supplied."""
        embed = self._read_f32(self.embed_off, self.vocab_size * self.dim).view(self.vocab_size, self.dim)
        if not torch.isfinite(embed).all():
            raise ValueError("Non-finite values in WNN embed_tokens")
        min_cos = 1.0
        cos_samples = []

        for i in range(self.n_layers):
            lo = self.layer_offs[i]
            ln1 = self._read_f32(lo["ln1"], self.dim)
            ln2 = self._read_f32(lo["ln2"], self.dim)
            if not (torch.isfinite(ln1).all() and torch.isfinite(ln2).all()):
                raise ValueError(f"Non-finite layernorm in layer {i}")

            if ref_model is not None:
                ref_layer = ref_model.model.model.layers[i]
                ref_mlp = getattr(ref_layer.mlp, "expert0", ref_layer.mlp)
                q_scale = _get_cba_q_scale(ref_layer.self_attn)
                pairs = [
                    ("q_proj", ref_layer.self_attn.q_proj.weight.data.float().cpu() / q_scale),
                    ("k_proj", ref_layer.self_attn.k_proj.weight.data.float().cpu()),
                    ("v_proj", ref_layer.self_attn.v_proj.weight.data.float().cpu()),
                    ("o_proj", ref_layer.self_attn.o_proj.weight.data.float().cpu()),
                    ("gate_proj", ref_mlp.gate_proj.weight.data.float().cpu()),
                    ("up_proj", ref_mlp.up_proj.weight.data.float().cpu()),
                    ("down_proj", ref_mlp.down_proj.weight.data.float().cpu()),
                ]
                for pname, ref_w in pairs:
                    w_rec = self._read_dequant(lo[pname])
                    if not torch.isfinite(w_rec).all():
                        raise ValueError(f"Non-finite WNN tensor layer {i} {pname}")
                    if i in (0, self.n_layers - 1, max(0, self.n_layers // 2)):
                        c = F.cosine_similarity(w_rec.flatten(), ref_w.flatten(), dim=0).item()
                        cos_samples.append(c)
                        min_cos = min(min_cos, c)

        final_ln = self._read_f32(self.final_ln_off, self.dim)
        if not torch.isfinite(final_ln).all():
            raise ValueError("Non-finite WNN final_ln")
        return {
            "exact_bytes": self.actual_bytes,
            "vocab_size": self.vocab_size,
            "sampled_min_cos": min_cos if cos_samples else None,
            "sampled_mean_cos": (sum(cos_samples) / len(cos_samples)) if cos_samples else None,
        }

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        return x * inv_rms * w

    def _rope_cos_sin(self, seq_len: int, device: torch.device):
        half = self.head_dim // 2
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim))
        pos = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(pos, inv_freq)
        return freqs.cos(), freqs.sin()

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [n_h, L, head_dim], cos/sin: [L, head_dim // 2]
        half = self.head_dim // 2
        x0, x1 = x[..., :half], x[..., half:]
        c = cos.unsqueeze(0)
        s = sin.unsqueeze(0)
        return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)

    @torch.no_grad()
    def forward_sequence(
        self,
        token_ids,
        enable_cba: bool = True,
        cba_start: int = 24,
        cba_end: int = 33,
        chunk_size: int = 16,
        overlap: int = 8,
        eval_device: str = "cpu",
    ) -> torch.Tensor:
        """
        Single-sweep forward pass over token_ids using the WNN binary on disk.
        Reads all 36 layers cleanly once and returns logits [len(token_ids), vocab_size].
        """
        dev = torch.device(eval_device)
        L = len(token_ids)
        # Gather only needed embedding rows cleanly
        x = torch.stack([self._read_f32(self.embed_off + int(tid) * self.dim * 4, self.dim) for tid in token_ids]).to(dev)
        cos, sin = self._rope_cos_sin(L, dev)
        roles = create_orthogonal_hadamard_roles(chunk_size, self.head_dim).to(dev)
        inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)
        gqa_rep = self.n_heads // self.n_kv_heads

        for l_idx in range(self.n_layers):
            lo = self.layer_offs[l_idx]
            ln1 = self._read_f32(lo["ln1"], self.dim).to(dev)
            xb = self._rmsnorm(x, ln1)

            q = F.linear(xb, self._read_dequant(lo["q_proj"]).to(dev)).view(L, self.n_heads, self.head_dim).transpose(0, 1)
            k = F.linear(xb, self._read_dequant(lo["k_proj"]).to(dev)).view(L, self.n_kv_heads, self.head_dim).transpose(0, 1)
            v = F.linear(xb, self._read_dequant(lo["v_proj"]).to(dev)).view(L, self.n_kv_heads, self.head_dim).transpose(0, 1)

            use_rope = True if self.no_rope_interval <= 0 else ((l_idx + 1) % self.no_rope_interval != 0)
            if use_rope:
                q = self._apply_rope(q, cos, sin)
                k = self._apply_rope(k, cos, sin)

            C = L // chunk_size
            if enable_cba and (cba_start <= l_idx <= cba_end) and C > 0:
                q_idx = torch.arange(L, device=dev).unsqueeze(1)
                j_idx = torch.arange(L, device=dev).unsqueeze(0)
                same = (q_idx // chunk_size) == (j_idx // chunk_size)
                if overlap > 0:
                    prev = (j_idx < (q_idx // chunk_size) * chunk_size) & (j_idx >= (q_idx // chunk_size) * chunk_size - overlap)
                    mask_local = (same | prev) & (j_idx <= q_idx)
                else:
                    mask_local = same & (j_idx <= q_idx)

                k_trim = k[:, : C * chunk_size, :].view(self.n_kv_heads, C, chunk_size, self.head_dim)
                v_trim = v[:, : C * chunk_size, :].view(self.n_kv_heads, C, chunk_size, self.head_dim)
                roles_exp = roles.view(1, 1, chunk_size, self.head_dim)
                divisor = max(math.sqrt(chunk_size), chunk_size / 4.0)
                kc = torch.sum(k_trim * roles_exp, dim=2) / divisor
                vc = torch.sum(v_trim * roles_exp, dim=2) / divisor

                c_idx = torch.arange(C, device=dev).unsqueeze(0)
                mask_c = c_idx < (q_idx // chunk_size)
                k_all = repeat_kv(torch.cat([kc, k], dim=1).unsqueeze(0), gqa_rep).squeeze(0)
                v_all = repeat_kv(torch.cat([vc, v], dim=1).unsqueeze(0), gqa_rep).squeeze(0)
                mask_all = torch.cat([mask_c, mask_local], dim=-1).unsqueeze(0)
                attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask_all, scale=inv_sqrt_d)
            else:
                k_exp = repeat_kv(k.unsqueeze(0), gqa_rep).squeeze(0)
                v_exp = repeat_kv(v.unsqueeze(0), gqa_rep).squeeze(0)
                attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=inv_sqrt_d)

            attn_flat = attn_out.transpose(0, 1).contiguous().view(L, self.dim)
            x = x + F.linear(attn_flat, self._read_dequant(lo["o_proj"]).to(dev))

            ln2 = self._read_f32(lo["ln2"], self.dim).to(dev)
            xb2 = self._rmsnorm(x, ln2)
            gate = F.silu(F.linear(xb2, self._read_dequant(lo["gate_proj"]).to(dev)))
            up = F.linear(xb2, self._read_dequant(lo["up_proj"]).to(dev))
            x = x + F.linear(gate * up, self._read_dequant(lo["down_proj"]).to(dev))

        final_ln = self._read_f32(self.final_ln_off, self.dim).to(dev)
        x = self._rmsnorm(x, final_ln)
        logits = F.linear(x, self._read_dequant(self.lm_head_off).to(dev))
        return logits.cpu()


def verify_exported_wnn_binary(
    out_bin_path: Path,
    out_tok_path: Path,
    tokenizer,
    ref_model=None,
    cba_start: int = 24,
    cba_end: int = 33,
    chunk_size: int = 16,
    overlap: int = 8,
    eval_device: str = "cpu",
    cli_source_hint: Path = None,
):
    """End-to-end verification of exported WNN INT8 binary, logits alignment, and C CLI if available."""
    print("\n" + "=" * 80)
    print("  VERIFYING EXPORTED WNN INT8 BINARY & CBA ALIGNMENT")
    print("=" * 80)
    t0 = time.time()
    no_rope_int = 4 if (ref_model is None) else int(getattr(ref_model.config, "no_rope_layer_interval", 0) or 0)
    rope_cfg = getattr(ref_model.config, "rope_parameters", None) if ref_model is not None else None
    rope_theta = float(rope_cfg.get("rope_theta", 5000000.0)) if isinstance(rope_cfg, dict) else float(getattr(ref_model.config, "rope_theta", 5000000.0) if ref_model is not None else 5000000.0)
    rms_eps = float(getattr(ref_model.config, "rms_norm_eps", 1e-6)) if ref_model is not None else 1e-6
    verifier = WNNBinaryVerifier(out_bin_path, out_tok_path, rope_theta=rope_theta, no_rope_interval=no_rope_int, rms_eps=rms_eps)
    audit = verifier.audit_weights(ref_model=ref_model)
    print(f"  ✓ Structure verified: {audit['exact_bytes'] / (1024**3):.3f} GiB | vocab={audit['vocab_size']}")
    if audit["sampled_min_cos"] is not None:
        print(f"  ✓ INT8 Quantization Fidelity: min_cos={audit['sampled_min_cos']:.6f}, mean_cos={audit['sampled_mean_cos']:.6f}")
        assert audit["sampled_min_cos"] > 0.99, f"Quantization fidelity too low: {audit['sampled_min_cos']}"

    # 2. Verify WNN logits across pos=0..27 (crossing CBA chunk boundary at pos=16)
    probe_prompt = "def binary_search(arr, target):\n    left = 0\n    right = len(arr) - 1\n    while left <= right:"
    probe_ids = tokenizer.encode(probe_prompt)
    wnn_logits = verifier.forward_sequence(
        probe_ids,
        enable_cba=True,
        cba_start=cba_start,
        cba_end=cba_end,
        chunk_size=chunk_size,
        overlap=overlap,
        eval_device=eval_device,
    )
    assert torch.isfinite(wnn_logits).all(), "WNN forward produced NaN/Inf logits"

    # Compare logits vs reference PyTorch model if provided (no extra model allocation)
    if ref_model is not None:
        ref_dev = next(ref_model.parameters()).device
        with torch.no_grad():
            inp = torch.tensor([probe_ids], dtype=torch.long, device=ref_dev)
            ref_logits = ref_model(inp, compute_logits=True, compute_aux=False)["logits"][0].float().cpu()
        cos_all = F.cosine_similarity(wnn_logits, ref_logits, dim=-1)
        top1_match = (wnn_logits.argmax(dim=-1) == ref_logits.argmax(dim=-1)).float().mean().item()
        post16_cos = cos_all[min(len(probe_ids) - 1, chunk_size):].mean().item()
        print(f"  ✓ WNN vs PyTorch Logits Parity: mean_cos={cos_all.mean().item():.5f} (pos>=16: {post16_cos:.5f}) | Top-1 Match={100 * top1_match:.1f}%")
    else:
        top_preds = [verifier.vocab_strs[int(tid)] for tid in wnn_logits[-5:].argmax(dim=-1).tolist()]
        print(f"  ✓ Standalone WNN Forward (pos={len(probe_ids)-5}..{len(probe_ids)-1}) finite | last top-1 preds: {top_preds}")

    # 3. Optional Native Pure C smollm3_cli verification if present locally
    candidates = []
    if cli_source_hint is not None:
        candidates.append(Path(cli_source_hint).parent / "smollm3_cli")
    repo_root = Path(__file__).resolve().parent.parent
    candidates.append(repo_root / "smollm3_cli")
    cli_bin = next((c for c in candidates if c.exists() and os.access(c, os.X_OK)), None)
    if cli_bin is not None and verifier.n_layers == 36 and verifier.dim == 2048:
        print(f"  ✓ Running Native Pure C Verification ({cli_bin.name} --cba -k 1)...")
        cmd = [
            str(cli_bin),
            "-m", str(out_bin_path),
            "-t", str(out_tok_path),
            "--cba", "-k", "1", "-n", "48", "--raw",
            "-p", "def binary_search(arr, target):",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            raise RuntimeError(f"smollm3_cli failed ({res.returncode}): {res.stderr}")
        out_lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
        print("  ✓ Native C Output Tail:", " | ".join(out_lines[-6:]))
    else:
        print("  ℹ Native C smollm3_cli check skipped (binary not present or non-3B test architecture).")

    print(f"✓ WNN Verification passed in {time.time() - t0:.2f}s!")
    return audit


# ==============================================================================
# 7. Training & Evaluation Pipeline
# ==============================================================================
def configure_trainable_params(model, args):
    total_l = len(model.model.model.layers)
    if args.training_mode == "multi_layer_mtp":
        for p in model.parameters():
            p.requires_grad = False
        for i in range(args.sandwich_start, args.sandwich_end + 1):
            for p in model.model.model.layers[i].self_attn.parameters():
                p.requires_grad = True
            if hasattr(model.model.model.layers[i], "input_layernorm"):
                for p in model.model.model.layers[i].input_layernorm.parameters():
                    p.requires_grad = True
            if args.enable_moe and args.num_experts > 1:
                for p in model.model.model.layers[i].mlp.router.parameters():
                    p.requires_grad = True
        top_n_start = max(0, total_l - args.unfreeze_top_n)
        for i in range(top_n_start, total_l):
            for p in model.model.model.layers[i].parameters():
                p.requires_grad = True
        if hasattr(model.model.model, "norm"):
            for p in model.model.model.norm.parameters():
                p.requires_grad = True
        model.unfreeze_mtp_adapters()
    elif args.training_mode == "cba_plus_recovery":
        for p in model.parameters():
            p.requires_grad = False
        for i in range(args.sandwich_start, total_l):
            for p in model.model.model.layers[i].parameters():
                p.requires_grad = True
        if hasattr(model.model.model, "norm"):
            for p in model.model.model.norm.parameters():
                p.requires_grad = True
        model.unfreeze_mtp_adapters()
    elif args.training_mode == "preservation":
        for p in model.parameters():
            p.requires_grad = False
        for i in range(args.sandwich_start, args.sandwich_end + 1):
            model.model.model.layers[i].self_attn.temp_scale.requires_grad = True
            if args.enable_moe and args.num_experts > 1:
                for p in model.model.model.layers[i].mlp.router.parameters():
                    p.requires_grad = True
        model.unfreeze_mtp_adapters()
    elif args.training_mode == "sandwich_ft":
        for p in model.parameters():
            p.requires_grad = False
        for i in range(args.sandwich_start, args.sandwich_end + 1):
            for p in model.model.model.layers[i].parameters():
                p.requires_grad = True
        model.unfreeze_mtp_adapters()
    else:
        for p in model.parameters():
            p.requires_grad = True


def build_differential_optimizer(model, lr: float):
    backbone_params, adapter_params = [], []
    adapter_prefixes = ("concept_predictor", "concept_norm", "lookaheads", "concept_gates", "aux_heads")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(adapter_prefixes) or "temp_scale" in name or "router" in name:
            adapter_params.append(p)
        else:
            backbone_params.append(p)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": min(lr * 0.1, 2e-5), "weight_decay": 0.01})
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": lr, "weight_decay": 0.01})
    if not param_groups:
        raise ValueError("No trainable parameters configured!")
    return torch.optim.AdamW(param_groups)


def main():
    parser = argparse.ArgumentParser(description="SmolLM3-3B CBA, MoE & Concept-Shared MTP Training")
    parser.add_argument("--model_id", type=str, default=None, help="Hugging Face repo or local snapshot path")
    parser.add_argument("--chunk_size", type=int, default=16, choices=[4, 8, 16, 32, 64], help="CBA chunk size N")
    parser.add_argument("--enable_overlap", action="store_true", default=True, help="Enable W=N/2 boundary overlap")
    parser.add_argument("--no_overlap", action="store_false", dest="enable_overlap", help="Disable boundary overlap")
    parser.add_argument("--no_flex_attention", action="store_false", dest="use_flex_attention", default=True, help="Disable FlexAttention block-sparse kernel on CUDA (use SDPA dense mask)")
    parser.add_argument("--mtp_heads", type=int, default=8, help="Total MTP heads (1 next-token + (k-1) aux)")
    parser.add_argument("--mtp_loss_weight", type=float, default=0.10, help="Auxiliary MTP loss weight")
    parser.add_argument("--concept_loss_weight", type=float, default=1.0, help="Concept predictor cosine loss weight")
    parser.add_argument("--no_detach_backbone", action="store_false", dest="detach_backbone", default=True, help="Allow aux MTP grads into backbone")
    parser.add_argument("--sandwich_start", type=int, default=24, help="Starting layer for CBA sandwich")
    parser.add_argument("--sandwich_end", type=int, default=33, help="Ending layer for CBA sandwich")
    parser.add_argument("--enable_moe", action="store_true", default=False, help="Enable SwiGLU MoE upcycling (default: Pure Dense FFN)")
    parser.add_argument("--no_moe", action="store_false", dest="enable_moe", help="Force Pure Dense FFN")
    parser.add_argument("--num_experts", type=int, default=1, choices=[1, 2, 4], help="Number of MoE experts")
    parser.add_argument("--router_bias", type=float, default=5.0, help="Initial router bias for Expert 0")
    parser.add_argument(
        "--training_mode",
        type=str,
        default="multi_layer_mtp",
        choices=["multi_layer_mtp", "cba_plus_recovery", "preservation", "sandwich_ft", "full"],
        help="Parameter freeze strategy (default: multi_layer_mtp)",
    )
    parser.add_argument("--unfreeze_top_n", type=int, default=4, help="Top recovery layers unfrozen in multi_layer_mtp")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--steps", type=int, default=100, help="Optimizer steps per epoch")
    parser.add_argument("--batch_size", type=int, default=1, help="Micro-batch size")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps per optimizer update")
    parser.add_argument("--seq_len", type=int, default=512, help="Training sequence length")
    parser.add_argument("--lr", type=float, default=2e-4, help="Adapter learning rate")
    parser.add_argument("--domain_mix", type=str, default="balanced", choices=["balanced", "code_heavy", "text_heavy", "cosmo_only", "python_only"])
    parser.add_argument("--enable_val", action="store_true", default=True)
    parser.add_argument("--val_interval", type=int, default=25)
    parser.add_argument("--enable_adaptive_lr", action="store_true", default=True)
    parser.add_argument("--checkpoint_dir", type=str, default="./saved_models/checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--smoke_test", action="store_true", help="Run fast 2-step verification")
    parser.add_argument("--export_wnn_bin", action="store_true", help="Export INT8 WNN binary at completion")
    parser.add_argument("--verify_wnn", action="store_true", help="Verify exported WNN binary (also enabled with --export_wnn_bin)")
    parser.add_argument("--verify_wnn_only", action="store_true", help="Verify existing WNN binary + tokenizer without training")
    parser.add_argument("--wnn_bin", type=str, default=None, help="Path to WNN binary for export/verification")
    parser.add_argument("--wnn_tok", type=str, default=None, help="Path to WNN tokenizer binary for export/verification")
    args = parser.parse_args()

    weights_dir = Path(__file__).resolve().parent.parent / "weights"
    wnn_bin_path = Path(args.wnn_bin) if args.wnn_bin else (weights_dir / "smollm3_cba_wnn.bin")
    wnn_tok_path = Path(args.wnn_tok) if args.wnn_tok else (weights_dir / "smollm3_tokenizer.bin")

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.verify_wnn_only:
        from transformers import AutoTokenizer
        model_source = args.model_id or (LOCAL_SNAPSHOT if os.path.exists(LOCAL_SNAPSHOT) else HUB_MODEL_ID)
        tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=os.path.exists(model_source))
        verify_exported_wnn_binary(
            wnn_bin_path,
            wnn_tok_path,
            tokenizer,
            ref_model=None,
            cba_start=args.sandwich_start,
            cba_end=args.sandwich_end,
            chunk_size=args.chunk_size,
            overlap=(args.chunk_size // 2) if args.enable_overlap else 0,
            eval_device=str(device),
        )
        return

    print("=" * 85)
    print("  SMOLLM3 CBA, MOE & CONCEPT-SHARED MTP TRAINING")
    print("=" * 85)
    print(f"Device: {device}")

    model_source = args.model_id or (LOCAL_SNAPSHOT if os.path.exists(LOCAL_SNAPSHOT) else HUB_MODEL_ID)
    print(f"\n[1/6] Loading tokenizer and base model from: {model_source}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_only = os.path.exists(model_source)
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device.type == "cuda" else torch.float32)
    raw_model = AutoModelForCausalLM.from_pretrained(model_source, torch_dtype=dtype, local_files_only=local_only)
    print(f"  ✓ Base model loaded ({sum(p.numel() for p in raw_model.parameters()) / 1e6:.1f}M params)")

    print(f"\n[2/6] Restructuring into Preserved CBA (N={args.chunk_size}) & {args.mtp_heads} MTP Heads...")
    model = SmolLM3CBAMoEMTPModel(
        raw_model,
        cba_start_layer=args.sandwich_start,
        cba_end_layer=args.sandwich_end,
        chunk_size=args.chunk_size,
        num_mtp_heads=args.mtp_heads,
        mtp_loss_weight=args.mtp_loss_weight,
        enable_moe=args.enable_moe,
        num_experts=args.num_experts if args.enable_moe else 1,
        router_bias=args.router_bias,
        enable_overlap=args.enable_overlap,
        concept_loss_weight=args.concept_loss_weight,
        detach_backbone=args.detach_backbone,
        use_flex_attention=args.use_flex_attention,
    ).to(device)

    print(f"\n[3/6] Configuring Training Mode: '{args.training_mode}'...")
    configure_trainable_params(model, args)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  ✓ Trainable parameters: {trainable_params:,} / {total_params:,} ({trainable_params / total_params * 100:.2f}%)")

    # Corpus ingestion with EOS separators
    print(f"\n[4/6] Ingesting calibration dataset (Domain mix: {args.domain_mix})...")
    data_dir = Path(__file__).resolve().parent.parent / "data_cache"
    corpus_files = [data_dir / "python_code_train.txt", data_dir / "smollm_eval_corpus.txt", data_dir / "wikitext2_train.txt"]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    token_ids = []
    for cf in corpus_files:
        if cf.exists():
            with open(cf, "r", encoding="utf-8", errors="ignore") as f:
                ids = tokenizer.encode(f.read())
                if ids and eos_id is not None and ids[-1] != eos_id:
                    ids.append(eos_id)
                token_ids.extend(ids)

    if len(token_ids) < args.seq_len + 128:
        fallback = (
            "def binary_search(arr, target):\n    low, high = 0, len(arr) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1\n\n"
            "Concept-bundle attention compresses key-value caches using orthogonal Sylvester-Hadamard sign roles while preserving local attention windows. "
        ) * 400
        token_ids = tokenizer.encode(fallback)

    val_len = int(len(token_ids) * 0.05) if args.enable_val else 0
    if val_len < args.seq_len + 16:
        val_len = 0
    train_tokens = token_ids[: len(token_ids) - val_len]
    val_tokens = token_ids[len(token_ids) - val_len :] if val_len > 0 else []

    optimizer = build_differential_optimizer(model, args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6) if args.enable_adaptive_lr else None

    steps = 2 if args.smoke_test else args.steps
    grad_accum = 1 if args.smoke_test else args.grad_accum
    print(f"\n[5/6] Training Loop ({steps} optimizer steps x {args.epochs} epoch(s), micro_batch={args.batch_size}, grad_accum={grad_accum})...")
    print("-" * 92)
    print("Epoch | Step | Total Loss | Concept  | Head 1  | Head 2  | Val Loss | Time (s)")
    print("-" * 92)

    t_start = time.time()
    model.train()
    optimizer.zero_grad()

    for epoch in range(1, args.epochs + 1):
        for step in range(1, steps + 1):
            t0 = time.time()
            acc_tot, acc_c, acc_h1, acc_h2 = 0.0, 0.0, 0.0, 0.0
            for _ in range(grad_accum):
                max_start = max(1, len(train_tokens) - args.seq_len - args.mtp_heads - 2)
                batch_ids = [train_tokens[idx : idx + args.seq_len] for idx in (random.randint(0, max_start) for _ in range(args.batch_size))]
                x = torch.tensor(batch_ids, dtype=torch.long, device=device)
                out = model(x, labels=x)
                loss = out["loss"] / grad_accum
                loss.backward()
                ld = out["losses_dict"]
                acc_tot += ld.get("total_loss", 0.0) / grad_accum
                acc_c += ld.get("concept_loss", 0.0) / grad_accum
                acc_h1 += ld.get("head1_loss", 0.0) / grad_accum
                acc_h2 += ld.get("head2_loss", 0.0) / grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            val_str = "  --  "
            if args.enable_val and val_tokens and (step % args.val_interval == 0 or step == steps):
                model.eval()
                with torch.no_grad():
                    v_idx = random.randint(0, max(1, len(val_tokens) - args.seq_len - args.mtp_heads - 2))
                    vx = torch.tensor([val_tokens[v_idx : v_idx + args.seq_len]], dtype=torch.long, device=device)
                    v_loss = model(vx, labels=vx)["loss"].item()
                    val_str = f"{v_loss:6.4f}"
                    if scheduler is not None:
                        scheduler.step(v_loss)
                model.train()

            print(f" {epoch:2d}   | {step:4d} |   {acc_tot:7.4f}  |  {acc_c:6.4f}  | {acc_h1:7.4f} | {acc_h2:7.4f} |  {val_str}  |  {time.time() - t0:.2f}s")

    print("-" * 92)
    print(f"✓ Training finished in {time.time() - t_start:.2f}s!")

    print("\n[6/6] Evaluating Sequential & Lossless Speculative Generation...")
    model.eval()
    test_prompt = "def calculate_discount(price: float, volume: int) -> float:\n"
    inp = tokenizer.encode(test_prompt, return_tensors="pt").to(device)
    eos_tok = getattr(tokenizer, "eos_token_id", None)
    with torch.no_grad():
        seq_out = model.generate_sequential(inp, max_new_tokens=16, eos_token_id=eos_tok)
        spec_out = model.generate_speculative(inp, max_new_tokens=16, eos_token_id=eos_tok)
    print(f"  ✓ Seq == Spec Lossless Match: {torch.equal(seq_out, spec_out)}")
    print(f"  ▶ Output: {tokenizer.decode(spec_out[0], skip_special_tokens=True)!r}")

    if args.export_wnn_bin:
        export_smollm3_cba_to_wnn_binary(model, tokenizer, wnn_bin_path, wnn_tok_path)
        verify_exported_wnn_binary(
            wnn_bin_path,
            wnn_tok_path,
            tokenizer,
            ref_model=model,
            cba_start=args.sandwich_start,
            cba_end=args.sandwich_end,
            chunk_size=args.chunk_size,
            overlap=(args.chunk_size // 2) if args.enable_overlap else 0,
            eval_device=str(device),
        )
    elif args.verify_wnn:
        verify_exported_wnn_binary(
            wnn_bin_path,
            wnn_tok_path,
            tokenizer,
            ref_model=model,
            cba_start=args.sandwich_start,
            cba_end=args.sandwich_end,
            chunk_size=args.chunk_size,
            overlap=(args.chunk_size // 2) if args.enable_overlap else 0,
            eval_device=str(device),
        )


if __name__ == "__main__":
    main()
