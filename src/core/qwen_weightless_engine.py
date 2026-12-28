"""
Qwen Weightless Neural Network Transformation & Compression Engine
==================================================================
Transforms Qwen3-4B / Qwen2.5 Transformer architectures into discrete
Weightless Neural Networks with strictly 0 dense float GEMMs.

Supports:
- Hamilton Integer Routing (8-bit Attention / 4-bit SwiGLU FFNs)
- Closed-form least-squares 1D neuron scales: alpha_j* = (w_j^T w_int_j) / ||w_int_j||^2
- Two-Network Meta-Compression (Base Network + Codebook Meta-Dictionary Generator)
- Grouped Query Attention (GQA) & SwiGLU zero-GEMM integer dot products
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, List


class ScaledIntegerLinear(nn.Module):
    """
    Weightless Linear Layer with strictly 0 dense float GEMMs.
    Weights are stored as discrete signed integers (int8 or int4 packed).
    Execution: y = alpha * (x_quant @ W_int.T)
    Accumulation is strictly integer (int32).
    """
    def __init__(self, in_features: int, out_features: int, n_bits: int = 8, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_bits = n_bits
        self.qmax = (1 << (n_bits - 1)) - 1
        self.qmin = -(1 << (n_bits - 1))

        # Discrete integer weights
        self.register_buffer("weight_int", torch.zeros((out_features, in_features), dtype=torch.int8))
        # 1D Float scales per output neuron
        self.register_buffer("scales", torch.ones((out_features,), dtype=torch.float32))

        if bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.float32))
        else:
            self.bias = None

    @torch.no_grad()
    def convert_from_float(self, float_weight: torch.Tensor, float_bias: Optional[torch.Tensor] = None):
        """
        Converts continuous float weights to discrete Hamilton integers
        with least-squares optimal neuron scales:
        alpha_j* = (w_j^T w_int_j) / ||w_int_j||^2
        """
        W = float_weight.to(torch.float32)
        # Symmetrical quantization per neuron (row-wise)
        max_abs = W.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        initial_scale = max_abs / self.qmax
        W_int = torch.clamp(torch.round(W / initial_scale), self.qmin, self.qmax)

        # Closed-form least squares refinement for alpha_j*
        denom = (W_int ** 2).sum(dim=1).clamp(min=1e-8)
        numer = (W * W_int).sum(dim=1)
        optimal_alpha = numer / denom

        self.weight_int.copy_(W_int.to(torch.int8))
        self.scales.copy_(optimal_alpha.to(torch.float32))

        if float_bias is not None and self.bias is not None:
            self.bias.copy_(float_bias.to(torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with strictly 0 dense float GEMMs:
        Accumulates via integer dot product, then scales by 1D float scale.
        """
        orig_shape = x.shape
        x_flat = x.view(-1, self.in_features)

        # Quantize input activation on the fly to integer
        x_max = x_flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        x_scale = x_max / 127.0
        x_int = torch.clamp(torch.round(x_flat / x_scale), -128, 127).to(torch.int8)

        # Strict integer matrix multiplication: (N, in_features) x (in_features, out_features)
        # Using int32 accumulation
        out_int32 = torch.matmul(x_int.to(torch.int32), self.weight_int.t().to(torch.int32))

        # Final rescale: (N, out_features) * (1, out_features) * (N, 1)
        out_float = out_int32.to(torch.float32) * (x_scale * self.scales.unsqueeze(0))

        if self.bias is not None:
            out_float = out_float + self.bias.unsqueeze(0)

        return out_float.view(*orig_shape[:-1], self.out_features)


class MetaNetworkCompressedLinear(nn.Module):
    """
    Two-Network Meta-Compressed Linear Layer.
    Weights are represented via a compact Dictionary Codebook (Meta-Network)
    and spatial tile indices (Base Network).
    Compression: 0.25 bytes/param for 4x4 tiles with K=256 dictionary.
    """
    def __init__(self, in_features: int, out_features: int, tile_size: int = 4, codebook_size: int = 256):
        super().__init__()
        assert in_features % tile_size == 0 and out_features % tile_size == 0
        self.in_features = in_features
        self.out_features = out_features
        self.tile_size = tile_size
        self.codebook_size = codebook_size
        self.n_tiles_out = out_features // tile_size
        self.n_tiles_in = in_features // tile_size

        # Meta-Network: Dictionary Codebook of shape (codebook_size, tile_size * tile_size)
        self.register_buffer("codebook", torch.zeros((codebook_size, tile_size * tile_size), dtype=torch.int8))
        # Base Network: Tile index routing map of shape (n_tiles_out, n_tiles_in)
        self.register_buffer("tile_indices", torch.zeros((self.n_tiles_out, self.n_tiles_in), dtype=torch.uint8))
        # 1D Float scales per output neuron
        self.register_buffer("scales", torch.ones((out_features,), dtype=torch.float32))

    @torch.no_grad()
    def compress_from_integer(self, weight_int: torch.Tensor, scales: torch.Tensor):
        """
        Compresses an existing discrete integer weight matrix into
        Meta-Network Codebook + Base Tile Indices using k-means vector quantization.
        """
        self.scales.copy_(scales)
        W = weight_int.float()
        ts = self.tile_size

        # Reshape into tiles: (n_tiles_out, n_tiles_in, ts, ts) -> (N_tiles, ts*ts)
        tiles = W.view(self.n_tiles_out, ts, self.n_tiles_in, ts).permute(0, 2, 1, 3).contiguous()
        tiles_flat = tiles.view(-1, ts * ts)  # (N_tiles, 16)

        # K-Means clustering to create Meta-Network Dictionary
        N_tiles = tiles_flat.shape[0]
        K = min(self.codebook_size, N_tiles)
        indices = torch.randperm(N_tiles)[:K]
        centroids = tiles_flat[indices].clone()

        # 5 fast k-means iterations
        for _ in range(5):
            dists = torch.cdist(tiles_flat, centroids)  # (N_tiles, K)
            assign = torch.argmin(dists, dim=1)
            for k in range(K):
                mask = (assign == k)
                if mask.any():
                    centroids[k] = tiles_flat[mask].mean(dim=0)

        # Quantize centroids to int8
        codebook_int = torch.clamp(torch.round(centroids), -128, 127).to(torch.int8)
        self.codebook.copy_(codebook_int)

        # Assign final indices
        final_dists = torch.cdist(tiles_flat, codebook_int.float())
        final_assign = torch.argmin(final_dists, dim=1).view(self.n_tiles_out, self.n_tiles_in)
        self.tile_indices.copy_(final_assign.to(torch.uint8))

    def reconstruct_weight_int(self) -> torch.Tensor:
        """
        Reconstructs the discrete integer weight matrix on-demand
        for zero-GEMM integer matrix multiplication.
        """
        ts = self.tile_size
        tiles = self.codebook[self.tile_indices.long()]  # (n_tiles_out, n_tiles_in, 16)
        tiles = tiles.view(self.n_tiles_out, self.n_tiles_in, ts, ts)
        W_recon = tiles.permute(0, 2, 1, 3).contiguous().view(self.out_features, self.in_features)
        return W_recon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.view(-1, self.in_features)

        # On-the-fly input quantization
        x_max = x_flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        x_scale = x_max / 127.0
        x_int = torch.clamp(torch.round(x_flat / x_scale), -128, 127).to(torch.int8)

        W_int = self.reconstruct_weight_int()
        out_int32 = torch.matmul(x_int.to(torch.int32), W_int.t().to(torch.int32))
        out_float = out_int32.to(torch.float32) * (x_scale * self.scales.unsqueeze(0))
        return out_float.view(*orig_shape[:-1], self.out_features)


def compute_qwen_weightless_footprint(
    num_layers: int = 36,
    hidden_size: int = 2560,
    intermediate_size: int = 9728,
    num_attention_heads: int = 32,
    num_key_value_heads: int = 8,
    head_dim: int = 128,
    vocab_size: int = 151936,
    num_meta_layers: int = 12
) -> Dict[str, Any]:
    """
    Computes exact parameter counts, byte sizes, and compression ratios
    for Baseline Float16 vs Full 8-bit WNN vs Mixed WNN vs Meta-Network WNN.
    """
    # Projections
    q_params = hidden_size * (num_attention_heads * head_dim)
    k_params = hidden_size * (num_key_value_heads * head_dim)
    v_params = hidden_size * (num_key_value_heads * head_dim)
    o_params = (num_attention_heads * head_dim) * hidden_size
    attn_params_per_layer = q_params + k_params + v_params + o_params

    gate_params = hidden_size * intermediate_size
    up_params = hidden_size * intermediate_size
    down_params = intermediate_size * hidden_size
    ffn_params_per_layer = gate_params + up_params + down_params

    norm_params_per_layer = hidden_size * 2
    total_layer_params = attn_params_per_layer + ffn_params_per_layer + norm_params_per_layer

    total_layers_params = total_layer_params * num_layers
    embed_params = vocab_size * hidden_size
    grand_total_params = total_layers_params + embed_params + hidden_size

    # Byte calculations:
    # 1. Baseline FP16 / BF16: 2 bytes per param
    base_bytes = grand_total_params * 2

    # 2. Full 8-bit Integer WNN:
    # 1 byte per weight param + 4 bytes per scale (1 scale per out_feature)
    scales_per_layer_bytes = ((num_attention_heads * head_dim) + (num_key_value_heads * head_dim) * 2 + hidden_size + intermediate_size * 2 + hidden_size) * 4
    wnn_8bit_bytes = (
        (attn_params_per_layer + ffn_params_per_layer) * 1 + scales_per_layer_bytes + norm_params_per_layer * 2
    ) * num_layers + (embed_params * 1 + vocab_size * 4) + hidden_size * 2

    # 3. Mixed Precision WNN (8-bit Attention, 4-bit FFN):
    wnn_mixed_bytes = (
        (attn_params_per_layer * 1) + (ffn_params_per_layer * 0.5) + scales_per_layer_bytes + norm_params_per_layer * 2
    ) * num_layers + (embed_params * 1 + vocab_size * 4) + hidden_size * 2

    # 4. Meta-Network WNN (Mixed WNN + Meta-Dictionary on num_meta_layers FFNs):
    # Meta compression: 4x4 tile codebook = 0.25 bytes/param
    meta_savings_per_layer = ffn_params_per_layer * (0.5 - 0.25)
    wnn_meta_bytes = wnn_mixed_bytes - (meta_savings_per_layer * num_meta_layers)

    to_mb = lambda b: b / (1024 * 1024)
    to_gb = lambda b: b / (1024 * 1024 * 1024)

    return {
        "grand_total_params": grand_total_params,
        "grand_total_params_b": grand_total_params / 1e9,
        "attn_params_per_layer": attn_params_per_layer,
        "ffn_params_per_layer": ffn_params_per_layer,
        "layer_params": total_layer_params,
        "embed_params": embed_params,
        "baseline_fp16_gb": to_gb(base_bytes),
        "wnn_8bit_gb": to_gb(wnn_8bit_bytes),
        "wnn_mixed_gb": to_gb(wnn_mixed_bytes),
        "wnn_meta_gb": to_gb(wnn_meta_bytes),
        "mixed_savings_pct": (1.0 - wnn_mixed_bytes / base_bytes) * 100,
        "meta_savings_pct": (1.0 - wnn_meta_bytes / base_bytes) * 100,
    }


if __name__ == "__main__":
    print("Testing Qwen Weightless Transformation & Compression Engine...")
    footprint = compute_qwen_weightless_footprint()
    print(f"Total Parameters: {footprint['grand_total_params_b']:.3f} Billion")
    print(f"Baseline FP16 Memory: {footprint['baseline_fp16_gb']:.2f} GB")
    print(f"Full 8-bit WNN Memory: {footprint['wnn_8bit_gb']:.2f} GB")
    print(f"Mixed 8b/4b WNN Memory: {footprint['wnn_mixed_gb']:.2f} GB ({footprint['mixed_savings_pct']:.1f}% reduction)")
    print(f"Meta-Network WNN Memory: {footprint['wnn_meta_gb']:.2f} GB ({footprint['meta_savings_pct']:.1f}% reduction)")

    # Test numerical zero-GEMM accuracy on a sample Qwen3 projection
    print("\nVerifying ScaledIntegerLinear Zero-GEMM numerical precision...")
    in_dim, out_dim = 2560, 4096
    float_linear = nn.Linear(in_dim, out_dim, bias=False)
    wnn_linear = ScaledIntegerLinear(in_dim, out_dim, n_bits=8, bias=False)
    wnn_linear.convert_from_float(float_linear.weight)

    x = torch.randn(2, 16, in_dim)
    y_float = float_linear(x)
    y_wnn = wnn_linear(x)

    cos_sim = F.cosine_similarity(y_float.view(-1, out_dim), y_wnn.view(-1, out_dim), dim=1).mean().item()
    rel_err = (torch.norm(y_float - y_wnn) / torch.norm(y_float)).item()
    print(f"Cosine Similarity (Float vs WNN): {cos_sim:.5f}")
    print(f"Relative Error: {rel_err:.5f}")
    assert cos_sim > 0.99, "Cosine similarity must exceed 0.99 for 8-bit WNN projection"
    print("Zero-GEMM Numerical Verification PASSED!")
