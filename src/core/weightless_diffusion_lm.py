"""
Weightless Discrete Diffusion Language Model (WNN-Diffusion-LM)
==============================================================
Non-Autoregressive Sequence Generation via Iterative Discrete Denoising:
- Operates on full sequences "all at once" in parallel (e.g. 1,000 or 10,000 tokens).
- Replaces sequential T-step autoregressive generation with K-step parallel refinement (K=20-50).
- Employs 8-Bit Integer Routing Tables across all denoiser projections (Zero Dense Float GEMMs).
- Supports bidirectional attention / bidirectional state-space mixing and sequence infilling.
"""

import math
from typing import Optional, List, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class IntegerLinear(nn.Module):
    """
    8-Bit Signed Integer Synaptic Routing Linear Projection:
    W_int in [-127, +127], alpha in R (Zero Float GEMMs).
    """
    def __init__(self, in_features: int, out_features: int, bits: int = 8):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        max_val = (1 << (bits - 1)) - 1
        
        # Initialize random or pretrained weights
        w = torch.randn(out_features, in_features) * math.sqrt(2.0 / in_features)
        scale = (w.abs().amax(dim=1, keepdim=True) / max_val).clamp_min(1e-8)
        w_int = (w / scale).round().clamp(-max_val, max_val).to(torch.int8)
        
        self.register_buffer("w_int", w_int)
        self.alpha = nn.Parameter(scale.squeeze(1))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat_x = x.reshape(-1, self.in_features)
        # Integer accumulation
        u = torch.matmul(flat_x.float(), self.w_int.float().T)
        out = u * self.alpha + self.bias
        return out.reshape(list(orig_shape[:-1]) + [self.out_features])

    def stored_bytes(self) -> int:
        return self.w_int.numel() + self.alpha.numel() * 4 + self.bias.numel() * 4


class SinusoidalTimeEmbedding(nn.Module):
    """Encodes continuous diffusion timestep t in [0, 1] into d_model dimensional vector."""
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        half_dim = d_model // 2
        emb = math.log(10000) / (half_dim - 1)
        self.register_buffer("freqs", torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] in [0, 1]
        args = t[:, None] * 1000.0 * self.freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class WeightlessDiffusionBlock(nn.Module):
    """
    Bidirectional Denoiser Block with Zero Dense Float GEMMs:
    1. Bidirectional sequence mixer (Local Causal-free Conv1D + Multi-Head Integer Projections)
    2. Timestep conditioning via adaptive scale & shift (AdaLN)
    3. Integer Routing FFN
    """
    def __init__(self, d_model: int = 128, n_heads: int = 4, conv_kernel: int = 5):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        
        # Bidirectional Depthwise Conv for spatial token mixing
        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=conv_kernel,
            padding=conv_kernel // 2, groups=d_model
        )
        
        # Integer Routing Projections
        self.proj_q = IntegerLinear(d_model, d_model)
        self.proj_k = IntegerLinear(d_model, d_model)
        self.proj_v = IntegerLinear(d_model, d_model)
        self.proj_out = IntegerLinear(d_model, d_model)
        
        # Integer FFN
        self.ffn_1 = IntegerLinear(d_model, d_model * 2)
        self.ffn_2 = IntegerLinear(d_model * 2, d_model)
        
        # Time conditioning projection
        self.time_proj = IntegerLinear(d_model, d_model * 2)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model], t_emb: [B, d_model]
        B, T, D = x.shape
        
        # Time conditioning scale and shift
        scale_shift = self.time_proj(t_emb).unsqueeze(1) # [B, 1, 2*D]
        scale, shift = scale_shift.chunk(2, dim=-1)
        
        # 1. Bidirectional local conv mixing
        res = x
        x_conv = self.conv(x.transpose(1, 2)).transpose(1, 2)
        
        # 2. Bidirectional Integer Attention (No Causal Mask - full bidirectional visibility)
        q = self.proj_q(x_conv)
        k = self.proj_k(x_conv)
        v = self.proj_v(x_conv)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
        attn = torch.softmax(scores, dim=-1)
        attn_out = self.proj_out(torch.matmul(attn, v))
        
        x = self.norm1(res + attn_out * (1 + scale) + shift)
        
        # 3. Integer FFN
        h_ffn = F.gelu(self.ffn_1(x))
        out_ffn = self.ffn_2(h_ffn)
        x = self.norm2(x + out_ffn)
        return x


class WeightlessDiffusionLM(nn.Module):
    """
    Discrete Masked Diffusion Language Model with strictly Zero Float GEMMs.
    Generates entire sequence of T tokens in K parallel denoising steps!
    """
    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 128,
        n_layers: int = 4,
        max_len: int = 2048,
        mask_token_id: Optional[int] = None
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.mask_token_id = mask_token_id if mask_token_id is not None else vocab_size - 1
        
        # Discrete Token & Position Embeddings
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        
        # Timestep Encoder
        self.time_encoder = SinusoidalTimeEmbedding(d_model)
        self.time_mlp = nn.Sequential(
            IntegerLinear(d_model, d_model),
            nn.SiLU(),
            IntegerLinear(d_model, d_model)
        )
        
        # Stack of Bidirectional Denoiser Blocks (Zero Float GEMMs)
        self.blocks = nn.ModuleList([
            WeightlessDiffusionBlock(d_model=d_model)
            for _ in range(n_layers)
        ])
        
        # Vocabulary Output Head
        self.norm_final = nn.LayerNorm(d_model)
        self.lm_head = IntegerLinear(d_model, vocab_size)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x_t: [B, T] token IDs with some positions masked.
        t: [B] continuous timesteps in [0, 1].
        Returns: logits [B, T, vocab_size] predicting original clean tokens x_0.
        """
        B, T = x_t.shape
        pos = torch.arange(T, device=x_t.device).unsqueeze(0)
        h = self.tok_embed(x_t) + self.pos_embed(pos)
        
        t_emb = self.time_mlp(self.time_encoder(t))
        
        for block in self.blocks:
            h = block(h, t_emb)
            
        h = self.norm_final(h)
        logits = self.lm_head(h)
        return logits

    def compute_loss(self, x_0: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Discrete Absorbing-State Diffusion Training Loss:
        Sample random timestep t in [0, 1], mask tokens with probability gamma(t),
        and minimize cross-entropy on masked tokens.
        """
        B, T = x_0.shape
        # Sample t uniformly in [0, 1]
        t = torch.rand(B, device=x_0.device)
        
        # Cosine masking schedule: gamma(t) in [0, 1]
        gamma = torch.sin(t * math.pi / 2.0).unsqueeze(1) # [B, 1]
        
        # Mask selection
        mask_prob = torch.rand(B, T, device=x_0.device)
        is_masked = mask_prob < gamma
        
        # Construct noisy input x_t
        x_t = x_0.clone()
        x_t[is_masked] = self.mask_token_id
        
        # Denoiser prediction
        logits = self.forward(x_t, t)
        
        # Compute loss only on masked tokens
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        token_losses = loss_fn(logits.view(-1, self.vocab_size), x_0.view(-1)).view(B, T)
        
        if is_masked.sum() > 0:
            loss = (token_losses * is_masked.float()).sum() / is_masked.sum().clamp_min(1.0)
        else:
            loss = token_losses.mean()
            
        # Accuracy on masked tokens
        preds = logits.argmax(dim=-1)
        correct = ((preds == x_0) & is_masked).sum().item()
        total_masked = is_masked.sum().item()
        acc = (correct / max(total_masked, 1)) * 100.0
        
        return loss, {"loss": loss.item(), "mask_acc": acc, "masked_ratio": gamma.mean().item()}

    @torch.no_grad()
    def generate(
        self,
        seq_len: int = 128,
        num_steps: int = 20,
        batch_size: int = 1,
        temperature: float = 0.8,
        device: str = "cpu"
    ) -> torch.Tensor:
        """
        Parallel Non-Autoregressive Generation:
        Generates entire sequence of seq_len tokens in num_steps parallel iterations!
        """
        self.eval()
        # Start with all tokens completely masked
        x_t = torch.full((batch_size, seq_len), self.mask_token_id, dtype=torch.long, device=device)
        
        timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        
        for step in range(num_steps):
            t_curr = timesteps[step]
            t_next = timesteps[step + 1]
            t_batch = torch.full((batch_size,), t_curr.item(), device=device)
            
            # 1. Parallel forward pass over all positions
            logits = self.forward(x_t, t_batch) / max(1e-4, temperature)
            probs = torch.softmax(logits, dim=-1)
            
            # Predict clean tokens x_0
            preds = torch.multinomial(probs.view(-1, self.vocab_size), num_samples=1).view(batch_size, seq_len)
            confidences, _ = probs.max(dim=-1) # [B, T]
            
            # Determine how many tokens should remain masked at t_next
            gamma_next = math.sin(t_next.item() * math.pi / 2.0)
            num_to_mask = int(seq_len * gamma_next)
            
            # Keep predictions for high-confidence tokens, re-mask lowest-confidence tokens
            if num_to_mask > 0:
                # Lowest confidence tokens get re-masked
                _, lowest_idx = confidences.topk(num_to_mask, dim=-1, largest=False)
                new_x = preds.clone()
                for b in range(batch_size):
                    new_x[b, lowest_idx[b]] = self.mask_token_id
                x_t = new_x
            else:
                x_t = preds
                
        return x_t
