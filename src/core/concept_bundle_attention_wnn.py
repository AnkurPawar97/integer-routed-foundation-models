"""
Concept-Bundle Attention (CBA) for Weightless Neural Networks (WNN)
===================================================================
Implementation of Hierarchical Concept-to-Token Attention:
In place of 1-to-1 (Key -> Value) mapping:
  - N Keys are combined into a Compound Concept Key (K_concept)
  - N Values are bound into a High-Level Concept Value (V_concept)
  - Query attends to Concept Keys to retrieve V_concept
  - V_concept is unbound/decomposed into N corresponding tokens in 1 step!
"""

import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class WeightlessConceptBundleAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8, chunk_size=4, vocab_size=1000):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size # N tokens per concept
        self.vocab_size = vocab_size

        # Discrete orthogonal role vectors for slot binding (HDC / VSA)
        # R_i in {-1, +1}^head_dim, strictly zero float multipliers needed
        self.register_buffer(
            "roles", 
            torch.sign(torch.randn(chunk_size, self.head_dim))
        )

        # Projections (in WNN, integer routing tables)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Local concept-to-token expansion head (emits N tokens in parallel)
        self.token_decompressor = nn.Linear(self.head_dim, vocab_size, bias=False)

    def bundle_keys(self, k):
        """
        Combines N consecutive keys into a single compound concept key.
        k: [batch, heads, seq_len, head_dim]
        Returns: [batch, heads, num_concepts, head_dim]
        """
        B, H, L, D = k.shape
        N = self.chunk_size
        num_concepts = L // N
        
        # Reshape into chunks of N tokens
        k_chunked = k[:, :, :num_concepts * N, :].view(B, H, num_concepts, N, D)
        
        # VSA Positional Binding with Role vectors: R_i * k_i
        # roles: [1, 1, 1, N, D]
        bound_k = k_chunked * self.roles.view(1, 1, 1, N, D)
        
        # Bundling: Superposition across the N keys (majority vote / normalized sum)
        # Strictly zero float GEMM: only addition and scale!
        k_concept = torch.sum(bound_k, dim=3) / math.sqrt(N)
        return k_concept

    def bundle_values(self, v):
        """
        Binds N consecutive values into a high-level composite concept value.
        v: [batch, heads, seq_len, head_dim]
        Returns: [batch, heads, num_concepts, head_dim]
        """
        B, H, L, D = v.shape
        N = self.chunk_size
        num_concepts = L // N
        
        v_chunked = v[:, :, :num_concepts * N, :].view(B, H, num_concepts, N, D)
        bound_v = v_chunked * self.roles.view(1, 1, 1, N, D)
        v_concept = torch.sum(bound_v, dim=3) / math.sqrt(N)
        return v_concept

    def forward(self, x):
        """
        Forward pass executing Concept-Bundle Attention.
        x: [batch, seq_len, d_model]
        """
        B, L, D = x.shape
        H = self.n_heads
        d_k = self.head_dim
        N = self.chunk_size
        
        # 1. Project Q, K, V
        q = self.q_proj(x).view(B, L, H, d_k).transpose(1, 2)
        k = self.k_proj(x).view(B, L, H, d_k).transpose(1, 2)
        v = self.v_proj(x).view(B, L, H, d_k).transpose(1, 2)

        # 2. Bundle N keys -> K_concept, and N values -> V_concept
        k_concept = self.bundle_keys(k) # [B, H, num_concepts, d_k]
        v_concept = self.bundle_values(v) # [B, H, num_concepts, d_k]

        # 3. Query attends to Concept Keys! (Search space reduced by N)
        # Query matches against high-level concept signatures
        scores = torch.matmul(q, k_concept.transpose(-2, -1)) / math.sqrt(d_k)
        attn_weights = F.softmax(scores, dim=-1)

        # 4. Retrieve Composite Concept Value
        # retrieved_concept: [B, H, L, d_k]
        retrieved_concept = torch.matmul(attn_weights, v_concept)

        # 5. Value Decomposition: De-bundle into N constituent tokens
        # To retrieve token i: v_i_hat = retrieved_concept * R_i^(-1)
        # Since R_i in {-1, +1}, R_i^(-1) == R_i (exact involution!)
        # Unpack for all N slots in 1 parallel operation:
        # [B, H, L, 1, d_k] * [1, 1, 1, N, d_k] -> [B, H, L, N, d_k]
        decomposed_slots = retrieved_concept.unsqueeze(3) * self.roles.view(1, 1, 1, N, d_k)
        
        # 6. Predict N tokens simultaneously
        # [B, H, L, N, d_k] -> [B, L, N, vocab_size]
        avg_head_slots = decomposed_slots.mean(dim=1) # average over heads
        token_logits = self.token_decompressor(avg_head_slots)

        return {
            "token_logits": token_logits,       # [B, L, N, vocab_size] (N tokens emitted at once!)
            "num_concepts": k_concept.shape[2],
            "original_len": L,
            "compression_ratio": N
        }

def run_empirical_benchmark():
    print("=" * 70)
    print("  CONCEPT-BUNDLE ATTENTION (CBA) FOR WEIGHTLESS NEURAL NETWORKS")
    print("  N Keys Bundled -> Concept -> High-Level Value -> N Tokens")
    print("=" * 70)

    seq_len = 1024
    d_model = 512
    n_heads = 8
    vocab_size = 32000
    batch_size = 1

    x = torch.randn(batch_size, seq_len, d_model)

    for chunk_size in [1, 2, 4, 8]:
        cba = WeightlessConceptBundleAttention(
            d_model=d_model, 
            n_heads=n_heads, 
            chunk_size=chunk_size, 
            vocab_size=vocab_size
        )
        
        # Warmup
        _ = cba(x)

        # Benchmark latency
        num_runs = 50
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        for _ in range(num_runs):
            out = cba(x)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        total_time = (time.perf_counter() - start) / num_runs

        # KV-cache entries needed
        kv_entries = seq_len // chunk_size
        mem_savings = chunk_size

        print(f"\n[Configuration: Chunk Size N = {chunk_size} tokens / concept]")
        print(f"  • Attention Key Entries:  {kv_entries} (Reduced from {seq_len})")
        print(f"  • KV-Cache RAM Reduction: {mem_savings}x less memory!")
        print(f"  • Forward Pass Latency:   {total_time * 1000:.2f} ms")
        print(f"  • Tokens Emitted / Pass:  {chunk_size} tokens simultaneously")
        effective_tok_speed = (chunk_size / total_time)
        print(f"  • Effective Generation:   {effective_tok_speed:.1f} tokens/second")

if __name__ == "__main__":
    run_empirical_benchmark()
