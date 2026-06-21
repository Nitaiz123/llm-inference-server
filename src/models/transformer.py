"""
Transformer model implementation for inference.

Implements a GPT-style decoder-only transformer with:
  - Multi-head causal self-attention
  - KV-cache for incremental decoding (avoids recomputing past keys/values)
  - RMSNorm (used by LLaMA/Mistral instead of LayerNorm)
  - SwiGLU activation (used by LLaMA family)
  - Rotary Position Embeddings (RoPE)
  - Grouped Query Attention (GQA) support

This is the same architecture used by LLaMA 2/3, Mistral, and Falcon.

References:
  - Vaswani et al. (2017). Attention Is All You Need.
  - Touvron et al. (2023). LLaMA 2: Open Foundation and Fine-Tuned Chat Models.
  - Su et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- Model Configuration ----

@dataclass
class ModelConfig:
    """Configuration for a GPT-style decoder-only transformer."""
    vocab_size: int = 32000
    hidden_size: int = 512
    num_layers: int = 6
    num_heads: int = 8
    num_kv_heads: int = 8          # For GQA: num_kv_heads <= num_heads
    intermediate_size: int = 1024  # FFN hidden dim (SwiGLU)
    max_seq_len: int = 2048
    dropout: float = 0.0
    rope_theta: float = 10000.0    # RoPE base frequency
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True

    # Quantization settings
    quantize: bool = False
    quant_bits: int = 8

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def num_kv_groups(self) -> int:
        """Number of query heads per KV head (for GQA)."""
        return self.num_heads // self.num_kv_heads


# ---- RMSNorm ----

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    Used by LLaMA/Mistral instead of standard LayerNorm.
    Faster: no mean subtraction, just RMS scaling.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS over last dimension
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


# ---- Rotary Position Embeddings (RoPE) ----

class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embeddings (RoPE).

    Encodes position information by rotating query/key vectors in 2D subspaces.
    Unlike absolute positional embeddings, RoPE:
      - Naturally encodes relative positions
      - Generalizes to longer sequences at inference time
      - Has no learned parameters
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        # Compute inverse frequencies for each pair of dimensions
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cache", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cache", emb.sin()[None, None, :, :])

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate the last dimension: [x1, x2] -> [-x2, x1]."""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [batch, seq_len]
        # cos_cache: [1, 1, max_seq_len, head_dim]
        # We need: [batch, 1, seq_len, head_dim] to broadcast over heads
        seq_len = position_ids.shape[-1]
        # Gather the cos/sin values for these positions
        # cos_cache is [1, 1, max_seq_len, head_dim]; index on dim 2
        cos = self.cos_cache[0, 0, position_ids, :]  # [batch, seq_len, head_dim]
        sin = self.sin_cache[0, 0, position_ids, :]  # [batch, seq_len, head_dim]
        # Reshape to [batch, 1, seq_len, head_dim] for broadcasting over heads
        cos = cos.unsqueeze(1)  # [batch, 1, seq_len, head_dim]
        sin = sin.unsqueeze(1)  # [batch, 1, seq_len, head_dim]
        q_rot = q * cos + self._rotate_half(q) * sin
        k_rot = k * cos + self._rotate_half(k) * sin
        return q_rot, k_rot


# ---- KV Cache ----

class KVCache:
    """
    Key-Value cache for incremental (autoregressive) decoding.

    During generation, we avoid recomputing attention for past tokens
    by caching their key and value projections. This reduces per-step
    complexity from O(n²) to O(n) where n is the current sequence length.

    The cache is pre-allocated to max_seq_len for efficiency.
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self._cache_k = torch.zeros(
            num_layers, batch_size, num_kv_heads, max_seq_len, head_dim,
            device=device, dtype=dtype
        )
        self._cache_v = torch.zeros(
            num_layers, batch_size, num_kv_heads, max_seq_len, head_dim,
            device=device, dtype=dtype
        )
        self._seq_len = 0

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Append new K/V to the cache and return the full cached K/V.

        Args:
            layer_idx: Which transformer layer this is for
            k: New keys  [batch, num_kv_heads, seq_len, head_dim]
            v: New values [batch, num_kv_heads, seq_len, head_dim]

        Returns:
            Full cached keys and values up to current position
        """
        new_len = k.shape[2]
        end = self._seq_len + new_len
        self._cache_k[layer_idx, :, :, self._seq_len:end, :] = k
        self._cache_v[layer_idx, :, :, self._seq_len:end, :] = v
        if layer_idx == self.num_layers - 1:
            self._seq_len = end
        return (
            self._cache_k[layer_idx, :, :, :end, :],
            self._cache_v[layer_idx, :, :, :end, :],
        )

    def reset(self) -> None:
        self._seq_len = 0
        self._cache_k.zero_()
        self._cache_v.zero_()

    def memory_bytes(self) -> int:
        return (self._cache_k.numel() + self._cache_v.numel()) * self._cache_k.element_size()


# ---- Multi-Head Attention with GQA ----

class GroupedQueryAttention(nn.Module):
    """
    Multi-head attention with Grouped Query Attention (GQA) support.

    GQA reduces KV cache memory by sharing key/value heads across
    multiple query heads. With num_kv_heads=1, this becomes MQA
    (Multi-Query Attention). With num_kv_heads=num_heads, it's standard MHA.

    Used by LLaMA 2 70B, Mistral 7B, Falcon, etc.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size

        self.q_proj = nn.Linear(config.hidden_size, config.num_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_heads * config.head_dim, config.hidden_size, bias=False)

        self.rotary_emb = RotaryEmbedding(
            config.head_dim, config.max_seq_len, config.rope_theta
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape

        # Project to Q, K, V
        q = self.q_proj(hidden_states).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE (before KV cache update, on the raw kv_heads)
        q, k = self.rotary_emb(q, k, position_ids)

        # Update KV cache (store with num_kv_heads, not expanded)
        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v)

        # Expand K/V for GQA: repeat KV heads to match Q heads
        # k: [batch, num_kv_heads, seq, head_dim] -> [batch, num_heads, seq, head_dim]
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)  # [batch, num_heads, seq, head_dim]
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        # Scaled dot-product attention
        # q: [batch, num_heads, q_len, head_dim]
        # k: [batch, num_heads, kv_len, head_dim]
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Apply causal mask
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Compute output
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.hidden_size)
        return self.o_proj(out)


# ---- SwiGLU Feed-Forward Network ----

class SwiGLUFFN(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    SwiGLU(x) = Swish(xW1) ⊗ (xW2)

    Used by LLaMA, PaLM, and other modern LLMs. Outperforms ReLU/GELU
    on language modeling benchmarks (Shazeer, 2020).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---- Transformer Block ----

class TransformerBlock(nn.Module):
    """A single transformer decoder block (pre-norm architecture)."""

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn = SwiGLUFFN(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        # Pre-norm attention with residual
        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
        hidden_states = self.attn(
            hidden_states, position_ids, attention_mask, kv_cache, self.layer_idx
        )
        hidden_states = residual + hidden_states

        # Pre-norm FFN with residual
        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states = self.ffn(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


# ---- Full Transformer Model ----

class CausalTransformer(nn.Module):
    """
    GPT-style decoder-only transformer.

    Architecture identical to LLaMA 2 (minus the tokenizer):
      - Token embeddings
      - N transformer blocks (pre-norm, RoPE, GQA, SwiGLU)
      - Final RMSNorm
      - LM head (tied to embeddings by default)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            TransformerBlock(config, i) for i in range(config.num_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights following GPT-2 scheme."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _build_causal_mask(
        self, seq_len: int, past_len: int, device: torch.device
    ) -> torch.Tensor:
        """Build a causal attention mask for the current step."""
        total_len = seq_len + past_len
        mask = torch.full((seq_len, total_len), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=past_len + 1)
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        past_len = kv_cache.seq_len if kv_cache is not None else 0

        if position_ids is None:
            position_ids = torch.arange(
                past_len, past_len + seq_len, device=input_ids.device
            ).unsqueeze(0)

        hidden_states = self.embed_tokens(input_ids)
        attention_mask = self._build_causal_mask(seq_len, past_len, input_ids.device)

        for layer in self.layers:
            hidden_states = layer(hidden_states, position_ids, attention_mask, kv_cache)

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_config(cls, config: ModelConfig) -> "CausalTransformer":
        return cls(config)

    @classmethod
    def small(cls) -> "CausalTransformer":
        """Create a small model for testing (≈ 25M params)."""
        return cls(ModelConfig(
            vocab_size=32000, hidden_size=512, num_layers=6,
            num_heads=8, num_kv_heads=4, intermediate_size=1024,
            max_seq_len=2048,
        ))

    @classmethod
    def medium(cls) -> "CausalTransformer":
        """Create a medium model (≈ 350M params, similar to GPT-2 Medium)."""
        return cls(ModelConfig(
            vocab_size=50257, hidden_size=1024, num_layers=24,
            num_heads=16, num_kv_heads=8, intermediate_size=4096,
            max_seq_len=2048,
        ))
