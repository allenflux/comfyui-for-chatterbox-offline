"""PyTorch inference blocks for S3Gen's fixed self-attention + GELU checkpoint.

Keep the original parameter hierarchy. The model loads its state strictly,
including the output bias and the wider Q/K/V projections.
"""
import torch
from torch import nn
from torch.nn import functional as F


class SelfAttention(nn.Module):
    def __init__(self, dim, heads, head_dim, dropout):
        super().__init__()
        width = heads * head_dim
        self.heads = heads
        self.to_q = nn.Linear(dim, width, bias=False)
        self.to_k = nn.Linear(dim, width, bias=False)
        self.to_v = nn.Linear(dim, width, bias=False)
        self.to_out = nn.Sequential(nn.Linear(width, dim), nn.Dropout(dropout))

    def forward(self, x, bias):
        batch, length, _ = x.shape
        def project(layer):
            return layer(x).reshape(batch, length, self.heads, -1).transpose(1, 2)
        if bias is not None and bias.ndim == 3:
            bias = bias[:, None]
        result = F.scaled_dot_product_attention(
            project(self.to_q), project(self.to_k), project(self.to_v), attn_mask=bias
        )
        return self.to_out(result.transpose(1, 2).reshape(batch, length, -1))


class ProjectGELU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, 4 * dim)

    def forward(self, x):
        return F.gelu(self.proj(x))


class FeedForward(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(ProjectGELU(dim), nn.Dropout(dropout), nn.Linear(4 * dim, dim))

    def forward(self, x):
        return self.net(x)


class BasicTransformerBlock(nn.Module):
    def __init__(self, dim, num_attention_heads, attention_head_dim, dropout, activation_fn):
        super().__init__()
        if activation_fn != "gelu":
            raise ValueError(f"Unexpected S3Gen checkpoint activation: {activation_fn}")
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = SelfAttention(dim, num_attention_heads, attention_head_dim, dropout)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, dropout)

    def forward(self, hidden_states, attention_mask=None, timestep=None):
        x = hidden_states + self.attn1(self.norm1(hidden_states), attention_mask)
        return x + self.ff(self.norm3(x))
