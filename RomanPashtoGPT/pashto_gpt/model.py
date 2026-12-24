"""Character-level GPT model and checkpoint helpers."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BLOCK_SIZE, DROPOUT, N_EMBD, N_HEAD, N_LAYER


class CausalSelfAttention(nn.Module):
    """Causal self-attention using PyTorch's fused SDPA kernel.

    Parameter names match nn.MultiheadAttention (in_proj_weight,
    in_proj_bias, out_proj), so the existing checkpoints load directly.
    """

    def __init__(self) -> None:
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.empty(3 * N_EMBD, N_EMBD))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * N_EMBD))
        self.out_proj = nn.Linear(N_EMBD, N_EMBD)
        self.drop = nn.Dropout(DROPOUT)
        nn.init.xavier_uniform_(self.in_proj_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.split(c, dim=-1)
        head_dim = c // N_HEAD
        q = q.view(b, t, N_HEAD, head_dim).transpose(1, 2)
        k = k.view(b, t, N_HEAD, head_dim).transpose(1, 2)
        v = v.view(b, t, N_HEAD, head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.drop(self.out_proj(y))


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.attn = CausalSelfAttention()
        self.mlp = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.GELU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab_size, N_EMBD)
        self.pos = nn.Embedding(BLOCK_SIZE, N_EMBD)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(idx.size(1), device=idx.device)
        x = self.tok(idx) + self.pos(positions)
        return self.head(self.ln(self.blocks(x)))


def save_checkpoint(model: GPT, chars: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({"model": state, "chars": chars}, path)


def load_checkpoint(
    path: Path, device: str | torch.device = "cpu"
) -> tuple[GPT, list[str]]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    chars: list[str] = checkpoint["chars"]
    model = GPT(len(chars)).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, chars
