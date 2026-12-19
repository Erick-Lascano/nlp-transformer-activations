"""A small pre-normalized causal Transformer with matched feed-forward budgets."""
import torch
from torch import nn
from torch.nn import functional as F

VOCAB, CONTEXT, WIDTH, HEADS, DEPTH = 1024, 64, 96, 3, 2
FUNCTIONS = {"GELU": F.gelu, "GEGLU": F.gelu, "SiLU": F.silu,
             "SwiGLU": F.silu, "ReLU": F.relu, "ReGLU": F.relu}


class FeedForward(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.gated = name.endswith("GLU")
        self.act = FUNCTIONS[name]
        hidden = 256 if self.gated else 384
        self.up = nn.Linear(WIDTH, hidden * (2 if self.gated else 1), bias=False)
        self.down = nn.Linear(hidden, WIDTH, bias=False)
        assert sum(p.numel() for p in self.parameters()) == 8 * WIDTH**2

    def forward(self, x):
        z = self.up(x)
        if self.gated:
            gate, value = z.chunk(2, dim=-1)
            return self.down(self.act(gate) * value)
        return self.down(self.act(z))


class Block(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = FeedForward(name)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(att.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm2(x))


class LM(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.token = nn.Embedding(VOCAB, WIDTH)
        self.pos = nn.Parameter(torch.empty(CONTEXT, WIDTH))
        self.blocks = nn.Sequential(*(Block(name) for _ in range(DEPTH)))
        self.norm = nn.LayerNorm(WIDTH)
        nn.init.normal_(self.token.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x):
        h = self.token(x) + self.pos[:x.size(1)]
        return F.linear(self.norm(self.blocks(h)), self.token.weight)
