import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)  # flash attention when available
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class ChessNet(nn.Module):
    """65 tokens: 1 global/CLS token + 64 squares.
    Policy: 64x64 from->to logits via q.k over square tokens. Value: win-prob logit from CLS."""

    def __init__(self, d=256, layers=8, heads=8):
        super().__init__()
        self.d = d
        self.piece = nn.Embedding(13, d)
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.glob = nn.Linear(12, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.value = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, tokens, glob):
        x = self.piece(tokens.long()) + self.pos
        c = self.cls + self.glob(glob.to(x.dtype)).unsqueeze(1)
        x = torch.cat([c, x], 1)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        sq = x[:, 1:]
        logits = (self.q(sq) @ self.k(sq).transpose(1, 2)) / math.sqrt(self.d)  # (B,64,64)
        return logits.flatten(1), self.value(x[:, 0]).squeeze(-1)


def load_model(path, device="cpu"):
    """Load a train.py checkpoint for inference."""
    state = torch.load(path, map_location=device, weights_only=True)
    cfg = state["cfg"]
    model = ChessNet(cfg["d"], cfg["layers"], cfg["heads"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval()
