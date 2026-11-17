"""Text encoder + pixel-space U-Net, both trained from scratch.

Text: token + position embeddings -> pre-LN transformer -> per-token features
(for cross-attention) and a masked-mean pooled vector (added to the timestep
embedding). U-Net: ResBlocks with scale/shift conditioning, self-attention and
cross-attention to the caption tokens at the lower resolutions.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# Text encoder
# --------------------------------------------------
class TextEncoder(nn.Module):
    def __init__(self, vocab_size, max_len=64, dim=256, depth=6, heads=4, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * mlp_ratio, dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.01)

    def forward(self, ids, mask):
        """ids (B, L) long, mask (B, L) bool True=token. -> tokens (B, L, D), pooled (B, D)"""
        h = self.tok(ids) + self.pos[:, : ids.shape[1]]
        h = self.norm(self.blocks(h, src_key_padding_mask=~mask))
        m = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return h, pooled


# --------------------------------------------------
# U-Net blocks
# --------------------------------------------------
def timestep_embedding(t, dim, max_period=10000.0):
    """t in [0, 1] (B,) -> (B, dim) sinusoidal features (t scaled by 1000)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _gn(c):
    groups = next(g for g in range(min(32, c), 0, -1) if c % g == 0)  # largest divisor <= 32
    return nn.GroupNorm(groups, c)


def _zero(m):
    nn.init.zeros_(m.weight)
    if m.bias is not None:
        nn.init.zeros_(m.bias)
    return m


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.0):
        super().__init__()
        self.norm1, self.conv1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * cout)
        self.norm2, self.drop = _gn(cout), nn.Dropout(dropout)
        self.conv2 = _zero(nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.drop(F.silu(h)))
        return self.skip(x) + h


class AttnBlock(nn.Module):
    """Self-attention over pixels, then cross-attention to caption tokens."""

    def __init__(self, c, text_dim, head_dim=64):
        super().__init__()
        self.heads = max(1, c // head_dim)
        self.norm1, self.qkv = _gn(c), nn.Conv2d(c, 3 * c, 1)
        self.proj1 = _zero(nn.Conv2d(c, c, 1))
        self.norm2, self.q = _gn(c), nn.Conv2d(c, c, 1)
        self.kv = nn.Linear(text_dim, 2 * c)
        self.proj2 = _zero(nn.Conv2d(c, c, 1))

    def _split(self, t):  # (B, C, N) -> (B, heads, N, C/heads)
        b, c, n = t.shape
        return t.view(b, self.heads, c // self.heads, n).transpose(-1, -2)

    def forward(self, x, text, text_mask):
        b, c, hh, ww = x.shape
        q, k, v = self.qkv(self.norm1(x)).flatten(2).chunk(3, dim=1)
        a = F.scaled_dot_product_attention(self._split(q), self._split(k), self._split(v))
        x = x + self.proj1(a.transpose(-1, -2).reshape(b, c, hh, ww))
        q = self._split(self.q(self.norm2(x)).flatten(2))
        k, v = self.kv(text).transpose(1, 2).chunk(2, dim=1)  # (B, C, L) each
        a = F.scaled_dot_product_attention(q, self._split(k), self._split(v),
                                           attn_mask=text_mask[:, None, None, :])
        return x + self.proj2(a.transpose(-1, -2).reshape(b, c, hh, ww))


def _per_sample(v, b, device):
    """None / python number / 0-d / (B,) tensor -> float32 (B,) on device (None -> zeros)."""
    if v is None:
        return torch.zeros(b, device=device)
    v = torch.as_tensor(v, dtype=torch.float32, device=device)
    return v.expand(b) if v.ndim == 0 else v.float()


class UNet(nn.Module):
    """step_cond / guidance_cond add the shortcut-model inputs (see t2i/shortcut.py): the step size d
    (0 = plain flow velocity; steps are powers of two down to 2**-step_levels, and the finest one is
    coded like d=0) and the intrinsic guidance scale w in [0, guidance_max]. Each gets its own MLP whose
    output is added to the time embedding; the last layer is zero-initialised, so a checkpoint without
    these inputs loads unchanged and behaves exactly as before at d=0, w=0 (warm start)."""

    def __init__(self, in_ch=3, ch=96, mults=(1, 2, 3, 4), num_res=2, attn_levels=(2, 3), text_dim=256,
                 dropout=0.0, head_dim=64, step_cond=False, guidance_cond=False, step_levels=7, guidance_max=3.5):
        super().__init__()
        emb_dim = ch * 4
        self.ch = ch
        self.time_mlp = nn.Sequential(nn.Linear(ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.text_pool = nn.Linear(text_dim, emb_dim)
        self.step_levels, self.guidance_max = int(step_levels), float(guidance_max)
        cond_mlp = lambda: nn.Sequential(nn.Linear(ch, emb_dim), nn.SiLU(), _zero(nn.Linear(emb_dim, emb_dim)))  # noqa: E731
        self.d_mlp = cond_mlp() if step_cond else None
        self.w_mlp = cond_mlp() if guidance_cond else None
        self.inp = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.down, chans, c = nn.ModuleList(), [ch], ch
        for lvl, m in enumerate(mults):
            for _ in range(num_res):
                blk = nn.ModuleList([ResBlock(c, ch * m, emb_dim, dropout)])
                c = ch * m
                if lvl in attn_levels:
                    blk.append(AttnBlock(c, text_dim, head_dim))
                self.down.append(blk)
                chans.append(c)
            if lvl != len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                chans.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, emb_dim, dropout), AttnBlock(c, text_dim, head_dim),
                                  ResBlock(c, c, emb_dim, dropout)])
        self.up = nn.ModuleList()
        for lvl, m in reversed(list(enumerate(mults))):
            for i in range(num_res + 1):
                blk = nn.ModuleList([ResBlock(c + chans.pop(), ch * m, emb_dim, dropout)])
                c = ch * m
                if lvl in attn_levels:
                    blk.append(AttnBlock(c, text_dim, head_dim))
                if lvl != 0 and i == num_res:
                    blk.append(nn.Upsample(scale_factor=2, mode="nearest"))
                    blk.append(nn.Conv2d(c, c, 3, padding=1))
                self.up.append(blk)
        self.out = nn.Sequential(_gn(c), nn.SiLU(), _zero(nn.Conv2d(c, in_ch, 3, padding=1)))

    def _run(self, blk, h, emb, text, mask):
        for layer in blk:
            if isinstance(layer, ResBlock):
                h = layer(h, emb)
            elif isinstance(layer, AttnBlock):
                h = layer(h, text, mask)
            else:
                h = layer(h)
        return h

    def step_code(self, d):
        """Step size -> [0, 1]: log2(1/d) / step_levels, so d=1 -> 0 and d <= 2**-step_levels (incl. d=0) -> 1."""
        k = self.step_levels
        lev = torch.where(d > 0, -torch.log2(d.clamp_min(2.0 ** -k)), torch.full_like(d, float(k)))
        return lev.clamp(0, k) / k

    def forward(self, x, t, text, text_mask, pooled, d=None, w=None):
        emb = self.time_mlp(timestep_embedding(t, self.ch)) + self.text_pool(pooled)
        if self.d_mlp is not None:
            emb = emb + self.d_mlp(timestep_embedding(self.step_code(_per_sample(d, x.shape[0], x.device)), self.ch))
        if self.w_mlp is not None:
            w = _per_sample(w, x.shape[0], x.device) / self.guidance_max
            emb = emb + self.w_mlp(timestep_embedding(w, self.ch))
        h = self.inp(x)
        skips = [h]
        for blk in self.down:
            h = self._run(blk, h, emb, text, text_mask)
            skips.append(h)
        for layer in self.mid:
            h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h, text, text_mask)
        for blk in self.up:
            h = torch.cat([h, skips.pop()], dim=1)
            h = self._run(blk, h, emb, text, text_mask)
        return self.out(h)


class TextToImage(nn.Module):
    def __init__(self, vocab_size, text_cfg, unet_cfg):
        super().__init__()
        self.text = TextEncoder(vocab_size, **text_cfg)
        self.unet = UNet(text_dim=text_cfg["dim"], **unet_cfg)

    def encode_text(self, ids, mask):
        return self.text(ids, mask)

    def forward(self, x, t, ids=None, mask=None, text=None, d=None, w=None):
        """Predict velocity (shortcut models: average velocity over step d at guidance w).
        Pass ids/mask, or a precomputed text=(tokens, pooled, mask)."""
        if text is None:
            tokens, pooled = self.text(ids, mask)
        else:
            tokens, pooled, mask = text
        return self.unet(x, t, tokens, mask, pooled, d=d, w=w)


def param_breakdown(model):
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    return {"text_encoder": count(model.text), "unet": count(model.unet), "total": count(model)}


def build_model(cfg, vocab_size):
    return TextToImage(vocab_size, dict(cfg["text"]), dict(cfg["unet"]))
