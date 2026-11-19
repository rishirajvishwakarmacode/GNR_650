"""Image-quality metrics (FID, Inception Score, CLIP score) in plain PyTorch.

The environment has no torchvision, scipy, torchmetrics, torch-fidelity or
transformers, and we do not install packages, so the two pretrained networks
are re-implemented here and load their original weight files:

  FIDInception  the pytorch-fid port of the TF Inception-v3 used for FID
                (weights: pt_inception-2015-12-05-6726825d.pth, FID_WEIGHTS_URL).
                Same module names as torchvision's Inception3 with the FID
                block variants, so the state dict loads as is.
  CLIP          openai/clip-vit-large-patch14 in Hugging Face layout, loaded
                from the model.safetensors already in our HF cache (used by the
                curation pipeline) with a small safetensors reader.

Conventions (match the usual tools so numbers mean the usual thing):
  FID   2048-d pool3 features, input bilinearly resized to 299 (pytorch-fid);
        sqrt of the covariance product via symmetric eigendecompositions.
  IS    softmax of the 1008-way fc logits without the bias, 10 splits
        (torch-fidelity's "logits_unbiased").
  CLIP  100 * max(cos(image, text), 0) averaged (torchmetrics CLIPScore),
        image resized (bicubic) + centre-cropped to 224, text truncated to 77 tokens.

These networks are only used to evaluate, never in the submitted model.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FID_WEIGHTS_NAME = "pt_inception-2015-12-05-6726825d.pth"
FID_WEIGHTS_URL = f"https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/{FID_WEIGHTS_NAME}"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def to_float01(images, device):
    """uint8 images (B, H, W, 3) as numpy / list of arrays / tensor -> float (B, 3, H, W) in [0, 1]."""
    if isinstance(images, (list, tuple)):
        images = np.stack(images)
    if isinstance(images, np.ndarray):
        images = torch.from_numpy(np.ascontiguousarray(images))
    x = images.to(device)
    if x.dim() == 3:
        x = x[None]
    return x.permute(0, 3, 1, 2).float().div_(255.0)


# ---------------------------------------------------------------- FID / IS math
def gaussian_stats(feats):
    """(N, D) features -> (mean (D,), covariance (D, D)) in float64, unbiased like np.cov."""
    f = torch.as_tensor(feats).to(torch.float64)
    mu = f.mean(0)
    c = f - mu
    return mu, c.T @ c / max(f.shape[0] - 1, 1)


def frechet_distance(mu1, sigma1, mu2, sigma2):
    """|mu1 - mu2|^2 + tr(S1 + S2 - 2 (S1 S2)^1/2).

    tr((S1 S2)^1/2) = tr((A S2 A)^1/2) with A = S1^1/2, and A S2 A is symmetric
    PSD, so both roots come from eigh. That is exact and stable without scipy."""
    mu1, mu2 = (torch.as_tensor(m).to(torch.float64) for m in (mu1, mu2))
    s1, s2 = (torch.as_tensor(s).to(torch.float64) for s in (sigma1, sigma2))
    w, v = torch.linalg.eigh(s1)
    a = (v * w.clamp(min=0).sqrt()) @ v.T
    m = a @ s2 @ a
    tr_covmean = torch.linalg.eigvalsh((m + m.T) / 2).clamp(min=0).sqrt().sum()
    return float(((mu1 - mu2) ** 2).sum() + torch.trace(s1) + torch.trace(s2) - 2 * tr_covmean)


def inception_score(logits, splits=10):
    """exp(E_x KL(p(y|x) || p(y))) per split -> (mean, std over splits)."""
    logp = torch.log_softmax(torch.as_tensor(logits).to(torch.float64), dim=1)
    scores = []
    for part in logp.tensor_split(min(splits, logp.shape[0])):
        p = part.exp()
        log_py = torch.log(p.mean(0, keepdim=True))
        scores.append(torch.exp((p * (part - log_py)).sum(1).mean()).item())
    return float(np.mean(scores)), float(np.std(scores))


# ---------------------------------------------------------------- Inception (pytorch-fid)
class BasicConv2d(nn.Module):
    def __init__(self, cin, cout, **kw):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, bias=False, **kw)
        self.bn = nn.BatchNorm2d(cout, eps=0.001)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


def _avg_pool(x):  # the FID blocks exclude padding from the average (TF behaviour)
    return F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)


class InceptionA(nn.Module):
    def __init__(self, cin, pool_features):
        super().__init__()
        self.branch1x1 = BasicConv2d(cin, 64, kernel_size=1)
        self.branch5x5_1 = BasicConv2d(cin, 48, kernel_size=1)
        self.branch5x5_2 = BasicConv2d(48, 64, kernel_size=5, padding=2)
        self.branch3x3dbl_1 = BasicConv2d(cin, 64, kernel_size=1)
        self.branch3x3dbl_2 = BasicConv2d(64, 96, kernel_size=3, padding=1)
        self.branch3x3dbl_3 = BasicConv2d(96, 96, kernel_size=3, padding=1)
        self.branch_pool = BasicConv2d(cin, pool_features, kernel_size=1)

    def forward(self, x):
        return torch.cat([self.branch1x1(x), self.branch5x5_2(self.branch5x5_1(x)),
                          self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x))),
                          self.branch_pool(_avg_pool(x))], 1)


class InceptionB(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.branch3x3 = BasicConv2d(cin, 384, kernel_size=3, stride=2)
        self.branch3x3dbl_1 = BasicConv2d(cin, 64, kernel_size=1)
        self.branch3x3dbl_2 = BasicConv2d(64, 96, kernel_size=3, padding=1)
        self.branch3x3dbl_3 = BasicConv2d(96, 96, kernel_size=3, stride=2)

    def forward(self, x):
        return torch.cat([self.branch3x3(x), self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x))),
                          F.max_pool2d(x, 3, stride=2)], 1)


class InceptionC(nn.Module):
    def __init__(self, cin, c7):
        super().__init__()
        self.branch1x1 = BasicConv2d(cin, 192, kernel_size=1)
        self.branch7x7_1 = BasicConv2d(cin, c7, kernel_size=1)
        self.branch7x7_2 = BasicConv2d(c7, c7, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7_3 = BasicConv2d(c7, 192, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_1 = BasicConv2d(cin, c7, kernel_size=1)
        self.branch7x7dbl_2 = BasicConv2d(c7, c7, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_3 = BasicConv2d(c7, c7, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7dbl_4 = BasicConv2d(c7, c7, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_5 = BasicConv2d(c7, 192, kernel_size=(1, 7), padding=(0, 3))
        self.branch_pool = BasicConv2d(cin, 192, kernel_size=1)

    def forward(self, x):
        b7 = self.branch7x7_3(self.branch7x7_2(self.branch7x7_1(x)))
        d = self.branch7x7dbl_1(x)
        for m in (self.branch7x7dbl_2, self.branch7x7dbl_3, self.branch7x7dbl_4, self.branch7x7dbl_5):
            d = m(d)
        return torch.cat([self.branch1x1(x), b7, d, self.branch_pool(_avg_pool(x))], 1)


class InceptionD(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.branch3x3_1 = BasicConv2d(cin, 192, kernel_size=1)
        self.branch3x3_2 = BasicConv2d(192, 320, kernel_size=3, stride=2)
        self.branch7x7x3_1 = BasicConv2d(cin, 192, kernel_size=1)
        self.branch7x7x3_2 = BasicConv2d(192, 192, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7x3_3 = BasicConv2d(192, 192, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7x3_4 = BasicConv2d(192, 192, kernel_size=3, stride=2)

    def forward(self, x):
        b7 = self.branch7x7x3_4(self.branch7x7x3_3(self.branch7x7x3_2(self.branch7x7x3_1(x))))
        return torch.cat([self.branch3x3_2(self.branch3x3_1(x)), b7, F.max_pool2d(x, 3, stride=2)], 1)


class InceptionE(nn.Module):
    """pool="avg": FIDInceptionE_1 (Mixed_7b); pool="max": FIDInceptionE_2 (Mixed_7c)."""

    def __init__(self, cin, pool):
        super().__init__()
        self.pool = pool
        self.branch1x1 = BasicConv2d(cin, 320, kernel_size=1)
        self.branch3x3_1 = BasicConv2d(cin, 384, kernel_size=1)
        self.branch3x3_2a = BasicConv2d(384, 384, kernel_size=(1, 3), padding=(0, 1))
        self.branch3x3_2b = BasicConv2d(384, 384, kernel_size=(3, 1), padding=(1, 0))
        self.branch3x3dbl_1 = BasicConv2d(cin, 448, kernel_size=1)
        self.branch3x3dbl_2 = BasicConv2d(448, 384, kernel_size=3, padding=1)
        self.branch3x3dbl_3a = BasicConv2d(384, 384, kernel_size=(1, 3), padding=(0, 1))
        self.branch3x3dbl_3b = BasicConv2d(384, 384, kernel_size=(3, 1), padding=(1, 0))
        self.branch_pool = BasicConv2d(cin, 192, kernel_size=1)

    def forward(self, x):
        b3 = self.branch3x3_1(x)
        b3 = torch.cat([self.branch3x3_2a(b3), self.branch3x3_2b(b3)], 1)
        d = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
        d = torch.cat([self.branch3x3dbl_3a(d), self.branch3x3dbl_3b(d)], 1)
        p = _avg_pool(x) if self.pool == "avg" else F.max_pool2d(x, 3, stride=1, padding=1)
        return torch.cat([self.branch1x1(x), b3, d, self.branch_pool(p)], 1)


class FIDInception(nn.Module):
    """Inception-v3 as used for FID. forward(x in [0, 1], any size) -> (pool3 (B, 2048), logits (B, 1008))."""

    def __init__(self):
        super().__init__()
        self.Conv2d_1a_3x3 = BasicConv2d(3, 32, kernel_size=3, stride=2)
        self.Conv2d_2a_3x3 = BasicConv2d(32, 32, kernel_size=3)
        self.Conv2d_2b_3x3 = BasicConv2d(32, 64, kernel_size=3, padding=1)
        self.Conv2d_3b_1x1 = BasicConv2d(64, 80, kernel_size=1)
        self.Conv2d_4a_3x3 = BasicConv2d(80, 192, kernel_size=3)
        self.Mixed_5b = InceptionA(192, 32)
        self.Mixed_5c = InceptionA(256, 64)
        self.Mixed_5d = InceptionA(288, 64)
        self.Mixed_6a = InceptionB(288)
        self.Mixed_6b = InceptionC(768, 128)
        self.Mixed_6c = InceptionC(768, 160)
        self.Mixed_6d = InceptionC(768, 160)
        self.Mixed_6e = InceptionC(768, 192)
        self.Mixed_7a = InceptionD(768)
        self.Mixed_7b = InceptionE(1280, "avg")
        self.Mixed_7c = InceptionE(2048, "max")
        self.fc = nn.Linear(2048, 1008)

    def forward(self, x):
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = 2 * x - 1
        x = self.Conv2d_2b_3x3(self.Conv2d_2a_3x3(self.Conv2d_1a_3x3(x)))
        x = F.max_pool2d(x, 3, stride=2)
        x = F.max_pool2d(self.Conv2d_4a_3x3(self.Conv2d_3b_1x1(x)), 3, stride=2)
        for name in ("5b", "5c", "5d", "6a", "6b", "6c", "6d", "6e", "7a", "7b", "7c"):
            x = getattr(self, f"Mixed_{name}")(x)
        pool = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return pool, pool @ self.fc.weight.T  # IS uses the logits without the bias


def load_inception(path, device="cpu"):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"FID Inception weights not found at {path}. Download once (login node):\n"
                                f"  mkdir -p {path.parent} && wget -O {path} {FID_WEIGHTS_URL}")
    net = FIDInception()
    state = torch.load(path, map_location="cpu", weights_only=True)
    res = net.load_state_dict(state, strict=False)
    missing = [k for k in res.missing_keys if not k.endswith("num_batches_tracked")]
    unexpected = [k for k in res.unexpected_keys if not k.startswith("AuxLogits.")]
    if missing or unexpected:
        raise ValueError(f"{path}: not the pytorch-fid Inception (missing {missing[:5]}, unexpected {unexpected[:5]})")
    return net.to(device).eval().requires_grad_(False)


class InceptionFeatures:
    """uint8 images (B, H, W, 3) -> (pool3 features (B, 2048), logits (B, 1008)), float32 on the CPU.
    Runs in float32: FID is sensitive to feature precision."""

    def __init__(self, weights_path, device="cpu"):
        self.device = torch.device(device)
        self.net = load_inception(weights_path, self.device)

    @torch.no_grad()
    def __call__(self, images):
        pool, logits = self.net(to_float01(images, self.device))
        return pool.float().cpu(), logits.float().cpu()


# ---------------------------------------------------------------- safetensors (no package)
_ST_DTYPES = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
              "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
              "BOOL": torch.bool}


def load_safetensors(path, skip=None):
    """Read a .safetensors file -> {name: tensor}. The format is an 8-byte little-endian header
    length, a JSON header {name: {dtype, shape, data_offsets}}, then the raw bytes."""
    path = Path(path)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    base, out = 8 + n, {}
    for name, info in header.items():
        if name == "__metadata__" or (skip and skip(name)):
            continue
        s, e = info["data_offsets"]
        buf = torch.from_numpy(np.array(raw[base + s: base + e]))
        out[name] = buf.view(_ST_DTYPES[info["dtype"]]).reshape(info["shape"])
    return out


def save_safetensors(tensors, path):
    """Inverse of load_safetensors (used by the tests to build tiny CLIP checkpoints)."""
    names = {v: k for k, v in _ST_DTYPES.items()}
    header, blobs, off = {}, [], 0
    for name, t in tensors.items():
        t = t.detach().cpu().contiguous()
        b = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": names[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)


# ---------------------------------------------------------------- CLIP (HF layout)
class _Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x, causal):
        b, n, d = x.shape
        q, k, v = (p(x).view(b, n, self.heads, d // self.heads).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.out_proj(o.transpose(1, 2).reshape(b, n, d))


class _MLP(nn.Module):
    def __init__(self, dim, hidden, act):
        super().__init__()
        self.fc1, self.fc2, self.act = nn.Linear(dim, hidden), nn.Linear(hidden, dim), act

    def forward(self, x):
        x = self.fc1(x)
        x = x * torch.sigmoid(1.702 * x) if self.act == "quick_gelu" else F.gelu(x)
        return self.fc2(x)


class _Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, eps = c["hidden_size"], c.get("layer_norm_eps", 1e-5)
        self.self_attn = _Attention(d, c["num_attention_heads"])
        self.layer_norm1 = nn.LayerNorm(d, eps=eps)
        self.mlp = _MLP(d, c["intermediate_size"], c.get("hidden_act", "quick_gelu"))
        self.layer_norm2 = nn.LayerNorm(d, eps=eps)

    def forward(self, x, causal):
        x = x + self.self_attn(self.layer_norm1(x), causal)
        return x + self.mlp(self.layer_norm2(x))


class _Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.ModuleList(_Layer(c) for _ in range(c["num_hidden_layers"]))

    def forward(self, x, causal):
        for layer in self.layers:
            x = layer(x, causal)
        return x


class _TextEmbeddings(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.token_embedding = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.position_embedding = nn.Embedding(c["max_position_embeddings"], c["hidden_size"])


class _VisionEmbeddings(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, p = c["hidden_size"], c["patch_size"]
        self.class_embedding = nn.Parameter(torch.zeros(d))
        self.patch_embedding = nn.Conv2d(3, d, kernel_size=p, stride=p, bias=False)
        self.position_embedding = nn.Embedding((c["image_size"] // p) ** 2 + 1, d)


class _TextModel(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embeddings = _TextEmbeddings(c)
        self.encoder = _Encoder(c)
        self.final_layer_norm = nn.LayerNorm(c["hidden_size"], eps=c.get("layer_norm_eps", 1e-5))

    def forward(self, ids, eos_pos):
        e = self.embeddings
        x = e.token_embedding(ids) + e.position_embedding(torch.arange(ids.shape[1], device=ids.device))
        x = self.final_layer_norm(self.encoder(x, causal=True))
        return x[torch.arange(ids.shape[0], device=ids.device), eos_pos]


class _VisionModel(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embeddings = _VisionEmbeddings(c)
        self.pre_layrnorm = nn.LayerNorm(c["hidden_size"], eps=c.get("layer_norm_eps", 1e-5))  # sic (HF name)
        self.encoder = _Encoder(c)
        self.post_layernorm = nn.LayerNorm(c["hidden_size"], eps=c.get("layer_norm_eps", 1e-5))

    def forward(self, pix):
        e = self.embeddings
        x = e.patch_embedding(pix).flatten(2).transpose(1, 2)
        x = torch.cat([e.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1), x], 1) + e.position_embedding.weight
        x = self.encoder(self.pre_layrnorm(x), causal=False)
        return self.post_layernorm(x[:, 0])


class CLIP(nn.Module):
    """Hugging Face CLIPModel layout (parameter names match model.safetensors)."""

    def __init__(self, cfg):
        super().__init__()
        t, v = cfg["text_config"], cfg["vision_config"]
        proj = cfg.get("projection_dim", t.get("projection_dim", 512))
        self.text_model, self.vision_model = _TextModel(t), _VisionModel(v)
        self.text_projection = nn.Linear(t["hidden_size"], proj, bias=False)
        self.visual_projection = nn.Linear(v["hidden_size"], proj, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))

    def text_embeds(self, ids, eos_pos):
        return self.text_projection(self.text_model(ids, eos_pos))

    def image_embeds(self, pix):
        return self.visual_projection(self.vision_model(pix))


def resolve_hf_snapshot(path):
    """Accept a snapshot dir (has config.json) or an HF cache repo dir (models--org--name)."""
    p = Path(path)
    if (p / "config.json").exists():
        return p
    snaps = sorted((p / "snapshots").glob("*/config.json")) if (p / "snapshots").exists() else []
    if not snaps:
        raise FileNotFoundError(f"no CLIP checkpoint (config.json) under {p}")
    return snaps[-1].parent


class CLIPScorer:
    """score(uint8 images (B, H, W, 3), texts) -> (B,) CLIP scores = 100 * max(cos, 0)."""

    def __init__(self, model_dir, device="cpu"):
        from tokenizers import Tokenizer
        d = resolve_hf_snapshot(model_dir)
        self.dir = d
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.model = CLIP(cfg)
        state = load_safetensors(d / "model.safetensors", skip=lambda k: k.endswith("position_ids"))
        self.model.load_state_dict(state, strict=True)
        self.device = torch.device(device)
        self.model.to(self.device).eval().requires_grad_(False)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.bos, self.eos = self.tok.token_to_id("<|startoftext|>"), self.tok.token_to_id("<|endoftext|>")
        self.ctx = cfg["text_config"]["max_position_embeddings"]
        self.size = cfg["vision_config"]["image_size"]
        self.mean = torch.tensor(CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=self.device).view(1, 3, 1, 1)

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda")

    def tokenize(self, texts):
        """-> ids (B, ctx) padded with EOS, eos_pos (B,): [SOT] tokens[:ctx-2] [EOT]."""
        ids = torch.full((len(texts), self.ctx), self.eos, dtype=torch.long)
        eos_pos = torch.zeros(len(texts), dtype=torch.long)
        for i, t in enumerate(texts):
            seq = [self.bos] + self.tok.encode(t or "", add_special_tokens=False).ids[: self.ctx - 2] + [self.eos]
            ids[i, :len(seq)] = torch.tensor(seq)
            eos_pos[i] = len(seq) - 1
        return ids, eos_pos

    def preprocess(self, images):
        x = to_float01(images, self.device)
        h, w = x.shape[-2:]
        s = self.size / min(h, w)
        nh, nw = max(self.size, round(h * s)), max(self.size, round(w * s))
        x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=nh < h).clamp_(0, 1)
        top, left = (nh - self.size) // 2, (nw - self.size) // 2
        x = x[..., top:top + self.size, left:left + self.size]
        return (x - self.mean) / self.std

    @torch.no_grad()
    def embed_images(self, images):
        with self._autocast():
            e = self.model.image_embeds(self.preprocess(images))
        return F.normalize(e.float(), dim=-1)

    @torch.no_grad()
    def embed_texts(self, texts):
        ids, eos_pos = self.tokenize(texts)
        with self._autocast():
            e = self.model.text_embeds(ids.to(self.device), eos_pos.to(self.device))
        return F.normalize(e.float(), dim=-1)

    def score(self, images, texts):
        cos = (self.embed_images(images) * self.embed_texts(texts)).sum(-1)
        return (100.0 * cos.clamp(min=0)).cpu()
