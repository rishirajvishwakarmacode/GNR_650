"""GPU model wrappers for curation: OWLv2 detector, CLIP-L (style zero-shot,
aesthetic head, caption alignment) and SSCD copy-detection embeddings.

Preprocessing and output decoding are plain functions so they are unit-tested
without downloading any model. All models are pretrained and are used ONLY for
data curation, which the assignment allows; none of them ships with the
generator.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# Weight formats the `models` stage never downloads (we only load PyTorch weights).
SKIP_WEIGHT_FORMATS = ["*.msgpack", "*.h5", "*.onnx", "*.ot", "tf_model*", "flax_model*", "*.mlpackage/*"]


def download_ignore_patterns(repo_files):
    """Patterns for the `models` stage: skip other frameworks' weights, and the
    .bin copy when the repo also has .safetensors (same weights twice)."""
    ignore = list(SKIP_WEIGHT_FORMATS)
    if any(f.endswith(".safetensors") for f in repo_files):
        ignore.append("*.bin")
    return ignore


def resolve_model(repo_id):
    """Local snapshot folder of a cached HF repo. GPU jobs run on offline SLURM
    nodes, so models are loaded from this path and the Hub is never contacted;
    a missing model fails here with a clear message instead of a network timeout.

    huggingface_hub >= 2.x checks an offline snapshot for completeness against
    the repo's file list, filtered by the patterns passed here. They must match
    what the `models` stage skipped, or the skipped formats count as "missing".
    That stage skipped *.bin only for repos that have .safetensors, so the
    stricter list is tried first, and a folder is only accepted if it actually
    contains weights."""
    import os
    from pathlib import Path
    from huggingface_hub import snapshot_download
    last = None
    for ignore in (SKIP_WEIGHT_FORMATS + ["*.bin"], SKIP_WEIGHT_FORMATS):
        try:
            path = snapshot_download(repo_id, local_files_only=True, ignore_patterns=ignore)
        except Exception as e:  # noqa: BLE001
            last = e
            continue
        if any(Path(path).glob("*.safetensors")) or any(Path(path).glob("*.bin")):
            return path
        last = RuntimeError(f"snapshot {path} has no .safetensors/.bin weights")
    raise RuntimeError(f"model '{repo_id}' is not (completely) cached under HF_HOME={os.environ.get('HF_HOME')}: "
                       f"{type(last).__name__}: {last}; run `python -m curation.run --stages models` "
                       f"on the login node") from last


def to_tensor(img, size, mean, std, resample=Image.BICUBIC):
    """PIL -> normalised (3, size, size) float tensor (img is resized as-is)."""
    arr = np.asarray(img.resize((size, size), resample), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (t - m) / s


def owl_preprocess(img, size=960):
    """Match Owlv2ImageProcessor: pad bottom/right to a square with grey 0.5,
    resize to size x size, normalise with CLIP stats. Boxes predicted on this
    square map back to pixels by multiplying with max(w, h)."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (128, 128, 128))
    canvas.paste(img, (0, 0))
    return to_tensor(canvas, size, CLIP_MEAN, CLIP_STD, resample=Image.BILINEAR)


def nms(boxes, scores, iou_thr):
    """Greedy NMS. boxes (N, 4) xyxy, scores (N,). Returns kept indices."""
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx0 = torch.maximum(boxes[i, 0], boxes[rest, 0])
        yy0 = torch.maximum(boxes[i, 1], boxes[rest, 1])
        xx1 = torch.minimum(boxes[i, 2], boxes[rest, 2])
        yy1 = torch.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (xx1 - xx0).clamp(min=0) * (yy1 - yy0).clamp(min=0)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def decode_owl(logits, pred_boxes, sizes, labels, score_thr, iou_thr, max_per_label=10):
    """OWLv2 raw outputs -> per-image list of {label, score, box[xyxy px]}.

    logits (B, P, Q), pred_boxes (B, P, 4) cxcywh in [0, 1] of the padded square,
    sizes [(w, h)], labels: Q names in query order."""
    out = []
    scores_all = logits.float().sigmoid()
    for b, (w, h) in enumerate(sizes):
        side = float(max(w, h))
        cx, cy, bw, bh = pred_boxes[b].float().unbind(-1)
        xyxy = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1) * side
        xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, w)
        xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, h)
        dets = []
        for q, name in enumerate(labels):
            s = scores_all[b, :, q]
            idx = torch.nonzero(s >= score_thr).flatten()
            if idx.numel() == 0:
                continue
            keep = nms(xyxy[idx], s[idx], iou_thr)[:max_per_label]
            for k in keep:
                i = idx[k]
                dets.append({"label": name, "score": round(s[i].item(), 4),
                             "box": [round(v, 1) for v in xyxy[i].tolist()]})
        out.append(dets)
    return out


def oom_safe(fn, n, log=print):
    """Run fn(start, end) -> list over [0, n); on CUDA OOM split the range in half
    and retry, down to single items."""
    def run(s, e):
        try:
            return fn(s, e)
        except torch.cuda.OutOfMemoryError:
            if e - s <= 1:
                raise
            torch.cuda.empty_cache()
            m = (s + e) // 2
            log(f"[oom] batch of {e - s} too large, splitting")
            return run(s, m) + run(m, e)
    return run(0, n)


# --------------------------------------------------
# Real models (loaded only on the GPU node)
# --------------------------------------------------
class OwlDetector:
    def __init__(self, model_id, queries, device="cuda", dtype=torch.bfloat16):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.labels = list(queries.keys())
        processor = Owlv2Processor.from_pretrained(model_id)
        text = processor(text=[list(queries.values())], return_tensors="pt")
        self.input_ids = text["input_ids"].to(device)
        self.attention_mask = text["attention_mask"].to(device)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def __call__(self, pixel_values, sizes, score_thr, iou_thr):
        b = pixel_values.shape[0]
        out = self.model(input_ids=self.input_ids.repeat(b, 1),
                         attention_mask=self.attention_mask.repeat(b, 1),
                         pixel_values=pixel_values.to(self.device, self.dtype))
        return decode_owl(out.logits, out.pred_boxes, sizes, self.labels, score_thr, iou_thr)


class AestheticHead(torch.nn.Module):
    """LAION improved-aesthetic-predictor MLP on L2-normalised CLIP ViT-L/14 embeddings."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(768, 1024), torch.nn.Dropout(0.2),
            torch.nn.Linear(1024, 128), torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 64), torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 16), torch.nn.Linear(16, 1))

    def forward(self, x):
        return self.layers(x)


# Zero-shot style labels: (name, is_photo, prompt). Several photo prompts, so a
# real photo is not out-voted when probability spreads over many labels.
# No "toy dog" label: "toy" is a breed group, and that label rejected 8.9k real
# photos of toy poodles, bichons, pomeranians in the first full run.
STYLE_PROMPTS = [
    ("photo", True, "a photo of a dog"),
    ("photo_small", True, "a photo of a small fluffy dog"),
    ("photo_scene", True, "a photo of a dog in a room or outdoors"),
    ("drawing", False, "a pencil drawing of a dog"),
    ("cartoon", False, "a cartoon illustration of a dog"),
    ("painting", False, "an oil painting of a dog"),
    ("render", False, "a 3D computer render of a dog"),
    ("statue", False, "a stone or metal statue of a dog"),
    ("text", False, "an image with large text or a watermark"),
    ("collage", False, "a collage of several photos"),
]


def pooled_features(out):
    """CLIP get_*_features returns a tensor in transformers 4.x and a
    BaseModelOutputWithPooling (projected features in pooler_output) in 5.x."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class ClipScorer:
    def __init__(self, model_id, aesthetic_path, device="cuda"):
        from transformers import AutoTokenizer, CLIPModel
        self.model = CLIPModel.from_pretrained(model_id, dtype=torch.float16).to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.device = device
        self.aesthetic = None
        if aesthetic_path:
            head = AestheticHead()
            head.load_state_dict(torch.load(aesthetic_path, map_location="cpu"), strict=True)
            self.aesthetic = head.to(device).eval()
        self.style_names = [n for n, _, _ in STYLE_PROMPTS]
        self.style_is_photo = torch.tensor([p for _, p, _ in STYLE_PROMPTS], device=device)
        self.style_emb = self.embed_text([t for _, _, t in STYLE_PROMPTS])

    @torch.no_grad()
    def embed_text(self, texts):
        tok = self.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        e = pooled_features(self.model.get_text_features(**tok)).float()
        return torch.nn.functional.normalize(e, dim=-1)

    @torch.no_grad()
    def embed_images(self, pixel_values):
        out = self.model.get_image_features(pixel_values=pixel_values.to(self.device, torch.float16))
        return torch.nn.functional.normalize(pooled_features(out).float(), dim=-1)

    @torch.no_grad()
    def score_images(self, pixel_values):
        """-> (image embeddings (B, 768), p_photo (B,) summed over photo labels,
        winning label names, nonphoto_prob (B,) = winning prob if a non-photo
        label wins else 0, aesthetic (B,) or None)"""
        emb = self.embed_images(pixel_values)
        probs = (100.0 * emb @ self.style_emb.T).softmax(-1)
        p_photo = (probs * self.style_is_photo).sum(-1)
        top_p, top_i = probs.max(-1)
        style = [self.style_names[i] for i in top_i.tolist()]
        nonphoto_prob = torch.where(self.style_is_photo[top_i], torch.zeros_like(top_p), top_p)
        aes = self.aesthetic(emb).squeeze(-1) if self.aesthetic is not None else None
        return emb, p_photo, style, nonphoto_prob, aes


def load_sscd(torchscript_path, device):
    """SSCD is only distributed as TorchScript. torch.jit.load still works in
    torch 2.14 but warns that TorchScript is deprecated; preflight --gpu loads
    the model once so a torch that removed it fails there, not mid-run."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=DeprecationWarning)
        warnings.simplefilter("ignore", category=FutureWarning)
        return torch.jit.load(str(torchscript_path), map_location=device).eval()


class SscdEmbedder:
    def __init__(self, torchscript_path, device="cuda"):
        self.model = load_sscd(torchscript_path, device)
        self.device = device

    @torch.no_grad()
    def __call__(self, pixel_values):
        e = self.model(pixel_values.to(self.device)).float()
        return torch.nn.functional.normalize(e, dim=-1)
