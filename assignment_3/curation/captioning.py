"""VLM captioning: prompt, robust JSON parsing, caption normalisation, backends.

Captions are written for a SMALL text encoder trained from scratch and for
short test prompts like "a dog sitting on a bench", so the prompt asks for
several short COCO-style captions plus one medium and one long caption.
"""

from __future__ import annotations

import json
import re

PROMPT = """You are labelling photos for a text-to-image dataset about dogs.
Describe only what is clearly visible. Reply with ONE JSON object and nothing else, with these keys:
"num_dogs": integer number of dogs visible,
"dog_description": the dog(s) appearance in a short phrase, e.g. "a small brown and white dog",
"action": what the dog is doing in a few words, e.g. "sitting", "running", "catching a ball",
"setting": where it is in a few words, e.g. "on a wooden bench", "on a city street", "in tall grass",
"objects": list of up to 5 other notable objects,
"short_captions": list of 3 different captions, each 5 to 12 words,
"medium_caption": one sentence of 12 to 25 words,
"long_caption": two or three sentences, at most 60 words.
Caption style: plain and literal like "a dog sitting on a bench" or "a black dog running down a street".
Do not mention the image, photo, picture, camera or watermark. Do not use "appears" or "seems". Do not invent names.
{breed_hint}Example reply:
{{"num_dogs": 1, "dog_description": "a brown dog", "action": "lying", "setting": "on a sofa", "objects": ["cushion"], "short_captions": ["a brown dog lying on a sofa", "a dog resting on a couch", "a brown dog relaxing on a sofa at home"], "medium_caption": "a brown short-haired dog lying on a grey sofa with a cushion behind its head", "long_caption": "a brown short-haired dog lies on a grey sofa. a striped cushion is behind its head and the room is softly lit."}}"""

BREED_HINT = ('The dataset label says the breed is "{breed}". Mention the breed only in the medium '
              'and long captions, and only if it matches what you see.\n')


def build_prompt(breed=None, use_breed_hint=True):
    hint = BREED_HINT.format(breed=breed) if (breed and use_breed_hint) else ""
    return PROMPT.format(breed_hint=hint)


# --------------------------------------------------
# Parsing
# --------------------------------------------------
_FENCE = re.compile(r"```(?:json)?", re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def _extract_json_object(text):
    text = _FENCE.sub("", text)
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_caption_json(text):
    """VLM output -> cleaned dict, or None if no usable short caption.

    Tolerates code fences, chatter around the JSON, trailing commas, a string
    where a list was expected, and missing optional keys."""
    blob = _extract_json_object(text or "")
    if blob is None:
        return None
    try:
        d = json.loads(blob)
    except json.JSONDecodeError:
        try:
            d = json.loads(_TRAILING_COMMA.sub(r"\1", blob))
        except json.JSONDecodeError:
            return None
    if not isinstance(d, dict):
        return None
    shorts = d.get("short_captions", [])
    if isinstance(shorts, str):
        shorts = [shorts]
    shorts = [normalize_caption(s, max_words=16) for s in shorts if isinstance(s, str)]
    shorts = list(dict.fromkeys(s for s in shorts if s))
    if not shorts:
        return None
    objects = d.get("objects", [])
    if isinstance(objects, str):
        objects = [objects]
    num = d.get("num_dogs")
    try:
        num = int(num)
    except (TypeError, ValueError):
        num = None
    return {
        "num_dogs": num,
        "dog_description": _clean_phrase(d.get("dog_description")),
        "action": _clean_phrase(d.get("action")),
        "setting": _clean_phrase(d.get("setting")),
        "objects": [_clean_phrase(o) for o in objects if isinstance(o, str) and o.strip()][:5],
        "short": shorts,
        "medium": normalize_caption(d.get("medium_caption"), max_words=30),
        "long": normalize_caption(d.get("long_caption"), max_words=60),
    }


def _clean_phrase(s):
    if not isinstance(s, str):
        return ""
    return re.sub(r"\s+", " ", s).strip().strip(".").lower()


# --------------------------------------------------
# Normalisation
# --------------------------------------------------
_PREFIXES = [
    r"the image shows ", r"this image shows ", r"the photo shows ", r"this photo shows ",
    r"the picture shows ", r"in this image,? ", r"in this photo,? ", r"in the image,? ",
    r"this is an? (photo|image|picture) of ", r"an? (photo|image|picture) of ",
    r"a close-up (photo|image|picture) of ", r"close-up of ",
]
_PREFIX_RE = re.compile(r"^(" + "|".join(_PREFIXES) + r")", re.IGNORECASE)
_HEDGES = [(re.compile(r"\b(appears|seems) to be\b"), "is"),
           (re.compile(r"\b(appear|seem) to be\b"), "are"),
           (re.compile(r"\b(appears|seems) to\b"), ""),
           (re.compile(r"\bwhat (looks|appears) like\b"), "")]
_NUMBERS = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
            "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten"}


def normalize_caption(s, max_words=60):
    """Lowercase, strip framing/hedges, numbers -> words, cap length.
    Returns '' for anything under 3 words."""
    if not isinstance(s, str):
        return ""
    s = s.strip().strip('"').strip("'").strip()
    s = re.sub(r"\s+", " ", s).lower()
    for _ in range(2):  # "a photo of the image shows" style stacking
        s = _PREFIX_RE.sub("", s).strip()
    for pat, rep in _HEDGES:
        s = pat.sub(rep, s)
    s = re.sub(r"\b(10|[1-9])\b", lambda m: _NUMBERS[m.group(1)], s)
    s = re.sub(r"\s+", " ", s).strip()
    words = s.split(" ")
    if len(words) > max_words:
        s = " ".join(words[:max_words])
    s = s.rstrip(" .,;:")
    return s if len(s.split()) >= 3 else ""


def template_caption(fields):
    """Caption assembled from the structured fields: '<description> <action> <setting>'."""
    desc = fields.get("dog_description") or "a dog"
    if not re.match(r"^(a|an|the|one|two|three|four|five|some|several)\b", desc):
        desc = "a " + desc
    return normalize_caption(" ".join(p for p in (desc, fields.get("action"), fields.get("setting")) if p),
                             max_words=20)


# --------------------------------------------------
# Backends: generate(list of (PIL image, prompt)) -> list of str
# --------------------------------------------------
QWEN_CHAT = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
             "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{prompt}<|im_end|>\n"
             "<|im_start|>assistant\n")


class VLLMBackend:
    def __init__(self, model_id, image_size=448, max_new_tokens=400,
                 gpu_memory_utilization=0.85, max_model_len=4096):
        from vllm import LLM, SamplingParams
        px = image_size * image_size
        self.llm = LLM(model=model_id, max_model_len=max_model_len, dtype="bfloat16",
                       gpu_memory_utilization=gpu_memory_utilization,
                       limit_mm_per_prompt={"image": 1},
                       mm_processor_kwargs={"min_pixels": 64 * 28 * 28, "max_pixels": px})
        self._sp = SamplingParams
        self.max_new_tokens = max_new_tokens

    def generate(self, items, temperature=0.0):
        sp = self._sp(temperature=temperature, top_p=0.9 if temperature else 1.0,
                      max_tokens=self.max_new_tokens)
        reqs = [{"prompt": QWEN_CHAT.format(prompt=p), "multi_modal_data": {"image": img}}
                for img, p in items]
        outs = self.llm.generate(reqs, sp, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


class HFBackend:
    """transformers fallback (slower) for when vLLM cannot be installed."""

    def __init__(self, model_id, image_size=448, max_new_tokens=400, batch_size=16):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        px = image_size * image_size
        self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=64 * 28 * 28, max_pixels=px)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16).to("cuda").eval()
        self.max_new_tokens, self.batch_size, self.torch = max_new_tokens, batch_size, torch

    def generate(self, items, temperature=0.0):
        outs = []
        for s in range(0, len(items), self.batch_size):
            chunk = items[s:s + self.batch_size]
            texts = [self.processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}],
                add_generation_prompt=True, tokenize=False) for _, p in chunk]
            inputs = self.processor(text=texts, images=[img for img, _ in chunk],
                                    padding=True, return_tensors="pt").to("cuda")
            with self.torch.no_grad():
                gen = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                          do_sample=temperature > 0,
                                          temperature=temperature if temperature > 0 else None)
            new = gen[:, inputs["input_ids"].shape[1]:]
            outs.extend(self.processor.batch_decode(new, skip_special_tokens=True))
        return outs
