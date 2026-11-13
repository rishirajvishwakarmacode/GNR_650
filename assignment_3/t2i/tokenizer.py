"""BPE tokenizer trained from scratch on our own captions (HF `tokenizers`
library used as an algorithm implementation only; no pretrained vocabulary).

Subword units keep unseen test-prompt words representable (e.g. "skateboarding"
-> "skate" "board" "ing") instead of collapsing them to [UNK].
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

PAD, BOS, EOS, UNK = "[PAD]", "[BOS]", "[EOS]", "[UNK]"
SPECIALS = [PAD, BOS, EOS, UNK]  # PAD must be id 0


def train_tokenizer(texts, vocab_size, out_path, min_frequency=2):
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE(unk_token=UNK, end_of_word_suffix="</w>"))
    tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase(), normalizers.StripAccents()])
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=True)])
    tok.decoder = decoders.BPEDecoder(suffix="</w>")
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=SPECIALS,
                                  end_of_word_suffix="</w>", show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    assert tok.token_to_id(PAD) == 0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return tok


class TextTokenizer:
    """Encodes prompts to fixed-length id tensors: [BOS] tokens [EOS] [PAD]..."""

    def __init__(self, path, max_len):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(path))
        self.max_len = max_len
        self.bos, self.eos = self.tok.token_to_id(BOS), self.tok.token_to_id(EOS)
        self.unk = self.tok.token_to_id(UNK)
        self.vocab_size = self.tok.get_vocab_size()

    def ids(self, text):
        body = self.tok.encode(text or "").ids[: self.max_len - 2]
        return [self.bos] + body + [self.eos]

    def __call__(self, texts):
        """-> (ids LongTensor (B, max_len), mask BoolTensor (B, max_len), True = real token)"""
        ids = torch.zeros(len(texts), self.max_len, dtype=torch.long)
        for i, t in enumerate(texts):
            seq = self.ids(t)
            ids[i, :len(seq)] = torch.tensor(seq)
        return ids, ids != 0

    def unk_rate(self, texts):
        n = unk = 0
        for t in texts:
            body = self.tok.encode(t).ids
            n += len(body)
            unk += sum(i == self.unk for i in body)
        return unk / max(n, 1)


def tokenizer_info(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["model"]["type"]
