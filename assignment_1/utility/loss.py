import numpy as np

from cuda_ops.matmul import xp_of


class CrossEntropyLoss:
    def __init__(self):
        self._probs = None
        self._labels = None
        self._batch_size = None

    def forward(self, logits, labels):
        xp = xp_of(logits)
        labels = xp.asarray(labels)

        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp_shifted = xp.exp(shifted)
        sum_exp = exp_shifted.sum(axis=-1, keepdims=True)
        probs = exp_shifted / sum_exp

        B = logits.shape[0]
        log_sum_exp = xp.log(sum_exp[:, 0])
        correct_shifted = shifted[xp.arange(B), labels]
        loss = -(correct_shifted - log_sum_exp).mean()

        self._probs = probs
        self._labels = labels
        self._batch_size = B

        return loss

    def backward(self):
        xp = xp_of(self._probs)
        B = self._batch_size

        d_logits = self._probs.copy()
        d_logits[xp.arange(B), self._labels] -= 1.0
        d_logits /= B

        return d_logits
