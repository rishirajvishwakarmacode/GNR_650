from cuda_ops.matmul import xp_of


def accuracy_count(logits, labels):
    xp = xp_of(logits)
    labels = xp.asarray(labels)
    preds = logits.argmax(axis=-1)
    return int((preds == labels).sum())
