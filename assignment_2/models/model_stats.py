"""
Small PyTorch model-introspection utilities.

Parameter counts are always computed from the instantiated model so numbers
reported in the write-up are never hard-coded.
"""


def count_parameters(model):
    """
    Count scalar parameters in a model.

    Returns
    -------
    (total, trainable) : tuple[int, int]
        ``total`` counts every parameter tensor; ``trainable`` counts only those
        with ``requires_grad=True`` (so a frozen encoder reports 0 trainable).
    """
    total = 0
    trainable = 0
    for parameter in model.parameters():
        n = parameter.numel()
        total += n
        if parameter.requires_grad:
            trainable += n
    return total, trainable


def format_count(n):
    """Human-readable parameter count, e.g. 11,172,032 -> '11.17M'."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.2f}K"
    return str(n)
