from utility.optimizer import collect_modules, _iter_all_params


def count_parameters(model):
    """Return the number of trainable scalar parameters in a model."""
    total = 0

    for module in collect_modules(model):
        for _, parameter in _iter_all_params(module):
            total += int(parameter.size)

    return total