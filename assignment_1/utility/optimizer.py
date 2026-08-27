from cuda_ops.matmul import xp_of


def _iter_params(module):
    for name, value in vars(module).items():
        if name.startswith("_"):
            continue
        if not hasattr(value, "shape"):
            continue
        grad = getattr(module, f"d{name}", None)
        if grad is not None:
            yield name, value, f"d{name}", grad


def _iter_all_params(module):
    for name, value in vars(module).items():
        if name.startswith("_"):
            continue
        if not hasattr(value, "shape"):
            continue
        if not hasattr(module, f"d{name}"):
            continue
        yield name, value


def _walk(obj, seen, result):
    if obj is None or id(obj) in seen:
        return
    seen.add(id(obj))

    if hasattr(obj, "__dict__") and not hasattr(obj, "shape"):
        result.append(obj)
        for name, value in vars(obj).items():
            if name.startswith("_"):
                continue
            if isinstance(value, (list, tuple)):
                for item in value:
                    _walk(item, seen, result)
            else:
                _walk(value, seen, result)


def collect_modules(root):
    seen = set()
    result = []
    _walk(root, seen, result)
    return result


class Adam:
    def __init__(self, modules, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.modules = modules
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = {}
        self.v = {}

    def step(self):
        self.t += 1
        b1, b2 = self.b1, self.b2

        for mod_idx, module in enumerate(self.modules):
            for name, param, _, grad in _iter_params(module):
                xp = xp_of(param)
                key = (mod_idx, name)
                if key not in self.m:
                    self.m[key] = xp.zeros_like(param)
                    self.v[key] = xp.zeros_like(param)

                m = self.m[key]
                v = self.v[key]

                m *= b1
                m += (1.0 - b1) * grad
                v *= b2
                v += (1.0 - b2) * (grad * grad)

                bc1 = 1.0 - b1 ** self.t
                bc2 = 1.0 - b2 ** self.t
                update = self.lr * (m / bc1) / (xp.sqrt(v / bc2) + self.eps)
                setattr(module, name, param - update)

    def zero_grad(self):
        for module in self.modules:
            for _, _, grad_name, _ in _iter_params(module):
                setattr(module, grad_name, None)
