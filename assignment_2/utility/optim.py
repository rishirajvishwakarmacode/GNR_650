import torch
from torch.optim import Optimizer


class LARS(Optimizer):
    def __init__(self, params, lr, momentum=0.9, weight_decay=0.0,
                 eta=0.001, eps=1e-8):
        if lr < 0.0:
            raise ValueError(f"invalid lr: {lr}")
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                        eta=eta, eps=eps, lars_adapt=True)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            eta = group["eta"]
            eps = group["eps"]
            adapt = group["lars_adapt"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad

                if adapt:
                    if weight_decay != 0:
                        g = g.add(p, alpha=weight_decay)
                    param_norm = torch.norm(p)
                    grad_norm = torch.norm(g)
                    trust = torch.where(
                        (param_norm > 0) & (grad_norm > 0),
                        eta * param_norm / (grad_norm + eps),
                        torch.ones_like(param_norm),
                    )
                    g = g.mul(trust)

                state = self.state[p]
                if "momentum_buffer" not in state:
                    buf = state["momentum_buffer"] = torch.clone(g).detach()
                else:
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)

                p.add_(buf, alpha=-lr)

        return loss


def _split_params(model):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return decay, no_decay


def build_optimizer(model, name="lars", lr=1.0, weight_decay=1e-6,
                    momentum=0.9, eta=0.001):
    name = name.lower()
    if name == "lars":
        decay, no_decay = _split_params(model)
        groups = [
            dict(params=decay, weight_decay=weight_decay, lars_adapt=True),
            dict(params=no_decay, weight_decay=0.0, lars_adapt=False),
        ]
        return LARS(groups, lr=lr, momentum=momentum, eta=eta)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                               weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer '{name}'")
