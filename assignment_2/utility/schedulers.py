import math


class CosineWarmupScheduler:
    def __init__(self, optimizer, base_lr, warmup_steps, total_steps,
                 final_lr=0.0):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_steps = max(0, int(warmup_steps))
        self.total_steps = max(1, int(total_steps))
        self.final_lr = final_lr
        self._step = 0
        self._set_lr(self._compute_lr(0))

    def _compute_lr(self, step):
        if step < self.warmup_steps:
            return self.base_lr * (step + 1) / max(1, self.warmup_steps)
        progress = (step - self.warmup_steps) / max(
            1, self.total_steps - self.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.final_lr + (self.base_lr - self.final_lr) * cosine

    def _set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self):
        self._step += 1
        lr = self._compute_lr(self._step)
        self._set_lr(lr)
        return lr

    def get_last_lr(self):
        return self._compute_lr(self._step)

    def state_dict(self):
        return {"_step": self._step}

    def load_state_dict(self, state):
        self._step = state["_step"]
        self._set_lr(self._compute_lr(self._step))
