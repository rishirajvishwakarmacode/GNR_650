import torch.nn as nn

HEAD_INITS = ("kaiming", "normal")


class ProjectionHead(nn.Module):
    def __init__(self, in_dim=512, hidden_dim=512, out_dim=128, use_bn=True,
                 num_layers=2, bn_out=False, init="kaiming"):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if init not in HEAD_INITS:
            raise ValueError(f"init must be one of {HEAD_INITS}, got '{init}'")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_layers = num_layers
        self.bn_out = bn_out

        layers = []
        self._first_block_end = None
        dim = in_dim
        for i in range(num_layers - 1):
            layers.append(nn.Linear(dim, hidden_dim, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            if i == 0:
                self._first_block_end = len(layers)
            dim = hidden_dim
        layers.append(nn.Linear(dim, out_dim, bias=False))
        if bn_out:
            layers.append(nn.BatchNorm1d(out_dim))
        self.net = nn.Sequential(*layers)

        self._initialise_weights(init)
        if bn_out:
            self.net[-1].bias.requires_grad_(False)

    def _initialise_weights(self, init):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if init == "normal":
                    nn.init.normal_(module.weight, std=0.01)
                else:
                    nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def first_block(self):
        if self._first_block_end is None:
            raise ValueError("a 1-layer (linear) head has no hidden block to probe")
        return self.net[:self._first_block_end]

    def forward(self, x):
        return self.net(x)
