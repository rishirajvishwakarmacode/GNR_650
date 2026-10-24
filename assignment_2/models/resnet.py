"""
Configurable ResNet backbone, implemented from scratch in PyTorch primitives.

This module provides a small-image ResNet encoder used as the SSL (SimCLR)
backbone for the GNR650 Assignment 2 pipeline. It is built only from standard
PyTorch layers (``nn.Conv2d``, ``nn.BatchNorm2d``, ``nn.ReLU``, ``nn.Linear``-free
here) and initialised from scratch -- no pretrained weights, no ``torchvision``
model zoo, no ``timm``/Hugging Face.

The backbone returns a feature vector, not class logits, so it can be frozen and
linear-probed later:

    for parameter in encoder.parameters():
        parameter.requires_grad = False

Supported experimental configurations (same encoder class, resolution is purely a
data-preprocessing parameter):

    A  ResNet-18-style  (2, 2, 2, 2)  128 x 128
    B  ResNet-18-style  (2, 2, 2, 2)  160 x 160
    C  ResNet-34-style  (3, 4, 6, 3)  160 x 160
"""

import torch
import torch.nn as nn


# --------------------------------------------------
# Convolution helpers
# --------------------------------------------------
def conv3x3(in_channels, out_channels, stride=1):
    """3x3 convolution with padding 1 and no bias (BN follows)."""
    return nn.Conv2d(
        in_channels, out_channels,
        kernel_size=3, stride=stride, padding=1, bias=False,
    )


def conv1x1(in_channels, out_channels, stride=1):
    """1x1 convolution, used for the projection shortcut."""
    return nn.Conv2d(
        in_channels, out_channels,
        kernel_size=1, stride=stride, padding=0, bias=False,
    )


# --------------------------------------------------
# Basic residual block (two 3x3 convolutions)
# --------------------------------------------------
class BasicBlock(nn.Module):
    """
    Conventional ResNet basic block.

        x -> conv3x3(stride) -> BN -> ReLU -> conv3x3(1) -> BN -> (+ shortcut) -> ReLU

    When the input and output shapes differ (channel change or spatial
    downsampling) the identity shortcut is replaced by a projection shortcut:
    conv1x1(stride) -> BN.
    """

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = conv3x3(in_channels, out_channels, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = conv3x3(out_channels, out_channels, stride=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Projection shortcut only when dimensions change.
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                conv1x1(in_channels, out_channels, stride=stride),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


# --------------------------------------------------
# Configurable ResNet encoder
# --------------------------------------------------
class CustomResNet(nn.Module):
    """
    Small-image ResNet feature encoder.

    Parameters
    ----------
    layers : tuple[int, int, int, int]
        Number of basic blocks in each of the four stages, e.g. (2, 2, 2, 2)
        for a ResNet-18-style model or (3, 4, 6, 3) for ResNet-34-style.
    in_channels : int
        Number of input image channels (3 for RGB).
    feature_dim : int
        Expected dimensionality of the returned feature vector. Must equal the
        width of the final stage (512 with the default stage widths); validated
        in ``__init__`` so a mistake fails loudly rather than silently.
    stem_channels : int
        Output channels of the stem / width of stage 1 (default 64).
    zero_init_residual : bool
        If True, zero-initialise the last BatchNorm in every basic block so each
        residual branch starts as an identity mapping. This is a documented,
        opt-in strategy that often eases optimisation of deep residual nets and
        self-supervised training. Default False (standard BN init).
    stem : str
        ``"cifar"`` (default): 3x3 stride-1 conv, no pooling -- no downsampling.
        ``"half"``: 3x3 stride-1 conv + 3x3 stride-2 max-pool -- 2x downsampling.
        ``"imagenet"``: 7x7 stride-2 conv + 3x3 stride-2 max-pool -- 4x
        downsampling (the standard ResNet / SimCLRv2 stem for inputs > 32px).
        The stem changes the state_dict only for ``"imagenet"`` (7x7 kernel), so
        the stem must always be rebuilt from the checkpoint config.

    The forward pass maps ``[B, in_channels, H, W] -> [B, feature_dim]``. The same
    instance handles 128x128 and 160x160 inputs unchanged because the final
    pooling is adaptive.
    """

    # Stage output widths are fixed by the conventional ResNet design.
    _stage_channels = (64, 128, 256, 512)

    _stems = ("cifar", "half", "imagenet")

    def __init__(self, layers=(2, 2, 2, 2), in_channels=3, feature_dim=512,
                 stem_channels=64, zero_init_residual=False, stem="cifar"):
        super().__init__()

        if len(layers) != 4:
            raise ValueError(f"`layers` must have 4 entries, got {len(layers)}")
        if stem not in self._stems:
            raise ValueError(f"`stem` must be one of {self._stems}, got '{stem}'")

        final_width = self._stage_channels[-1] * BasicBlock.expansion
        if feature_dim != final_width:
            raise ValueError(
                f"feature_dim={feature_dim} does not match the final stage "
                f"width {final_width}. With the default stage widths the "
                f"encoder produces a {final_width}-d vector."
            )

        self.feature_dim = feature_dim
        self._layers = tuple(layers)
        self._zero_init_residual = zero_init_residual
        self.stem_type = stem

        # Stem. "cifar": 3x3/s1, no pool. "half": + 3x3/s2 max-pool.
        # "imagenet": 7x7/s2 conv + 3x3/s2 max-pool.
        if stem == "imagenet":
            stem_conv = nn.Conv2d(in_channels, stem_channels, kernel_size=7,
                                  stride=2, padding=3, bias=False)
        else:
            stem_conv = nn.Conv2d(in_channels, stem_channels, kernel_size=3,
                                  stride=1, padding=1, bias=False)
        stem_layers = [stem_conv, nn.BatchNorm2d(stem_channels), nn.ReLU(inplace=True)]
        if stem in ("half", "imagenet"):
            stem_layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
        self.stem = nn.Sequential(*stem_layers)

        # Residual stages. Stage 1 keeps resolution; stages 2-4 downsample by 2.
        self._in_channels = stem_channels
        self.stage1 = self._make_stage(self._stage_channels[0], layers[0], stride=1)
        self.stage2 = self._make_stage(self._stage_channels[1], layers[1], stride=2)
        self.stage3 = self._make_stage(self._stage_channels[2], layers[2], stride=2)
        self.stage4 = self._make_stage(self._stage_channels[3], layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self._initialise_weights()

    def _make_stage(self, out_channels, num_blocks, stride):
        """Build one residual stage; only its first block uses ``stride``."""
        blocks = []
        blocks.append(BasicBlock(self._in_channels, out_channels, stride=stride))
        self._in_channels = out_channels * BasicBlock.expansion
        for _ in range(1, num_blocks):
            blocks.append(BasicBlock(self._in_channels, out_channels, stride=1))
        return nn.Sequential(*blocks)

    def _initialise_weights(self):
        """Explicit from-scratch initialisation (no pretrained weights)."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

        # Optional: start every residual branch as the identity mapping.
        if self._zero_init_residual:
            for module in self.modules():
                if isinstance(module, BasicBlock):
                    nn.init.constant_(module.bn2.weight, 0.0)

    def forward_features(self, x):
        """Return the pre-pool feature map ``[B, 512, h, w]`` (useful later)."""
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    @torch.no_grad()
    def stage_output_shapes(self, input_hw=(128, 128), batch_size=1):
        """
        Report tensor shapes after the stem and each stage for a dummy input.

        Returns a list of ``(name, shape_tuple)`` pairs. Runs on the module's
        current device under ``no_grad`` -- purely for inspection / reporting,
        never hard-coded.
        """
        device = next(self.parameters()).device
        h, w = input_hw
        was_training = self.training
        self.eval()

        x = torch.zeros(batch_size, 3, h, w, device=device)
        shapes = []
        x = self.stem(x)
        shapes.append(("stem", tuple(x.shape)))
        for name in ("stage1", "stage2", "stage3", "stage4"):
            x = getattr(self, name)(x)
            shapes.append((name, tuple(x.shape)))
        x = self.avgpool(x)
        shapes.append(("avgpool", tuple(x.shape)))
        shapes.append(("flatten", (batch_size, self.feature_dim)))

        if was_training:
            self.train()
        return shapes


# --------------------------------------------------
# Named factory functions (architecture independent of input resolution)
# --------------------------------------------------
def resnet18_custom(**kwargs):
    """ResNet-18-style encoder: blocks (2, 2, 2, 2)."""
    return CustomResNet(layers=(2, 2, 2, 2), **kwargs)


def resnet34_custom(**kwargs):
    """ResNet-34-style encoder: blocks (3, 4, 6, 3)."""
    return CustomResNet(layers=(3, 4, 6, 3), **kwargs)
