"""Model package: from-scratch ResNet backbones for the SSL pipeline."""

from models.resnet import (
    BasicBlock,
    CustomResNet,
    conv1x1,
    conv3x3,
    resnet18_custom,
    resnet34_custom,
)
from models.model_stats import count_parameters, format_count
from models.projection_head import ProjectionHead
from models.simclr import SimCLRModel, build_encoder, build_simclr_model
from models.moco import (
    MoCoModel,
    SplitBatchNorm,
    build_moco_model,
    convert_splitbn,
)

__all__ = [
    "BasicBlock",
    "CustomResNet",
    "conv1x1",
    "conv3x3",
    "resnet18_custom",
    "resnet34_custom",
    "count_parameters",
    "format_count",
    "ProjectionHead",
    "SimCLRModel",
    "build_encoder",
    "build_simclr_model",
    "MoCoModel",
    "SplitBatchNorm",
    "build_moco_model",
    "convert_splitbn",
]
