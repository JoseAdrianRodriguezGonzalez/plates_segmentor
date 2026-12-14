from collections import OrderedDict
import torch
import torch.nn as nn
from torchvision.ops import FeaturePyramidNetwork
from src.model.swin.backbone import SwinTinyBackbone


class SwinFPN(nn.Module):
    def __init__(self, pretrained=True, out_channels=256):
        super().__init__()

        self.backbone = SwinTinyBackbone(pretrained=pretrained)

        self.fpn = FeaturePyramidNetwork(
            in_channels_list=self.backbone.feature_channels, out_channels=out_channels
        )

        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> OrderedDict:

        features = self.backbone(x)

        pyramid = self.fpn(features)

        return pyramid
