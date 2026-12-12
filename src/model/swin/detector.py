import torch.nn as nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from src.model.swin.fpn import SwinFPN


class LicensePlateDetector(nn.Module):
    def __init__(self, pretrained=True, num_classes=2, out_channels=256):
        super().__init__()

        self.backbone = SwinFPN(pretrained=pretrained, out_channels=out_channels)

        anchor_generator = AnchorGenerator(
            sizes=((16, 32), (32, 64), (64, 128), (128, 256)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 4,
        )

        roi_pooler = MultiScaleRoIAlign(
            featmap_names=["0", "1", "2", "3"], output_size=7, sampling_ratio=2
        )
        self.detector = FasterRCNN(
            backbone=self.backbone,
            num_classes=num_classes,
            rpn_anchor_generator=anchor_generator,
            box_roi_pool=roi_pooler,
        )

    def forward(self, images, targets=None):
        return self.detector(images, targets)
