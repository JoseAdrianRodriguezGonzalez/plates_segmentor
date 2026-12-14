import torch
import torch.nn as nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

from src.model.swin.config import CONFIG, DetectionConfig
from src.model.swin.fpn import SwinFPN


class LicensePlateDetector(nn.Module):
    def __init__(self, config: DetectionConfig = CONFIG):
        super().__init__()

        self.backbone = SwinFPN(
            pretrained=config.pretrained, out_channels=config.out_channels
        )

        anchor_generator = AnchorGenerator(
            sizes=config.anchor_sizes, aspect_ratios=config.anchor_aspect_ratios
        )

        roi_pooler = MultiScaleRoIAlign(
            featmap_names=["0", "1", "2", "3"],
            output_size=config.roi_output_size,
            sampling_ratio=config.roi_sampling_ratio,
        )

        self.detector = FasterRCNN(
            backbone=self.backbone,
            num_classes=config.num_classes,
            min_size=config.min_size,
            max_size=config.max_size,
            rpn_anchor_generator=anchor_generator,
            box_roi_pool=roi_pooler,
            rpn_pre_nms_top_n_train=(config.rpn_pre_nms_top_n_train),
            rpn_pre_nms_top_n_test=(config.rpn_pre_nms_top_n_test),
            rpn_post_nms_top_n_train=(config.rpn_post_nms_top_n_train),
            rpn_post_nms_top_n_test=(config.rpn_post_nms_top_n_test),
            rpn_batch_size_per_image=(config.rpn_batch_size_per_image),
            box_batch_size_per_image=(config.box_batch_size_per_image),
            box_detections_per_img=(config.box_detections_per_img),
            box_score_thresh=config.box_score_thresh,
            box_nms_thresh=config.box_nms_thresh,
        )

    def forward(self, images, targets=None):

        return self.detector(images, targets)
