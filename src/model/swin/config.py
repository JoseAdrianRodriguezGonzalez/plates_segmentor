from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class DetectionConfig:
    # Architecture
    pretrained: bool = True
    num_classes: int = 37
    out_channels: int = 256

    # Image transformations inside Faster R-CNN
    min_size: int = 320
    max_size: int = 512

    # Anchors: initial configuration
    anchor_sizes: tuple = (
        (16, 32),
        (32, 64),
        (64, 128),
        (128, 256),
    )

    # Anchor aspect ratios (height / width)
    anchor_aspect_ratios: tuple = (
        (0.25, 0.5, 1.0),
        (0.25, 0.5, 1.0),
        (0.25, 0.5, 1.0),
        (0.25, 0.5, 1.0),
    )

    # RPN
    rpn_pre_nms_top_n_train: int = 1000
    rpn_pre_nms_top_n_test: int = 500
    rpn_post_nms_top_n_train: int = 500
    rpn_post_nms_top_n_test: int = 250
    rpn_batch_size_per_image: int = 128

    # RoI
    roi_output_size: int = 7
    roi_sampling_ratio: int = 2
    box_batch_size_per_image: int = 128
    box_detections_per_img: int = 100
    box_score_thresh: float = 0.05
    box_nms_thresh: float = 0.5

    # Training
    batch_size: int = 1
    num_workers: int = 0
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 30
    grad_clip_norm: float = 5.0

    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    pin_memory: bool = torch.cuda.is_available()


CONFIG = DetectionConfig()
>>>>>>> origin/yolo-clasico
