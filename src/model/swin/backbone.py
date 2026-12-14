from collections import OrderedDict
import timm
import torch
import torch.nn as nn


class SwinTinyBackbone(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        model_name: str = "swin_tiny_patch4_window7_224.ms_in1k",
    ):
        super().__init__()
        self.body = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            dynamic_img_size=True,
        )
        self.feature_channels = self.body.feature_info.channels()
        self.feature_reductions = self.body.feature_info.reduction()
        self.out_channels = max(self.feature_channels)

    def forward(self, x: torch.Tensor) -> OrderedDict:
        features = self.body(x)
        output = OrderedDict()
        for index, feature in enumerate(features):
            channels = self.feature_channels[index]
            if feature.shape[1] == channels:
                pass
            elif feature.shape[-1] == channels:
                feature = feature.permute(0, 3, 1, 2).contiguous()
            else:
                raise ValueError(
                    f"Unexpected feature shape: {feature.shape}. "
                    f"Expected {channels} channels."
                )

            output[str(index)] = feature

        return output
