from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


def _gaussian_kernel(device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
    kernel = torch.tensor(
        [
            [1.0, 4.0, 6.0, 4.0, 1.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [6.0, 24.0, 36.0, 24.0, 6.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [1.0, 4.0, 6.0, 4.0, 1.0],
        ],
        device=device,
        dtype=dtype or torch.float32,
    )
    kernel /= kernel.sum()
    return kernel


class LaplacianPyramid(nn.Module):
    def __init__(self, num_levels: int = 3) -> None:
        super().__init__()
        if num_levels != 3:
            raise ValueError("This reproduction uses the 3-level pyramid from the paper.")
        self.register_buffer("kernel", _gaussian_kernel().view(1, 1, 5, 5), persistent=False)

    def _blur(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        kernel = self.kernel.expand(channels, 1, 5, 5)
        return F.conv2d(x, kernel, padding=2, groups=channels)

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self._blur(x)[:, :, ::2, ::2]

    def _expand(self, x: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        up = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return self._blur(up)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g0 = x
        g1 = self._reduce(g0)
        g2 = self._reduce(g1)
        l2 = g2
        l1 = g1 - self._expand(g2, g1.shape[-2:])
        l0 = g0 - self._expand(g1, g0.shape[-2:])
        return l0, l1, l2


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1) -> None:
        padding = dilation
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            _group_norm(out_channels),
            nn.ReLU(inplace=True),
        )


class DeepLabLargeFOVBackbone(nn.Module):
    def __init__(self, in_channels: int = 1, feature_channels: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvNormAct(in_channels, 32, dilation=1),
            ConvNormAct(32, 64, dilation=1),
            ConvNormAct(64, 96, dilation=2),
            ConvNormAct(96, 128, dilation=4),
            ConvNormAct(128, feature_channels, dilation=8),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class ChannelAttentionBranch(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = x.shape
        pooled = self.avg_pool(x)
        scores = self.mlp(pooled)
        return scores.view(batch_size, channels, 1, 1)


class SpatialAttentionBranch(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, dilation: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.layers = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            _group_norm(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            _group_norm(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class BottleneckAttentionModule(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, dilation: int = 4) -> None:
        super().__init__()
        self.channel_branch = ChannelAttentionBranch(channels, reduction=reduction)
        self.spatial_branch = SpatialAttentionBranch(channels, reduction=reduction, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = torch.sigmoid(self.channel_branch(x) + self.spatial_branch(x))
        return x + x * attention


class MSADNet(nn.Module):
    def __init__(self, in_channels: int = 1, feature_channels: int = 128, num_classes: int = 4) -> None:
        super().__init__()
        self.pyramid = LaplacianPyramid(num_levels=3)
        self.backbone = DeepLabLargeFOVBackbone(in_channels=in_channels, feature_channels=feature_channels)
        self.bam_blocks = nn.ModuleList([BottleneckAttentionModule(feature_channels) for _ in range(3)])
        self.scale_heads = nn.ModuleList([nn.Conv2d(feature_channels, 1, kernel_size=1) for _ in range(3)])
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((5, 5)),
            nn.Flatten(),
            nn.Linear(feature_channels * 25, feature_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(feature_channels, num_classes),
        )

    def forward(self, images: torch.Tensor, return_attention: bool = False):
        levels = self.pyramid(images)
        feature_maps = [self.backbone(level) for level in levels]
        target_size = feature_maps[0].shape[-2:]

        refined = []
        attention_logits = []
        for index, feature_map in enumerate(feature_maps):
            fused_feature = self.bam_blocks[index](feature_map)
            up_feature = F.interpolate(fused_feature, size=target_size, mode="bilinear", align_corners=False)
            refined.append(up_feature)
            attention_logits.append(self.scale_heads[index](up_feature))

        stacked_logits = torch.stack(attention_logits, dim=1)
        scale_weights = torch.softmax(stacked_logits, dim=1)
        fused = sum(scale_weights[:, index] * refined[index] for index in range(len(refined)))
        logits = self.classifier(fused)
        if return_attention:
            return logits, scale_weights.squeeze(2)
        return logits


if __name__ == "__main__":
    model = MSADNet(in_channels=1, feature_channels=128, num_classes=4)
    dummy = torch.randn(4, 1, 75, 75)
    logits, attention = model(dummy, return_attention=True)
    print("logits:", tuple(logits.shape))
    print("attention:", tuple(attention.shape))
