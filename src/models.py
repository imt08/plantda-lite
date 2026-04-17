"""
Model definitions: MobileNetV3-Small, GhostNet, ShuffleNetV2 with optional SimAM attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional

try:
    from config import NUM_CLASSES
except ImportError:
    from .config import NUM_CLASSES


# =============================================================================
# SimAM: Simple, Parameter-Free Attention Module
# Paper: "SimAM: A Simple, Parameter-Free Attention Module for CNNs" (ICML 2021)
# =============================================================================

class SimAM(nn.Module):
    """
    SimAM: Simple, Parameter-Free Attention Module.

    Generates 3D attention weights without any learnable parameters.
    Uses energy-based attention derived from neuroscience principles.
    """

    def __init__(self, e_lambda: float = 1e-4):
        super().__init__()
        self.e_lambda = e_lambda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, H, W)
        b, c, h, w = x.size()

        # Spatial size
        n = w * h - 1

        # Calculate variance across spatial dimensions
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5

        # Apply sigmoid to get attention weights
        return x * torch.sigmoid(y)


# =============================================================================
# MobileNetV3-Small
# =============================================================================

class MobileNetV3Small(nn.Module):
    """
    MobileNetV3-Small with optional SimAM attention.

    Parameters: ~2.5M
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        use_simam: bool = False,
    ):
        super().__init__()

        # Load pretrained MobileNetV3-Small
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.mobilenet_v3_small(weights=weights)

        # Get feature dimension
        self.feature_dim = self.backbone.classifier[0].in_features

        # Replace classifier
        self.backbone.classifier = nn.Identity()

        # SimAM attention (applied after feature extraction)
        self.use_simam = use_simam
        if use_simam:
            self.simam = SimAM()

        # New classifier head
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 1024),
            nn.Hardswish(),
            nn.Dropout(p=0.2),
            nn.Linear(1024, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before classifier."""
        # Get features from backbone (before pooling)
        x = self.backbone.features(x)

        # Apply SimAM if enabled
        if self.use_simam:
            x = self.simam(x)

        # Global average pooling
        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        return self.classifier(features)


# =============================================================================
# GhostNet
# =============================================================================

class GhostModule(nn.Module):
    """Ghost module: generates more features with fewer parameters."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        stride: int = 1,
    ):
        super().__init__()
        self.out_channels = out_channels
        init_channels = out_channels // ratio
        new_channels = init_channels * (ratio - 1)

        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_channels, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True),
        )

        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, :self.out_channels, :, :]


class GhostBottleneck(nn.Module):
    """Ghost bottleneck with optional SE attention."""

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        dw_kernel_size: int = 3,
        stride: int = 1,
        use_se: bool = False,
    ):
        super().__init__()
        self.stride = stride

        # Point-wise expansion
        self.ghost1 = GhostModule(in_channels, mid_channels)

        # Depth-wise convolution
        if stride > 1:
            self.conv_dw = nn.Sequential(
                nn.Conv2d(mid_channels, mid_channels, dw_kernel_size, stride,
                         (dw_kernel_size - 1) // 2, groups=mid_channels, bias=False),
                nn.BatchNorm2d(mid_channels),
            )
        else:
            self.conv_dw = nn.Identity()

        # Squeeze-and-excitation
        self.use_se = use_se
        if use_se:
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(mid_channels, mid_channels // 4, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels // 4, mid_channels, 1),
                nn.Sigmoid(),
            )

        # Point-wise projection
        self.ghost2 = GhostModule(mid_channels, out_channels)

        # Shortcut
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, dw_kernel_size, stride,
                         (dw_kernel_size - 1) // 2, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.ghost1(x)
        x = self.conv_dw(x)
        if self.use_se:
            x = x * self.se(x)
        x = self.ghost2(x)
        return x + self.shortcut(residual)


class GhostNet(nn.Module):
    """
    GhostNet: More Features from Cheap Operations.

    Parameters: ~5.2M
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        use_simam: bool = False,
        width_mult: float = 1.0,
    ):
        super().__init__()

        # GhostNet configuration (simplified version)
        # [kernel, exp_size, out_channels, use_se, stride]
        cfgs = [
            [3, 16, 16, False, 1],
            [3, 48, 24, False, 2],
            [3, 72, 24, False, 1],
            [5, 72, 40, True, 2],
            [5, 120, 40, True, 1],
            [3, 240, 80, False, 2],
            [3, 200, 80, False, 1],
            [3, 184, 80, False, 1],
            [3, 184, 80, False, 1],
            [3, 480, 112, True, 1],
            [3, 672, 112, True, 1],
            [5, 672, 160, True, 2],
            [5, 960, 160, False, 1],
            [5, 960, 160, True, 1],
            [5, 960, 160, False, 1],
            [5, 960, 160, True, 1],
        ]

        # First convolution
        out_channels = int(16 * width_mult)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(3, out_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        in_channels = out_channels

        # Build blocks
        stages = []
        for k, exp_size, c, use_se, s in cfgs:
            out_channels = int(c * width_mult)
            mid_channels = int(exp_size * width_mult)
            stages.append(GhostBottleneck(in_channels, mid_channels, out_channels, k, s, use_se))
            in_channels = out_channels

        self.blocks = nn.Sequential(*stages)

        # Final convolution
        out_channels = int(960 * width_mult)
        self.conv_head = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.feature_dim = out_channels

        # SimAM attention
        self.use_simam = use_simam
        if use_simam:
            self.simam = SimAM()

        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, 1280),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(1280, num_classes),
        )

        # Initialize weights
        self._initialize_weights()

        # Load pretrained weights if available
        if pretrained:
            self._load_pretrained()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _load_pretrained(self):
        """Load pretrained weights from timm if available."""
        try:
            import timm
            pretrained_model = timm.create_model('ghostnet_100', pretrained=True)
            # Load only matching keys
            pretrained_dict = pretrained_model.state_dict()
            model_dict = self.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                             if k in model_dict and v.shape == model_dict[k].shape}
            model_dict.update(pretrained_dict)
            self.load_state_dict(model_dict, strict=False)
            print(f"Loaded {len(pretrained_dict)}/{len(model_dict)} pretrained GhostNet weights")
        except ImportError:
            print("timm not installed, using random initialization for GhostNet")
        except Exception as e:
            print(f"Could not load pretrained GhostNet weights: {e}")

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before classifier."""
        x = self.conv_stem(x)
        x = self.blocks(x)
        x = self.conv_head(x)

        if self.use_simam:
            x = self.simam(x)

        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_stem(x)
        x = self.blocks(x)
        x = self.conv_head(x)

        if self.use_simam:
            x = self.simam(x)

        x = self.classifier(x)
        return x


# =============================================================================
# ShuffleNetV2
# =============================================================================

class ShuffleNetV2(nn.Module):
    """
    ShuffleNetV2 with optional SimAM attention.

    Parameters: ~1.4M (x0.5) or ~2.3M (x1.0)
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        use_simam: bool = False,
        width_mult: float = 1.0,
    ):
        super().__init__()

        # Load pretrained ShuffleNetV2
        if width_mult == 0.5:
            weights = models.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.shufflenet_v2_x0_5(weights=weights)
            self.feature_dim = 1024
        else:
            weights = models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.shufflenet_v2_x1_0(weights=weights)
            self.feature_dim = 1024

        # Remove original classifier
        self.backbone.fc = nn.Identity()

        # SimAM attention
        self.use_simam = use_simam
        if use_simam:
            self.simam = SimAM()

        # New classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before classifier."""
        x = self.backbone.conv1(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.stage2(x)
        x = self.backbone.stage3(x)
        x = self.backbone.stage4(x)
        x = self.backbone.conv5(x)

        if self.use_simam:
            x = self.simam(x)

        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        return self.classifier(features)


# =============================================================================
# ResNet-50 (Teacher model for KD+DA)
# =============================================================================

class ResNet50Teacher(nn.Module):
    """
    ResNet-50 teacher model for knowledge distillation.

    Parameters: ~25M (not lightweight — used only as teacher)
    Used for KD+DA experiments: train with transductive LMMD,
    then distill to ShuffleNetV2 student.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
    ):
        super().__init__()

        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet50(weights=weights)

        # Feature dimension before classifier
        self.feature_dim = self.backbone.fc.in_features  # 2048

        # Remove original classifier
        self.backbone.fc = nn.Identity()

        # New classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before classifier (for MMD/LMMD)."""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        return self.classifier(features)


# =============================================================================
# Model Factory
# =============================================================================

def get_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    use_simam: bool = False,
) -> nn.Module:
    """
    Get model by name.

    Args:
        model_name: One of "mobilenetv3_small", "ghostnet", "shufflenetv2"
        num_classes: Number of output classes
        pretrained: Whether to load pretrained weights
        use_simam: Whether to add SimAM attention

    Returns:
        Model instance
    """
    model_name = model_name.lower()

    # Handle _simam suffix
    if model_name.endswith("_simam"):
        use_simam = True
        model_name = model_name.replace("_simam", "")

    if model_name == "mobilenetv3_small" or model_name == "mobilenetv3":
        return MobileNetV3Small(num_classes, pretrained, use_simam)
    elif model_name == "ghostnet":
        return GhostNet(num_classes, pretrained, use_simam)
    elif model_name == "shufflenetv2":
        return ShuffleNetV2(num_classes, pretrained, use_simam)
    elif model_name == "resnet50":
        return ResNet50Teacher(num_classes, pretrained)
    else:
        raise ValueError(f"Unknown model: {model_name}. Available: mobilenetv3_small, ghostnet, shufflenetv2, resnet50")


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model_name: str) -> dict:
    """Get model information."""
    model = get_model(model_name, pretrained=False)
    return {
        "name": model_name,
        "parameters": count_parameters(model),
        "parameters_millions": count_parameters(model) / 1e6,
    }


if __name__ == "__main__":
    # Test models
    print("Testing models...")

    for name in ["mobilenetv3_small", "ghostnet", "shufflenetv2"]:
        print(f"\n{name}:")
        model = get_model(name, pretrained=False)
        params = count_parameters(model)
        print(f"  Parameters: {params:,} ({params/1e6:.2f}M)")

        # Test forward pass
        x = torch.randn(2, 3, 224, 224)
        y = model(x)
        print(f"  Input: {x.shape} -> Output: {y.shape}")

        # Test with SimAM
        model_simam = get_model(name, pretrained=False, use_simam=True)
        params_simam = count_parameters(model_simam)
        print(f"  With SimAM: {params_simam:,} (same, SimAM is parameter-free)")
