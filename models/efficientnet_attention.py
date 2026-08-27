import torch
import torch.nn as nn
import torchvision.models as models


# ============================================================
# CHANNEL ATTENTION
# ============================================================

class ChannelAttention(nn.Module):

    def __init__(self, channels, reduction=16):

        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(
                channels,
                channels // reduction,
                kernel_size=1,
                bias=False
            ),

            nn.ReLU(),

            nn.Conv2d(
                channels // reduction,
                channels,
                kernel_size=1,
                bias=False
            )
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg_out = self.mlp(
            self.avg_pool(x)
        )

        max_out = self.mlp(
            self.max_pool(x)
        )

        attention = self.sigmoid(
            avg_out + max_out
        )

        return x * attention


# ============================================================
# SPATIAL ATTENTION
# ============================================================

class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):

        super().__init__()

        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=padding,
            bias=False
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg_out = torch.mean(
            x,
            dim=1,
            keepdim=True
        )

        max_out, _ = torch.max(
            x,
            dim=1,
            keepdim=True
        )

        attention = torch.cat(
            [avg_out, max_out],
            dim=1
        )

        attention = self.sigmoid(
            self.conv(attention)
        )

        return x * attention


# ============================================================
# COMBINED ATTENTION
# ============================================================

class AttentionBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.channel_attention = ChannelAttention(
            channels
        )

        self.spatial_attention = SpatialAttention()

    def forward(self, x):

        x = self.channel_attention(x)

        x = self.spatial_attention(x)

        return x


# ============================================================
# EFFICIENTNET-B3 + ATTENTION
# ============================================================

class EfficientNetB3Attention(nn.Module):

    def __init__(self, num_classes=1):

        super().__init__()

        # ----------------------------------------------------
        # Load pretrained EfficientNet-B3
        # ----------------------------------------------------

        weights = (
            models.EfficientNet_B3_Weights.DEFAULT
        )

        self.backbone = models.efficientnet_b3(
            weights=weights
        )

        # ----------------------------------------------------
        # EfficientNet-B3 feature extractor
        # ----------------------------------------------------

        self.features = self.backbone.features

        # EfficientNet-B3 outputs 1536 channels
        feature_channels = 1536

        # ----------------------------------------------------
        # Attention
        # ----------------------------------------------------

        self.attention = AttentionBlock(
            feature_channels
        )

        # ----------------------------------------------------
        # Global Average Pooling
        # ----------------------------------------------------

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # ----------------------------------------------------
        # Classifier
        # ----------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Dropout(0.4),

            nn.Linear(
                feature_channels,
                512
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                512,
                num_classes
            )
        )

    # ========================================================
    # FORWARD PASS
    # ========================================================

    def forward(self, x):

        # EfficientNet feature extraction
        x = self.features(x)

        # Attention-based feature enhancement
        x = self.attention(x)

        # Global average pooling
        x = self.global_pool(x)

        # Flatten
        x = torch.flatten(
            x,
            start_dim=1
        )

        # Classification
        x = self.classifier(x)

        return x


# ============================================================
# TEST MODEL
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Testing EfficientNet-B3 + Attention")
    print("=" * 60)

    model = EfficientNetB3Attention()

    print(model)

    # Test input
    test_input = torch.randn(
        2,
        3,
        300,
        300
    )

    with torch.no_grad():

        output = model(test_input)

    print()
    print("Input shape :", test_input.shape)
    print("Output shape:", output.shape)

    print("=" * 60)
    print("MODEL TEST SUCCESSFUL")
    print("=" * 60)