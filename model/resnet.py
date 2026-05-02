import torch
import torch.nn as nn
import warnings
from torchvision.models import ResNet50_Weights, resnet50


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced_channels = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        batch_size, channels, _, _ = x.shape
        weights = self.avg_pool(x).view(batch_size, channels)
        weights = self.fc(weights).view(batch_size, channels, 1, 1)
        return x * weights


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced_channels = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(attention))


class CBAMBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction=reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class IdentityAttention(nn.Module):
    def forward(self, x):
        return x


def build_attention(attention_type, channels):
    if attention_type == "se":
        return SEBlock(channels)
    if attention_type == "cbam":
        return CBAMBlock(channels)
    return IdentityAttention()


class ResNetRetrievalModel(nn.Module):
    def __init__(
        self,
        num_classes,
        embedding_dim=512,
        attention_type=None,
        pretrained=True,
        freeze_backbone=False,
    ):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        try:
            backbone = resnet50(weights=weights)
        except Exception as exc:
            if pretrained:
                warnings.warn(
                    f"Failed to load pretrained ResNet50 weights ({exc}). "
                    "Falling back to randomly initialized weights.",
                    stacklevel=2,
                )
                backbone = resnet50(weights=None)
            else:
                raise

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.attention1 = build_attention(attention_type, 256)
        self.attention2 = build_attention(attention_type, 512)
        self.attention3 = build_attention(attention_type, 1024)
        self.attention4 = build_attention(attention_type, 2048)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.embedding = nn.Sequential(
            nn.Linear(2048, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

        if freeze_backbone:
            for module in [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]:
                for parameter in module.parameters():
                    parameter.requires_grad = False

    def forward_features(self, x):
        x = self.stem(x)
        x = self.attention1(self.layer1(x))
        x = self.attention2(self.layer2(x))
        x = self.attention3(self.layer3(x))
        x = self.attention4(self.layer4(x))
        x = self.pool(x).flatten(1)
        return x

    def forward(self, x):
        features = self.forward_features(x)
        embeddings = self.embedding(features)
        logits = self.classifier(embeddings)
        return {
            "features": features,
            "embeddings": embeddings,
            "logits": logits,
        }
