from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


def _require_torchvision_models():
    try:
        import torchvision.models as tv_models
    except ImportError as exc:
        raise ImportError(
            "torchvision is required for Critic_Model. Install torchvision in the active Python environment."
        ) from exc
    return tv_models


_BACKBONE_SPECS = {
    "convnext_tiny": ("convnext_tiny", "ConvNeXt_Tiny_Weights", 768),
    "convnext_small": ("convnext_small", "ConvNeXt_Small_Weights", 768),
    "convnext_base": ("convnext_base", "ConvNeXt_Base_Weights", 1024),
    "convnext_large": ("convnext_large", "ConvNeXt_Large_Weights", 1536),
}


@dataclass
class CriticModelConfig:
    backbone_name: str = "convnext_tiny"
    pretrained_backbone: bool = True
    freeze_backbone: bool = True
    image_embed_dim: int = 256
    state_hidden_dim: int = 64
    state_embed_dim: int = 128
    action_hidden_dim: int = 256
    action_embed_dim: int = 128
    fusion_hidden_dim_1: int = 512
    fusion_hidden_dim_2: int = 256
    state_dim: int = 12
    action_chunk_dim: int = 120


def build_convnext_feature_extractor(backbone_name: str, pretrained: bool) -> tuple[nn.Module, int]:
    if backbone_name not in _BACKBONE_SPECS:
        raise ValueError(f"Unsupported ConvNeXt backbone: {backbone_name}")

    tv_models = _require_torchvision_models()
    constructor_name, weights_name, output_dim = _BACKBONE_SPECS[backbone_name]
    constructor = getattr(tv_models, constructor_name)
    weights = getattr(tv_models, weights_name).DEFAULT if pretrained else None
    backbone = constructor(weights=weights)
    feature_extractor = nn.Sequential(backbone.features, backbone.avgpool, nn.Flatten(1))
    return feature_extractor, output_dim


class SharedConvNeXtImageEncoder(nn.Module):
    def __init__(self, backbone_name: str, pretrained: bool, freeze_backbone: bool, image_embed_dim: int) -> None:
        super().__init__()
        self.backbone, backbone_output_dim = build_convnext_feature_extractor(backbone_name, pretrained)
        self.projection = nn.Linear(backbone_output_dim, image_embed_dim)

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def encode_single(self, image: torch.Tensor) -> torch.Tensor:
        features = self.backbone(image)
        return self.projection(features)

    def forward(self, top_image: torch.Tensor, left_image: torch.Tensor, right_image: torch.Tensor) -> torch.Tensor:
        top_embed = self.encode_single(top_image)
        left_embed = self.encode_single(left_image)
        right_embed = self.encode_single(right_image)
        return torch.cat([top_embed, left_embed, right_embed], dim=-1)


class StateEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class ActionEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, action_chunk: torch.Tensor) -> torch.Tensor:
        return self.net(action_chunk)


class CriticHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim_1: int, hidden_dim_2: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim_2, 1),
        )

    def forward(self, fused_features: torch.Tensor) -> torch.Tensor:
        return self.net(fused_features)


class ClothFoldingCritic(nn.Module):
    def __init__(self, config: CriticModelConfig) -> None:
        super().__init__()
        self.config = config
        self.image_encoder = SharedConvNeXtImageEncoder(
            backbone_name=config.backbone_name,
            pretrained=config.pretrained_backbone,
            freeze_backbone=config.freeze_backbone,
            image_embed_dim=config.image_embed_dim,
        )
        self.state_encoder = StateEncoder(
            input_dim=config.state_dim,
            hidden_dim=config.state_hidden_dim,
            output_dim=config.state_embed_dim,
        )
        self.action_encoder = ActionEncoder(
            input_dim=config.action_chunk_dim,
            hidden_dim=config.action_hidden_dim,
            output_dim=config.action_embed_dim,
        )

        fusion_input_dim = (3 * config.image_embed_dim) + config.state_embed_dim + config.action_embed_dim
        self.critic_head = CriticHead(
            input_dim=fusion_input_dim,
            hidden_dim_1=config.fusion_hidden_dim_1,
            hidden_dim_2=config.fusion_hidden_dim_2,
        )

    def forward(
        self,
        top_image: torch.Tensor,
        left_image: torch.Tensor,
        right_image: torch.Tensor,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        image_features = self.image_encoder(top_image, left_image, right_image)
        state_features = self.state_encoder(state)
        action_features = self.action_encoder(action_chunk)
        fused = torch.cat([image_features, state_features, action_features], dim=-1)
        return self.critic_head(fused)
