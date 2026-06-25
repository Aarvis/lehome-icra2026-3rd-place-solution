from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class PPOHeadConfig:
    action_horizon: int = 10
    action_dim: int = 12
    latent_dim: int = 1024
    state_dim: int = 12
    token_dim: int = 256
    num_layers: int = 4
    num_heads: int = 8
    mlp_ratio: float = 2.0
    dropout: float = 0.0
    log_std_init: float = -0.5
    min_log_std: float = -5.0
    max_log_std: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def _build_encoder(config: PPOHeadConfig) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=config.token_dim,
        nhead=config.num_heads,
        dim_feedforward=int(config.token_dim * config.mlp_ratio),
        dropout=config.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=False,
    )
    return nn.TransformerEncoder(layer, num_layers=config.num_layers)


class _TemporalBackbone(nn.Module):
    def __init__(self, config: PPOHeadConfig):
        super().__init__()
        self.config = config
        input_dim = config.latent_dim + config.action_dim + config.state_dim
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, config.token_dim),
            nn.GELU(),
            nn.Linear(config.token_dim, config.token_dim),
        )
        self.time_embedding = nn.Parameter(torch.zeros(1, config.action_horizon, config.token_dim))
        self.encoder = _build_encoder(config)
        self.output_norm = nn.LayerNorm(config.token_dim)

    def forward(self, policy_latent: torch.Tensor, base_action: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if policy_latent.ndim != 3:
            raise ValueError(f"Expected policy_latent shape (B,H,L), got {tuple(policy_latent.shape)}")
        if base_action.ndim != 3:
            raise ValueError(f"Expected base_action shape (B,H,A), got {tuple(base_action.shape)}")
        if state.ndim != 2:
            raise ValueError(f"Expected state shape (B,S), got {tuple(state.shape)}")

        batch_size, horizon, latent_dim = policy_latent.shape
        if horizon != self.config.action_horizon:
            raise ValueError(f"Expected horizon={self.config.action_horizon}, got {horizon}")
        if latent_dim != self.config.latent_dim:
            raise ValueError(f"Expected latent_dim={self.config.latent_dim}, got {latent_dim}")
        if base_action.shape != (batch_size, horizon, self.config.action_dim):
            raise ValueError(
                f"Expected base_action shape {(batch_size, horizon, self.config.action_dim)}, "
                f"got {tuple(base_action.shape)}"
            )
        if state.shape != (batch_size, self.config.state_dim):
            raise ValueError(f"Expected state shape {(batch_size, self.config.state_dim)}, got {tuple(state.shape)}")

        state_tokens = state[:, None, :].expand(batch_size, horizon, self.config.state_dim)
        tokens = torch.cat([policy_latent, base_action, state_tokens], dim=-1)
        tokens = self.input_proj(tokens) + self.time_embedding[:, :horizon, :]
        tokens = self.encoder(tokens)
        return self.output_norm(tokens)


class TemporalActorHead(nn.Module):
    def __init__(self, config: PPOHeadConfig):
        super().__init__()
        self.config = config
        self.backbone = _TemporalBackbone(config)
        self.mean_head = nn.Sequential(
            nn.Linear(config.token_dim, config.token_dim),
            nn.GELU(),
            nn.Linear(config.token_dim, config.action_dim),
        )
        self.log_std = nn.Parameter(torch.full((config.action_horizon, config.action_dim), config.log_std_init))
        self.reset_output_to_zero()

    def reset_output_to_zero(self) -> None:
        final = self.mean_head[-1]
        if isinstance(final, nn.Linear):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def forward(self, policy_latent: torch.Tensor, base_action: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.backbone(policy_latent, base_action, state)
        mean = self.mean_head(tokens)
        log_std = torch.clamp(self.log_std, self.config.min_log_std, self.config.max_log_std)
        log_std = log_std.unsqueeze(0).expand_as(mean)
        return mean, torch.exp(log_std)


class TemporalValueHead(nn.Module):
    def __init__(self, config: PPOHeadConfig):
        super().__init__()
        self.config = config
        self.backbone = _TemporalBackbone(config)
        self.value_head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.LayerNorm(config.action_horizon * config.token_dim),
            nn.Linear(config.action_horizon * config.token_dim, config.token_dim),
            nn.GELU(),
            nn.Linear(config.token_dim, 1),
        )
        self.reset_output_to_zero()

    def reset_output_to_zero(self) -> None:
        final = self.value_head[-1]
        if isinstance(final, nn.Linear):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def forward(self, policy_latent: torch.Tensor, base_action: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(policy_latent, base_action, state)
        return self.value_head(tokens).squeeze(-1)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable
