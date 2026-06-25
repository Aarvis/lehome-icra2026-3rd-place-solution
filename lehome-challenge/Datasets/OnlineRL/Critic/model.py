from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class CriticModelConfig:
    action_horizon: int = 10
    latent_dim: int = 1024
    action_dim: int = 16
    state_dim: int = 16
    step_hidden_dim: int = 512
    step_embed_dim: int = 256
    value_hidden_dim_1: int = 1024
    value_hidden_dim_2: int = 256
    use_layernorm: bool = True
    dropout: float = 0.0

    @property
    def step_input_dim(self) -> int:
        return self.latent_dim + self.action_dim

    @property
    def flattened_step_embed_dim(self) -> int:
        return self.action_horizon * self.step_embed_dim

    @property
    def flattened_action_dim(self) -> int:
        return self.action_horizon * self.action_dim

    @property
    def value_input_dim(self) -> int:
        return self.flattened_step_embed_dim + self.state_dim + self.flattened_action_dim


class StepFusionMLP(nn.Module):
    def __init__(self, config: CriticModelConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        if config.use_layernorm:
            layers.append(nn.LayerNorm(config.step_input_dim))
        layers.extend(
            [
                nn.Linear(config.step_input_dim, config.step_hidden_dim),
                nn.SiLU(),
                nn.Linear(config.step_hidden_dim, config.step_embed_dim),
                nn.SiLU(),
            ]
        )
        if config.dropout > 0:
            layers.append(nn.Dropout(config.dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, step_features: torch.Tensor) -> torch.Tensor:
        return self.net(step_features)


class ValueHead(nn.Module):
    def __init__(self, config: CriticModelConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        if config.use_layernorm:
            layers.append(nn.LayerNorm(config.value_input_dim))
        layers.extend(
            [
                nn.Linear(config.value_input_dim, config.value_hidden_dim_1),
                nn.SiLU(),
            ]
        )
        if config.dropout > 0:
            layers.append(nn.Dropout(config.dropout))
        layers.extend(
            [
                nn.Linear(config.value_hidden_dim_1, config.value_hidden_dim_2),
                nn.SiLU(),
            ]
        )
        if config.dropout > 0:
            layers.append(nn.Dropout(config.dropout))
        layers.append(nn.Linear(config.value_hidden_dim_2, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, fused_features: torch.Tensor) -> torch.Tensor:
        return self.net(fused_features)


class OnlineRLChunkCritic(nn.Module):
    def __init__(self, config: CriticModelConfig) -> None:
        super().__init__()
        self.config = config
        self.step_fusion = StepFusionMLP(config)
        self.value_head = ValueHead(config)

    def forward(
        self,
        policy_latent: torch.Tensor,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        if policy_latent.ndim != 3:
            raise ValueError(f"Expected policy_latent shape (B,H,L), got {tuple(policy_latent.shape)}")
        if action_chunk.ndim != 3:
            raise ValueError(f"Expected action_chunk shape (B,H,A), got {tuple(action_chunk.shape)}")
        if state.ndim != 2:
            raise ValueError(f"Expected state shape (B,S), got {tuple(state.shape)}")

        batch_size, action_horizon, latent_dim = policy_latent.shape
        if action_horizon != self.config.action_horizon:
            raise ValueError(
                f"policy_latent horizon mismatch. Expected {self.config.action_horizon}, got {action_horizon}"
            )
        if latent_dim != self.config.latent_dim:
            raise ValueError(
                f"policy_latent dim mismatch. Expected {self.config.latent_dim}, got {latent_dim}"
            )
        if action_chunk.shape[1] != self.config.action_horizon or action_chunk.shape[2] != self.config.action_dim:
            raise ValueError(
                f"action_chunk shape mismatch. Expected (B,{self.config.action_horizon},{self.config.action_dim}), "
                f"got {tuple(action_chunk.shape)}"
            )
        if state.shape[1] != self.config.state_dim:
            raise ValueError(
                f"state dim mismatch. Expected {self.config.state_dim}, got {state.shape[1]}"
            )

        step_inputs = torch.cat([policy_latent, action_chunk], dim=-1)
        step_inputs = step_inputs.reshape(batch_size * self.config.action_horizon, self.config.step_input_dim)
        step_embeds = self.step_fusion(step_inputs)
        step_embeds = step_embeds.reshape(batch_size, self.config.action_horizon, self.config.step_embed_dim)
        temporal_features = step_embeds.reshape(batch_size, self.config.flattened_step_embed_dim)
        action_chunk_flat = action_chunk.reshape(batch_size, self.config.flattened_action_dim)
        fused = torch.cat([temporal_features, state, action_chunk_flat], dim=-1)
        return self.value_head(fused)
