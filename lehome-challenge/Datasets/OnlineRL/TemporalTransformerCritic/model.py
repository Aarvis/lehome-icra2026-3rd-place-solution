from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class TemporalTransformerCriticConfig:
    action_horizon: int = 10
    latent_dim: int = 1024
    action_dim: int = 16
    state_dim: int = 16
    token_dim: int = 256
    step_hidden_dim: int = 512
    flat_hidden_dim: int = 512
    action_stats_hidden_dim: int = 128
    num_layers: int = 4
    num_heads: int = 8
    mlp_ratio: float = 4.0
    value_hidden_dim: int = 256
    use_layernorm: bool = True
    dropout: float = 0.1


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, *, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OnlineRLTemporalTransformerCritic(nn.Module):
    """Scores an action chunk with temporal self-attention over chunk steps."""

    def __init__(self, config: TemporalTransformerCriticConfig) -> None:
        super().__init__()
        self.config = config

        self.latent_norm = nn.LayerNorm(config.latent_dim) if config.use_layernorm else nn.Identity()
        self.action_norm = nn.LayerNorm(config.action_dim) if config.use_layernorm else nn.Identity()
        self.state_norm = nn.LayerNorm(config.state_dim) if config.use_layernorm else nn.Identity()

        step_input_dim = config.latent_dim + config.action_dim + config.state_dim + config.token_dim
        self.step_fusion = _MLP(
            step_input_dim,
            config.step_hidden_dim,
            config.token_dim,
            dropout=config.dropout,
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.token_dim))
        self.time_embedding = nn.Parameter(torch.zeros(1, config.action_horizon, config.token_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.token_dim,
            nhead=config.num_heads,
            dim_feedforward=int(config.token_dim * config.mlp_ratio),
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers,
            norm=nn.LayerNorm(config.token_dim) if config.use_layernorm else None,
        )

        self.flat_chunk_mlp = _MLP(
            config.action_horizon * config.token_dim,
            config.flat_hidden_dim,
            config.value_hidden_dim,
            dropout=config.dropout,
        )
        self.action_stats_mlp = _MLP(
            config.action_dim * 4,
            config.action_stats_hidden_dim,
            config.action_stats_hidden_dim,
            dropout=config.dropout,
        )
        head_input_dim = config.token_dim + config.value_hidden_dim + config.action_stats_hidden_dim
        self.head_norm = nn.LayerNorm(head_input_dim) if config.use_layernorm else nn.Identity()
        self.value_head = nn.Sequential(
            nn.Linear(head_input_dim, config.value_hidden_dim),
            nn.SiLU(),
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity(),
            nn.Linear(config.value_hidden_dim, 1),
        )
        self.success_head = nn.Sequential(
            nn.Linear(head_input_dim, config.value_hidden_dim),
            nn.SiLU(),
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity(),
            nn.Linear(config.value_hidden_dim, 1),
        )
        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.time_embedding, std=0.02)

    def _validate_inputs(
        self,
        policy_latent: torch.Tensor,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> int:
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
            raise ValueError(f"policy_latent dim mismatch. Expected {self.config.latent_dim}, got {latent_dim}")
        if action_chunk.shape[1] != self.config.action_horizon or action_chunk.shape[2] != self.config.action_dim:
            raise ValueError(
                f"action_chunk shape mismatch. Expected (B,{self.config.action_horizon},{self.config.action_dim}), "
                f"got {tuple(action_chunk.shape)}"
            )
        if state.shape[1] != self.config.state_dim:
            raise ValueError(f"state dim mismatch. Expected {self.config.state_dim}, got {state.shape[1]}")
        return batch_size

    def _action_stats(self, normalized_action: torch.Tensor) -> torch.Tensor:
        action_mean = normalized_action.mean(dim=1)
        action_std = normalized_action.std(dim=1, unbiased=False)
        if normalized_action.shape[1] > 1:
            delta = normalized_action[:, 1:, :] - normalized_action[:, :-1, :]
            delta_mean = delta.mean(dim=1)
            delta_std = delta.std(dim=1, unbiased=False)
        else:
            delta_mean = torch.zeros_like(action_mean)
            delta_std = torch.zeros_like(action_std)
        return torch.cat([action_mean, action_std, delta_mean, delta_std], dim=-1)

    def encode_features(
        self,
        policy_latent: torch.Tensor,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = self._validate_inputs(policy_latent, state, action_chunk)

        normalized_latent = self.latent_norm(policy_latent)
        normalized_action = self.action_norm(action_chunk)
        normalized_state = self.state_norm(state).unsqueeze(1).expand(-1, self.config.action_horizon, -1)
        timestep_tokens = self.time_embedding.expand(batch_size, -1, -1)
        step_inputs = torch.cat(
            [normalized_latent, normalized_action, normalized_state, timestep_tokens],
            dim=-1,
        )
        step_tokens = self.step_fusion(step_inputs)
        cls = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, step_tokens], dim=1)
        encoded = self.transformer(tokens)
        cls_feature = encoded[:, 0]
        flat_feature = self.flat_chunk_mlp(step_tokens.reshape(batch_size, -1))
        action_stats_feature = self.action_stats_mlp(self._action_stats(normalized_action))
        return self.head_norm(torch.cat([cls_feature, flat_feature, action_stats_feature], dim=-1))

    def forward_with_aux(
        self,
        policy_latent: torch.Tensor,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        features = self.encode_features(policy_latent, state, action_chunk)
        return {
            "return": self.value_head(features),
            "success_logit": self.success_head(features),
        }

    def forward(
        self,
        policy_latent: torch.Tensor,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_with_aux(policy_latent, state, action_chunk)["return"]
