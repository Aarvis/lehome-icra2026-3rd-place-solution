from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


DEFAULT_RETURN_KEY = "critic.monte_carlo_return"
DEFAULT_REWARD_KEY = "reward.total_step_reward"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def is_ppo_rollout_json(path: Path) -> bool:
    if path.name.startswith(".") or path.suffix.lower() != ".json":
        return False
    return path.stem.endswith("_chunks_with_mc")


def resolve_episode_json_paths(root: Path, *, recursive: bool = True) -> list[Path]:
    if root.is_file():
        return [root.resolve()]
    if not root.exists():
        raise FileNotFoundError(f"Episode JSON path not found: {root}")
    iterator = root.rglob("*.json") if recursive else root.glob("*.json")
    return sorted(path.resolve() for path in iterator if is_ppo_rollout_json(path))


def _tensor(frame: dict[str, Any], key: str, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if key not in frame:
        raise KeyError(f"Missing required frame key: {key}")
    return torch.tensor(frame[key], dtype=dtype)


def _scalar(frame: dict[str, Any], key: str) -> torch.Tensor:
    if key not in frame:
        raise KeyError(f"Missing required frame key: {key}")
    return torch.tensor(float(frame[key]), dtype=torch.float32)


def _policy_latent(frame: dict[str, Any]) -> torch.Tensor:
    if "ppo.policy_latent" in frame:
        return _tensor(frame, "ppo.policy_latent")
    return _tensor(frame, "policy_latent")


@dataclass(frozen=True)
class PPORolloutSampleMeta:
    episode_json: str
    frame_list_index: int
    frame_index: int
    garment_type: str
    garment_name: str
    success: bool


class PPORolloutDataset(Dataset):
    """One PPO training sample per recorded policy chunk."""

    def __init__(
        self,
        episode_json_paths: list[Path],
        *,
        return_key: str = DEFAULT_RETURN_KEY,
        path_weights: dict[str, float] | None = None,
    ) -> None:
        if not episode_json_paths:
            raise ValueError("episode_json_paths must not be empty")
        self._samples: list[dict[str, Any]] = []
        self.action_horizon: int | None = None
        self.action_dim: int | None = None
        self.state_dim: int | None = None
        self.latent_dim: int | None = None
        self.return_key = return_key
        self.path_weights = path_weights or {}

        progress = tqdm(
            episode_json_paths,
            total=len(episode_json_paths),
            desc="Indexing PPO rollout JSONs",
            unit="json",
            leave=False,
        )
        for episode_json_path in progress:
            sample_weight = float(self.path_weights.get(str(episode_json_path.resolve()), 1.0))
            if sample_weight <= 0:
                raise ValueError(f"Sample weight must be > 0 for {episode_json_path}, got {sample_weight}")
            episode = load_json(episode_json_path)
            frames = episode.get("frames", [])
            if not isinstance(frames, list) or not frames:
                continue
            episode_success = bool(episode.get("success", False))
            garment_type = str(episode.get("garmet_type", "unknown"))
            garment_name = str(episode.get("garment_name", "unknown"))

            for frame_list_index, frame in enumerate(frames):
                latent = _policy_latent(frame)
                base_action = _tensor(frame, "ppo.base_action")
                state = _tensor(frame, "observation.state").reshape(-1)
                delta_action = _tensor(frame, "ppo.delta_action")
                old_log_prob = _scalar(frame, "ppo.old_log_prob")
                old_value = _scalar(frame, "ppo.old_value")
                target_return = _scalar(frame, return_key)
                reward = _scalar(frame, DEFAULT_REWARD_KEY)

                if latent.ndim != 2:
                    raise ValueError(f"Expected policy latent shape (H,L), got {tuple(latent.shape)} in {episode_json_path}")
                if base_action.ndim != 2:
                    raise ValueError(f"Expected base action shape (H,A), got {tuple(base_action.shape)} in {episode_json_path}")
                if delta_action.shape != base_action.shape:
                    raise ValueError(
                        f"delta_action shape mismatch. Expected {tuple(base_action.shape)}, "
                        f"got {tuple(delta_action.shape)} in {episode_json_path}"
                    )
                if latent.shape[0] != base_action.shape[0]:
                    raise ValueError(
                        f"latent/base horizon mismatch: {tuple(latent.shape)} vs {tuple(base_action.shape)} "
                        f"in {episode_json_path}"
                    )

                action_horizon = int(base_action.shape[0])
                action_dim = int(base_action.shape[1])
                latent_dim = int(latent.shape[1])
                state_dim = int(state.numel())
                if self.action_horizon is None:
                    self.action_horizon = action_horizon
                    self.action_dim = action_dim
                    self.latent_dim = latent_dim
                    self.state_dim = state_dim
                else:
                    if (
                        action_horizon != self.action_horizon
                        or action_dim != self.action_dim
                        or latent_dim != self.latent_dim
                        or state_dim != self.state_dim
                    ):
                        raise ValueError(
                            "Inconsistent PPO rollout dimensions. Expected "
                            f"H={self.action_horizon}, A={self.action_dim}, L={self.latent_dim}, S={self.state_dim}; "
                            f"got H={action_horizon}, A={action_dim}, L={latent_dim}, S={state_dim} in {episode_json_path}"
                        )

                self._samples.append(
                    {
                        "policy_latent": latent,
                        "base_action": base_action,
                        "state": state,
                        "delta_action": delta_action,
                        "old_log_prob": old_log_prob,
                        "old_value": old_value,
                        "target_return": target_return,
                        "reward": reward,
                        "sample_weight": torch.tensor(sample_weight, dtype=torch.float32),
                        "meta": PPORolloutSampleMeta(
                            episode_json=str(episode_json_path),
                            frame_list_index=frame_list_index,
                            frame_index=int(frame.get("frame_index", frame_list_index)),
                            garment_type=garment_type,
                            garment_name=garment_name,
                            success=episode_success,
                        ),
                    }
                )
            if hasattr(progress, "set_postfix_str"):
                progress.set_postfix_str(f"samples={len(self._samples)}")

        if hasattr(progress, "close"):
            progress.close()
        if not self._samples:
            raise ValueError("No valid PPO rollout samples found.")

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._samples[index]


def collate_fn(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "policy_latent": torch.stack([item["policy_latent"] for item in items], dim=0),
        "base_action": torch.stack([item["base_action"] for item in items], dim=0),
        "state": torch.stack([item["state"] for item in items], dim=0),
        "delta_action": torch.stack([item["delta_action"] for item in items], dim=0),
        "old_log_prob": torch.stack([item["old_log_prob"] for item in items], dim=0),
        "old_value": torch.stack([item["old_value"] for item in items], dim=0),
        "target_return": torch.stack([item["target_return"] for item in items], dim=0),
        "reward": torch.stack([item["reward"] for item in items], dim=0),
        "sample_weight": torch.stack([item["sample_weight"] for item in items], dim=0),
        "meta": [item["meta"] for item in items],
    }
