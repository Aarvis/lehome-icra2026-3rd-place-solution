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


DEFAULT_TARGET_KEY = "critic.monte_carlo_return"
STATE_KEY_16D = "observation_16D_post_IT.state"
STATE_KEY_12D = "observation.state"
ACTION_PREFIX_16D = "action_16D_pre_OT_horizon.action_"
ACTION_PREFIX_12D = "action_horizon.action_"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def infer_action_horizon(frame: dict[str, Any]) -> int:
    indices: list[int] = []
    for key in frame:
        if key.startswith(ACTION_PREFIX_16D):
            indices.append(int(key.rsplit("_", 1)[-1]))
        elif key.startswith(ACTION_PREFIX_12D):
            indices.append(int(key.rsplit("_", 1)[-1]))
    if not indices:
        raise KeyError(
            "No action horizon fields found in frame. "
            f"Expected keys like {ACTION_PREFIX_16D}<k> or {ACTION_PREFIX_12D}<k>."
        )
    return max(indices) + 1


def resolve_action_prefix(frame: dict[str, Any]) -> str:
    if any(key.startswith(ACTION_PREFIX_16D) for key in frame):
        return ACTION_PREFIX_16D
    if any(key.startswith(ACTION_PREFIX_12D) for key in frame):
        return ACTION_PREFIX_12D
    raise KeyError(
        "Missing action chunk fields. "
        f"Expected keys like {ACTION_PREFIX_16D}<k> or {ACTION_PREFIX_12D}<k>."
    )


def flatten_action_chunk(frame: dict[str, Any], action_horizon: int, action_prefix: str) -> torch.Tensor:
    values: list[float] = []
    for offset in range(action_horizon):
        key = f"{action_prefix}{offset}"
        if key not in frame:
            raise KeyError(f"Missing required action chunk key: {key}")
        values.extend(float(x) for x in frame[key])
    return torch.tensor(values, dtype=torch.float32)


def action_chunk_tensor(frame: dict[str, Any], action_horizon: int, action_prefix: str) -> torch.Tensor:
    rows = []
    for offset in range(action_horizon):
        key = f"{action_prefix}{offset}"
        if key not in frame:
            raise KeyError(f"Missing required action chunk key: {key}")
        rows.append(torch.tensor(frame[key], dtype=torch.float32))
    return torch.stack(rows, dim=0)


def policy_latent_tensor(frame: dict[str, Any], action_horizon: int) -> torch.Tensor:
    if "policy_latent" not in frame:
        raise KeyError("Missing required frame key: policy_latent")
    latent = torch.tensor(frame["policy_latent"], dtype=torch.float32)
    if latent.ndim != 2:
        raise ValueError(f"Expected policy_latent shape (H,L), got {tuple(latent.shape)}")
    if latent.shape[0] != action_horizon:
        raise ValueError(
            f"policy_latent horizon mismatch. Expected {action_horizon}, got {latent.shape[0]}"
        )
    return latent


def resolve_state_key(frame: dict[str, Any]) -> str:
    if STATE_KEY_16D in frame:
        return STATE_KEY_16D
    if STATE_KEY_12D in frame:
        return STATE_KEY_12D
    raise KeyError(
        "Missing required state key. "
        f"Expected '{STATE_KEY_16D}' or '{STATE_KEY_12D}'."
    )


def state_tensor(frame: dict[str, Any], state_key: str) -> torch.Tensor:
    state = torch.tensor(frame[state_key], dtype=torch.float32)
    if state.ndim != 1:
        state = state.reshape(-1)
    return state


def extract_frame_tensors(
    frame: dict[str, Any],
    *,
    action_horizon: int,
    target_key: str | None = DEFAULT_TARGET_KEY,
) -> dict[str, torch.Tensor]:
    action_prefix = resolve_action_prefix(frame)
    state_key = resolve_state_key(frame)
    sample = {
        "policy_latent": policy_latent_tensor(frame, action_horizon),
        "state": state_tensor(frame, state_key),
        "action_chunk": action_chunk_tensor(frame, action_horizon, action_prefix),
        "action_chunk_flat": flatten_action_chunk(frame, action_horizon, action_prefix),
    }
    if target_key is not None:
        if target_key not in frame:
            raise KeyError(f"Missing required target key: {target_key}")
        sample["target_return"] = torch.tensor([float(frame[target_key])], dtype=torch.float32)
    return sample


@dataclass(frozen=True)
class CriticSampleMeta:
    episode_json: str
    frame_list_index: int
    frame_index: int


class OnlineRLCriticDataset(Dataset):
    """One training sample per chunk frame in OnlineRL chunk episode JSON files."""

    def __init__(
        self,
        episode_json_paths: list[Path],
        *,
        target_key: str = DEFAULT_TARGET_KEY,
        require_target: bool = True,
    ) -> None:
        if not episode_json_paths:
            raise ValueError("episode_json_paths must not be empty")

        self._samples: list[dict[str, Any]] = []
        self.action_horizon: int | None = None
        self.action_dim: int | None = None
        self.state_dim: int | None = None
        self.latent_dim: int | None = None
        self.state_key: str | None = None
        self.action_prefix: str | None = None

        progress = tqdm(
            episode_json_paths,
            total=len(episode_json_paths),
            desc="Indexing critic JSONs",
            unit="json",
            leave=False,
        )
        for episode_json_path in progress:
            episode_json_path = episode_json_path.resolve()
            episode = load_json(episode_json_path)
            frames = episode.get("frames", [])
            if not frames:
                continue

            action_horizon = int(episode.get("action_horizon", infer_action_horizon(frames[0])))
            for frame_list_index, frame in enumerate(frames):
                if "policy_latent" not in frame:
                    continue
                if require_target and target_key not in frame:
                    raise KeyError(
                        f"Frame in {episode_json_path} is missing '{target_key}'. "
                        "Run the Monte Carlo return creation step first."
                    )

                tensors = extract_frame_tensors(
                    frame,
                    action_horizon=action_horizon,
                    target_key=target_key if require_target else None,
                )

                state_dim = int(tensors["state"].numel())
                action_dim = int(tensors["action_chunk"].shape[-1])
                latent_dim = int(tensors["policy_latent"].shape[-1])

                if self.action_horizon is None:
                    self.action_horizon = action_horizon
                    self.action_dim = action_dim
                    self.state_dim = state_dim
                    self.latent_dim = latent_dim
                    self.state_key = resolve_state_key(frame)
                    self.action_prefix = resolve_action_prefix(frame)
                else:
                    if action_horizon != self.action_horizon:
                        raise ValueError(
                            f"Inconsistent action_horizon across dataset. "
                            f"Expected {self.action_horizon}, got {action_horizon} in {episode_json_path}"
                        )
                    if action_dim != self.action_dim:
                        raise ValueError(
                            f"Inconsistent action_dim across dataset. "
                            f"Expected {self.action_dim}, got {action_dim} in {episode_json_path}"
                        )
                    if state_dim != self.state_dim:
                        raise ValueError(
                            f"Inconsistent state_dim across dataset. "
                            f"Expected {self.state_dim}, got {state_dim} in {episode_json_path}"
                        )
                    if latent_dim != self.latent_dim:
                        raise ValueError(
                            f"Inconsistent latent_dim across dataset. "
                            f"Expected {self.latent_dim}, got {latent_dim} in {episode_json_path}"
                        )
                    state_key = resolve_state_key(frame)
                    action_prefix = resolve_action_prefix(frame)
                    if state_key != self.state_key:
                        raise ValueError(
                            f"Inconsistent state representation across dataset. "
                            f"Expected {self.state_key}, got {state_key} in {episode_json_path}"
                        )
                    if action_prefix != self.action_prefix:
                        raise ValueError(
                            f"Inconsistent action representation across dataset. "
                            f"Expected prefix {self.action_prefix}, got {action_prefix} in {episode_json_path}"
                        )

                self._samples.append(
                    {
                        "episode_json_path": episode_json_path,
                        "frame_list_index": frame_list_index,
                        "frame_index": int(frame.get("frame_index", frame_list_index)),
                        "policy_latent": tensors["policy_latent"],
                        "state": tensors["state"],
                        "action_chunk": tensors["action_chunk"],
                        "action_chunk_flat": tensors["action_chunk_flat"],
                        "target_return": tensors.get("target_return"),
                    }
                )
            if hasattr(progress, "set_postfix_str"):
                progress.set_postfix_str(
                    f"frames={len(frames)} samples={len(self._samples)}"
                )

        if hasattr(progress, "close"):
            progress.close()

        if not self._samples:
            raise ValueError("No valid OnlineRL critic samples found in the provided JSONs")

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._samples[index]
        payload = {
            "policy_latent": sample["policy_latent"],
            "state": sample["state"],
            "action_chunk": sample["action_chunk"],
            "action_chunk_flat": sample["action_chunk_flat"],
            "meta": CriticSampleMeta(
                episode_json=str(sample["episode_json_path"]),
                frame_list_index=sample["frame_list_index"],
                frame_index=sample["frame_index"],
            ),
        }
        if sample["target_return"] is not None:
            payload["target_return"] = sample["target_return"]
        return payload


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {
        "policy_latent": torch.stack([item["policy_latent"] for item in batch]),
        "state": torch.stack([item["state"] for item in batch]),
        "action_chunk": torch.stack([item["action_chunk"] for item in batch]),
        "action_chunk_flat": torch.stack([item["action_chunk_flat"] for item in batch]),
        "meta": [item["meta"] for item in batch],
    }
    if "target_return" in batch[0]:
        payload["target_return"] = torch.stack([item["target_return"] for item in batch])
    return payload


def resolve_episode_json_paths(input_dir: Path, *, recursive: bool = True) -> list[Path]:
    input_dir = input_dir.resolve()
    if not input_dir.exists():
        raise FileNotFoundError(f"Episode JSON directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Episode JSON path is not a directory: {input_dir}")

    iterator = input_dir.rglob("*.json") if recursive else input_dir.glob("*.json")
    paths = sorted(path.resolve() for path in iterator if path.is_file())
    if not paths:
        raise ValueError(f"No JSON files found in {input_dir}")
    return paths
