from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset


def _require_torchvision():
    try:
        from torchvision import transforms
        from torchvision.models import ConvNeXt_Base_Weights
        from torchvision.models import ConvNeXt_Large_Weights
        from torchvision.models import ConvNeXt_Small_Weights
        from torchvision.models import ConvNeXt_Tiny_Weights
    except ImportError as exc:
        raise ImportError(
            "torchvision is required for Critic_Model. Install torchvision in the active Python environment."
        ) from exc

    return {
        "transforms": transforms,
        "weights": {
            "convnext_tiny": ConvNeXt_Tiny_Weights,
            "convnext_small": ConvNeXt_Small_Weights,
            "convnext_base": ConvNeXt_Base_Weights,
            "convnext_large": ConvNeXt_Large_Weights,
        },
    }


def build_convnext_image_transform(backbone_name: str):
    tv = _require_torchvision()
    weights_enum = tv["weights"].get(backbone_name)
    if weights_enum is None:
        raise ValueError(f"Unsupported ConvNeXt backbone: {backbone_name}")
    return weights_enum.DEFAULT.transforms()


def _resolve_repo_root(json_path: Path) -> Path:
    return json_path.resolve().parents[2]


def _resolve_image_path(image_path: str, project_root: Path) -> Path:
    path = Path(image_path)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def _load_image(image_path: Path):
    with Image.open(image_path) as image:
        return image.convert("RGB")


def _infer_action_horizon(frame: dict) -> int:
    indices = []
    for key in frame:
        if key.startswith("action_horizon.action_"):
            indices.append(int(key.rsplit("_", 1)[-1]))
    if not indices:
        raise KeyError("No action_horizon.action_<k> fields found in frame")
    return max(indices) + 1


def flatten_action_chunk(frame: dict, action_horizon: int) -> torch.Tensor:
    action_values = []
    for offset in range(action_horizon):
        action_values.extend(frame[f"action_horizon.action_{offset}"])
    return torch.tensor(action_values, dtype=torch.float32)


@dataclass(frozen=True)
class CriticSampleMeta:
    episode_json: str
    frame_list_index: int
    frame_index: int
    top_image_path: str
    left_image_path: str
    right_image_path: str


class EpisodeFrameCriticDataset(Dataset):
    """One training sample per frame/chunk."""

    def __init__(
        self,
        episode_json_paths: list[Path],
        *,
        backbone_name: str = "convnext_tiny",
        project_root: Path | None = None,
        target_key: str = "critic.monte_carlo_return",
    ) -> None:
        if not episode_json_paths:
            raise ValueError("episode_json_paths must not be empty")

        self._transform = build_convnext_image_transform(backbone_name)
        self._target_key = target_key
        self._samples: list[dict[str, Any]] = []

        for episode_json_path in episode_json_paths:
            episode_json_path = episode_json_path.resolve()
            episode = json.loads(episode_json_path.read_text(encoding="utf-8"))
            frames = episode.get("frames", [])
            if not frames:
                continue

            resolved_project_root = project_root.resolve() if project_root else _resolve_repo_root(episode_json_path)
            action_horizon = int(episode.get("action_horizon", _infer_action_horizon(frames[0])))

            for frame_list_index, frame in enumerate(frames):
                if target_key not in frame:
                    raise KeyError(
                        f"Frame in {episode_json_path} is missing '{target_key}'. "
                        "Run the Monte Carlo critic dataset creation first."
                    )

                self._samples.append(
                    {
                        "episode_json_path": episode_json_path,
                        "frame_list_index": frame_list_index,
                        "frame_index": int(frame.get("frame_index", frame_list_index)),
                        "project_root": resolved_project_root,
                        "action_horizon": action_horizon,
                        "top_image_path": frame["observation.image.top_rgb_frame"],
                        "left_image_path": frame["observation.image.left_rgb_frame"],
                        "right_image_path": frame["observation.image.right_rgb_frame"],
                        "state": frame["observation.state"],
                        "frame": frame,
                    }
                )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._samples[index]
        project_root = sample["project_root"]
        frame = sample["frame"]

        top_image = self._transform(_load_image(_resolve_image_path(sample["top_image_path"], project_root)))
        left_image = self._transform(_load_image(_resolve_image_path(sample["left_image_path"], project_root)))
        right_image = self._transform(_load_image(_resolve_image_path(sample["right_image_path"], project_root)))

        state = torch.tensor(sample["state"], dtype=torch.float32)
        action_chunk = flatten_action_chunk(frame, sample["action_horizon"])
        target_return = torch.tensor([float(frame[self._target_key])], dtype=torch.float32)

        return {
            "top_image": top_image,
            "left_image": left_image,
            "right_image": right_image,
            "state": state,
            "action_chunk": action_chunk,
            "target_return": target_return,
            "meta": CriticSampleMeta(
                episode_json=str(sample["episode_json_path"]),
                frame_list_index=sample["frame_list_index"],
                frame_index=sample["frame_index"],
                top_image_path=sample["top_image_path"],
                left_image_path=sample["left_image_path"],
                right_image_path=sample["right_image_path"],
            ),
        }


def load_episode_frame(
    episode_json_path: Path,
    frame_index: int,
    *,
    backbone_name: str = "convnext_tiny",
    project_root: Path | None = None,
) -> dict[str, torch.Tensor]:
    episode_json_path = episode_json_path.resolve()
    episode = json.loads(episode_json_path.read_text(encoding="utf-8"))
    frames = episode["frames"]
    transform = build_convnext_image_transform(backbone_name)
    resolved_project_root = project_root.resolve() if project_root else _resolve_repo_root(episode_json_path)
    action_horizon = int(episode.get("action_horizon", _infer_action_horizon(frames[0])))

    selected_frame = None
    for frame in frames:
        if int(frame.get("frame_index", -1)) == frame_index:
            selected_frame = frame
            break
    if selected_frame is None:
        raise KeyError(f"frame_index={frame_index} not found in {episode_json_path}")

    return {
        "top_image": transform(_load_image(_resolve_image_path(selected_frame["observation.image.top_rgb_frame"], resolved_project_root))),
        "left_image": transform(_load_image(_resolve_image_path(selected_frame["observation.image.left_rgb_frame"], resolved_project_root))),
        "right_image": transform(_load_image(_resolve_image_path(selected_frame["observation.image.right_rgb_frame"], resolved_project_root))),
        "state": torch.tensor(selected_frame["observation.state"], dtype=torch.float32),
        "action_chunk": flatten_action_chunk(selected_frame, action_horizon),
    }
