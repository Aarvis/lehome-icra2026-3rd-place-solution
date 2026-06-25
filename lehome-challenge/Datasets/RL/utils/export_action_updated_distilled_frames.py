from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


DEFAULT_GLOB = "*.json"
ACTION_HORIZON = 10
ACTION_DIM = 12
FRAME_FIELDS = (
    "source_garment_name",
    "garmet_type",
    "garment_name",
    "prompt",
    "observation.state",
    "timestamp",
    "index",
    "episode_index",
    "frame_index",
    "task_index",
    "observation.image.top_rgb_video",
    "observation.image.right_rgb_video",
    "observation.image.left_rgb_video",
    "observation.image.top_rgb",
    "observation.image.right_rgb",
    "observation.image.left_rgb",
)
FRAME_FALLBACK_FIELDS = {"source_garment_name", "garmet_type", "garment_name", "prompt"}
FRAME_FIELD_ALIASES = {
    "observation.image.top_rgb": "observation.image.top_rgb_frame",
    "observation.image.right_rgb": "observation.image.right_rgb_frame",
    "observation.image.left_rgb": "observation.image.left_rgb_frame",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export compact episode JSONs from distilled critic output. "
            "Each output episode keeps only frames with action_updated=true and only the requested frame fields."
        )
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing distilled episode JSON files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write compact episode JSON files.")
    parser.add_argument("--glob", default=DEFAULT_GLOB, help=f"Filename glob. Default: {DEFAULT_GLOB}")
    parser.add_argument("--recursive", action="store_true", help="Scan recursively under input_dir.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output JSON files.")
    return parser.parse_args()


def resolve_episode_json_paths(input_dir: Path, pattern: str, recursive: bool) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    iterator = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    paths = sorted(path.resolve() for path in iterator if path.is_file())
    if not paths:
        raise ValueError(f"No JSON files matching '{pattern}' found in {input_dir}")
    return paths


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def extract_action_chunk(frame: dict[str, Any]) -> list[list[float]]:
    action_chunk = []
    for action_index in range(ACTION_HORIZON):
        key = f"distilled_action_horizon.action_{action_index}"
        if key not in frame:
            raise KeyError(f"Missing required frame key: {key}")
        action = np.asarray(frame[key], dtype=np.float32).reshape(-1)
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"Expected {ACTION_DIM}D action at {key}, got shape {action.shape}")
        action_chunk.append(action.tolist())
    return action_chunk


def copy_requested_frame_fields(frame: dict[str, Any], episode: dict[str, Any]) -> dict[str, Any]:
    compact_frame: dict[str, Any] = {}
    for key in FRAME_FIELDS:
        if key in frame:
            compact_frame[key] = frame[key]
            continue
        alias_key = FRAME_FIELD_ALIASES.get(key)
        if alias_key is not None and alias_key in frame:
            compact_frame[key] = frame[alias_key]
            continue
        if key in FRAME_FALLBACK_FIELDS and key in episode:
            compact_frame[key] = episode[key]
            continue
        raise KeyError(f"Missing required field '{key}' in frame and episode fallback.")
    compact_frame["action_chunk"] = extract_action_chunk(frame)
    return compact_frame


def export_episode(episode: dict[str, Any]) -> list[dict[str, Any]]:
    frames = episode.get("frames")
    if not isinstance(frames, list):
        raise ValueError("Episode JSON must contain a 'frames' list.")

    compact_frames = []
    for frame in frames:
        if not bool(frame.get("action_updated", False)):
            continue
        compact_frames.append(copy_requested_frame_fields(frame, episode))
    return compact_frames


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    episode_json_paths = resolve_episode_json_paths(input_dir, args.glob, args.recursive)

    exported_frames = 0
    for episode_json_path in tqdm(episode_json_paths, desc="Episodes", unit="episode"):
        relative_path = episode_json_path.relative_to(input_dir)
        output_path = (output_dir / relative_path).resolve()
        if output_path.exists() and not args.overwrite:
            continue

        episode = load_json(episode_json_path)
        compact_episode = export_episode(episode)
        exported_frames += len(compact_episode)
        dump_json(output_path, compact_episode)

    print(
        "Done: "
        f"episodes={len(episode_json_paths)}, "
        f"output_dir={output_dir}, "
        f"exported_frames={exported_frames}"
    )


if __name__ == "__main__":
    main()
