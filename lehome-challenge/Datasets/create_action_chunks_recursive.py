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
DEFAULT_ACTION_KEY = "action"
DEFAULT_OUTPUT_KEY = "action_chunk"
DEFAULT_ACTION_HORIZON = 10
DEFAULT_ACTION_DIM = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively create per-frame action chunks for episode JSON files. "
            "For each retained frame i, the script stores actions from i through i+H-1 as a (H, D) list."
        )
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing episode JSON files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write augmented JSON files.")
    parser.add_argument("--glob", default=DEFAULT_GLOB, help=f"Filename glob. Default: {DEFAULT_GLOB}")
    parser.add_argument("--no-recursive", action="store_true", help="Disable recursive scanning.")
    parser.add_argument(
        "--action-key",
        default=DEFAULT_ACTION_KEY,
        help=f"Frame key containing the 12D action. Default: {DEFAULT_ACTION_KEY}",
    )
    parser.add_argument(
        "--output-key",
        default=DEFAULT_OUTPUT_KEY,
        help=f"Frame key to store the chunked actions. Default: {DEFAULT_OUTPUT_KEY}",
    )
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=DEFAULT_ACTION_HORIZON,
        help=f"Number of actions per chunk. Default: {DEFAULT_ACTION_HORIZON}",
    )
    parser.add_argument(
        "--action-dim",
        type=int,
        default=DEFAULT_ACTION_DIM,
        help=f"Per-step action dimension. Default: {DEFAULT_ACTION_DIM}",
    )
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


def is_supported_episode_structure(episode: Any) -> bool:
    if isinstance(episode, list):
        return True
    if isinstance(episode, dict):
        return isinstance(episode.get("frames"), list)
    return False


def get_frames_container(episode: Any) -> tuple[list[dict[str, Any]], str]:
    if isinstance(episode, list):
        return episode, "list"
    if isinstance(episode, dict):
        frames = episode.get("frames")
        if isinstance(frames, list):
            return frames, "dict"
    raise ValueError("Unsupported episode JSON structure. Expected a list or a dict with 'frames'.")


def extract_actions(
    frames: list[dict[str, Any]],
    *,
    action_key: str,
    action_dim: int,
) -> list[np.ndarray]:
    actions = []
    for frame_index, frame in enumerate(frames):
        if action_key not in frame:
            raise KeyError(f"Frame {frame_index} missing action key '{action_key}'.")
        action = np.asarray(frame[action_key], dtype=np.float32).reshape(-1)
        if action.shape != (action_dim,):
            raise ValueError(
                f"Frame {frame_index} expected {action_dim}D action at '{action_key}', got shape {action.shape}."
            )
        actions.append(action)
    return actions


def build_chunked_frames(
    frames: list[dict[str, Any]],
    *,
    action_key: str,
    output_key: str,
    action_horizon: int,
    action_dim: int,
) -> list[dict[str, Any]]:
    if len(frames) < action_horizon:
        return []

    actions = extract_actions(frames, action_key=action_key, action_dim=action_dim)
    chunked_frames: list[dict[str, Any]] = []
    last_start_index = len(frames) - action_horizon

    for frame_index in range(last_start_index + 1):
        chunk = np.stack(actions[frame_index : frame_index + action_horizon], axis=0)
        chunked_frame = dict(frames[frame_index])
        chunked_frame[output_key] = chunk.tolist()
        chunked_frames.append(chunked_frame)
    return chunked_frames


def augment_episode(
    episode: Any,
    *,
    action_key: str,
    output_key: str,
    action_horizon: int,
    action_dim: int,
) -> tuple[Any, int, int]:
    frames, episode_type = get_frames_container(episode)
    source_num_frames = len(frames)
    chunked_frames = build_chunked_frames(
        frames,
        action_key=action_key,
        output_key=output_key,
        action_horizon=action_horizon,
        action_dim=action_dim,
    )

    if episode_type == "list":
        return chunked_frames, source_num_frames, len(chunked_frames)

    augmented_episode = dict(episode)
    augmented_episode["frames"] = chunked_frames
    augmented_episode["action_horizon"] = int(action_horizon)
    augmented_episode["action_chunk_key"] = output_key
    augmented_episode["action_chunk_source_key"] = action_key
    augmented_episode["source_num_frames"] = int(source_num_frames)
    augmented_episode["num_frames"] = int(len(chunked_frames))
    augmented_episode["dropped_tail_frames"] = int(max(source_num_frames - len(chunked_frames), 0))
    return augmented_episode, source_num_frames, len(chunked_frames)


def main() -> None:
    args = parse_args()
    if args.action_horizon <= 0:
        raise ValueError("--action-horizon must be > 0")
    if args.action_dim <= 0:
        raise ValueError("--action-dim must be > 0")

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    episode_json_paths = resolve_episode_json_paths(input_dir, args.glob, recursive=not bool(args.no_recursive))

    total_source_frames = 0
    total_output_frames = 0
    skipped_unsupported_jsons = 0
    for episode_json_path in tqdm(episode_json_paths, desc="Episodes", unit="episode"):
        relative_path = episode_json_path.relative_to(input_dir)
        output_path = (output_dir / relative_path).resolve()
        if output_path.exists() and not args.overwrite:
            continue

        episode = load_json(episode_json_path)
        if not is_supported_episode_structure(episode):
            skipped_unsupported_jsons += 1
            tqdm.write(f"Skipping unsupported JSON structure: {episode_json_path}")
            continue
        augmented_episode, source_num_frames, output_num_frames = augment_episode(
            episode,
            action_key=str(args.action_key),
            output_key=str(args.output_key),
            action_horizon=int(args.action_horizon),
            action_dim=int(args.action_dim),
        )
        total_source_frames += int(source_num_frames)
        total_output_frames += int(output_num_frames)
        dump_json(output_path, augmented_episode)

    print(
        "Done: "
        f"episodes={len(episode_json_paths)}, "
        f"source_frames={total_source_frames}, "
        f"output_frames={total_output_frames}, "
        f"dropped_tail_frames={total_source_frames - total_output_frames}, "
        f"skipped_unsupported_jsons={skipped_unsupported_jsons}, "
        f"output_dir={output_dir}"
    )


if __name__ == "__main__":
    main()
