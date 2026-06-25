from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SOURCE_REWARD_KEY = "reward.inbuilt_step_reward"
RENAMED_REWARD_KEY = "reward.post_action_applied_state"
EXTRACTED_REWARD_KEY = "reward.inbuilt_goal_step_reward"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively process recorded episode JSONs, convert reward.inbuilt_step_reward "
            "into reward.post_action_applied_state, and add "
            "reward.inbuilt_goal_step_reward as a frame-to-frame delta."
        )
    )
    parser.add_argument("input_root", type=Path, help="Root folder to search recursively for episode JSON files.")
    parser.add_argument(
        "--glob",
        type=str,
        default="episode_*.json",
        help="Filename glob used during recursive search. Default: episode_*.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Optional output directory. If omitted, files are overwritten in place. "
            "If provided, the relative directory structure is mirrored there."
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any] | list[Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def get_frames(payload: dict[str, Any] | list[Any], path: Path) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        frames = payload.get("frames")
        if not isinstance(frames, list):
            raise ValueError(f"Expected 'frames' list in {path}")
        return frames
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unsupported JSON structure in {path}")


def process_frames(frames: list[dict[str, Any]], path: Path) -> tuple[int, bool]:
    if not frames:
        raise ValueError(f"No frames found in {path}")

    if SOURCE_REWARD_KEY not in frames[0]:
        if RENAMED_REWARD_KEY in frames[0] and EXTRACTED_REWARD_KEY in frames[0]:
            return len(frames), False
        raise KeyError(f"Missing '{SOURCE_REWARD_KEY}' in first frame of {path}")

    previous_reward: float | None = None
    for index, frame in enumerate(frames):
        if SOURCE_REWARD_KEY not in frame:
            raise KeyError(f"Missing '{SOURCE_REWARD_KEY}' in frame {index} of {path}")

        current_reward = frame.pop(SOURCE_REWARD_KEY)
        if current_reward is None:
            raise ValueError(f"Reward value is null in frame {index} of {path}")

        current_reward_f = float(current_reward)
        extracted_reward = 0.0 if previous_reward is None else current_reward_f - previous_reward

        frame[RENAMED_REWARD_KEY] = current_reward_f
        frame[EXTRACTED_REWARD_KEY] = float(extracted_reward)
        previous_reward = current_reward_f

    return len(frames), True


def resolve_output_path(input_path: Path, input_root: Path, output_dir: Path | None) -> Path:
    if output_dir is None:
        return input_path
    return output_dir / input_path.relative_to(input_root)


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_dir = None if args.output_dir is None else args.output_dir.resolve()

    if not input_root.exists():
        raise FileNotFoundError(f"Input root not found: {input_root}")

    episode_jsons = sorted(path for path in input_root.rglob(args.glob) if path.is_file())
    if not episode_jsons:
        raise FileNotFoundError(f"No episode JSONs found under {input_root} with glob '{args.glob}'")

    processed_files = 0
    skipped_files = 0
    total_frames = 0

    for episode_json in episode_jsons:
        payload = load_json(episode_json)
        frames = get_frames(payload, episode_json)
        frame_count, changed = process_frames(frames, episode_json)
        target_path = resolve_output_path(episode_json, input_root, output_dir)
        dump_json(target_path, payload)

        total_frames += frame_count
        if changed:
            processed_files += 1
            print(f"[OK] {episode_json} -> {target_path}")
        else:
            skipped_files += 1
            print(f"[Skip] Already processed: {episode_json}")

    print(
        f"Done. files_processed={processed_files}, files_skipped={skipped_files}, "
        f"total_frames={total_frames}"
    )


if __name__ == "__main__":
    main()
