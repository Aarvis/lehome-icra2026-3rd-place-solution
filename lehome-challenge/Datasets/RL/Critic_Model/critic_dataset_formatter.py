from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


IMAGE_KEYS = (
    "observation.image.top_rgb_frame",
    "observation.image.right_rgb_frame",
    "observation.image.left_rgb_frame",
)
STATE_KEY = "observation.state"
TARGET_KEY = "critic.monte_carlo_return"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively scan for *_with_mc.json files, validate critic-training fields, "
            "rewrite frame image paths to absolute paths, and copy valid JSONs into a single "
            "critic-train dataset folder."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Root directory to scan recursively for *_with_mc.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Single output folder that will contain the formatted critic-train JSON files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite formatted JSON files if they already exist in the output directory.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def find_mc_jsons(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.rglob("*_with_mc.json") if path.is_file())


def resolve_frame_image_path(episode_json_path: Path, image_path: str) -> Path:
    path = Path(image_path)
    if path.is_absolute():
        return path.resolve()
    return (episode_json_path.parent / path).resolve()


def infer_action_horizon(frame: dict) -> int:
    offsets = []
    for key in frame:
        if key.startswith("action_horizon.action_"):
            offsets.append(int(key.rsplit("_", 1)[-1]))
    if not offsets:
        raise KeyError("No action_horizon.action_<k> fields found")
    return max(offsets) + 1


def validate_and_rewrite_episode(episode: dict, episode_json_path: Path) -> dict:
    frames = episode.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Episode JSON must contain a non-empty 'frames' list")

    action_horizon = int(episode.get("action_horizon", infer_action_horizon(frames[0])))
    formatted_episode = copy.deepcopy(episode)
    formatted_frames = formatted_episode["frames"]

    for frame_position, frame in enumerate(formatted_frames):
        if STATE_KEY not in frame:
            raise KeyError(f"Missing {STATE_KEY} at frame position {frame_position}")
        state = frame[STATE_KEY]
        if not isinstance(state, list) or len(state) != 12:
            raise ValueError(f"{STATE_KEY} must have length 12 at frame position {frame_position}")

        if TARGET_KEY not in frame:
            raise KeyError(f"Missing {TARGET_KEY} at frame position {frame_position}")
        float(frame[TARGET_KEY])

        for offset in range(action_horizon):
            action_key = f"action_horizon.action_{offset}"
            if action_key not in frame:
                raise KeyError(f"Missing {action_key} at frame position {frame_position}")
            action = frame[action_key]
            if not isinstance(action, list) or len(action) != 12:
                raise ValueError(f"{action_key} must have length 12 at frame position {frame_position}")

        for image_key in IMAGE_KEYS:
            if image_key not in frame:
                raise KeyError(f"Missing {image_key} at frame position {frame_position}")
            resolved_path = resolve_frame_image_path(episode_json_path, str(frame[image_key]))
            if not resolved_path.exists():
                raise FileNotFoundError(f"Image not found for {image_key} at frame position {frame_position}: {resolved_path}")
            frame[image_key] = str(resolved_path)

    formatted_episode["critic_dataset_formatter.source_episode_json"] = str(episode_json_path.resolve())
    formatted_episode["critic_dataset_formatter.image_paths"] = "absolute"
    formatted_episode["critic_dataset_formatter.num_frames"] = len(formatted_frames)
    return formatted_episode


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def build_output_path(output_dir: Path, input_dir: Path, episode_json_path: Path) -> Path:
    relative_path = episode_json_path.resolve().relative_to(input_dir.resolve())
    digest = hashlib.sha1(str(relative_path).encode("utf-8")).hexdigest()[:10]
    output_name = f"{sanitize_name(episode_json_path.stem)}__{digest}.json"
    return output_dir / output_name


def write_manifest(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)
        handle.write("\n")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    episode_json_paths = find_mc_jsons(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped_existing = 0
    failed = 0
    manifest_records: list[dict] = []
    failures: list[dict] = []

    progress = tqdm(episode_json_paths, desc="Formatting critic dataset", unit="json")
    for episode_json_path in progress:
        progress.set_postfix_str(episode_json_path.parent.name)
        output_path = build_output_path(output_dir, input_dir, episode_json_path)
        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            manifest_records.append(
                {
                    "source_episode_json": str(episode_json_path.resolve()),
                    "formatted_episode_json": str(output_path),
                    "status": "skipped_existing",
                }
            )
            continue

        try:
            episode = load_json(episode_json_path)
            formatted_episode = validate_and_rewrite_episode(episode, episode_json_path)
            dump_json(output_path, formatted_episode)
            manifest_records.append(
                {
                    "source_episode_json": str(episode_json_path.resolve()),
                    "formatted_episode_json": str(output_path),
                    "status": "written",
                }
            )
            written += 1
        except Exception as exc:
            failed += 1
            failure_record = {
                "source_episode_json": str(episode_json_path.resolve()),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            failures.append(failure_record)
            tqdm.write(f"[ERROR] {episode_json_path}")
            tqdm.write(f"        {type(exc).__name__}: {exc}")

    manifest_path = output_dir / "critic_dataset_manifest.json"
    write_manifest(manifest_path, manifest_records)

    if failures:
        failure_log_path = output_dir / "critic_dataset_formatter_failures.json"
        write_manifest(failure_log_path, failures)

    print(f"episode_jsons_found={len(episode_json_paths)}")
    print(f"episode_jsons_written={written}")
    print(f"episode_jsons_skipped_existing={skipped_existing}")
    print(f"episode_jsons_failed={failed}")
    print(f"manifest={manifest_path}")
    if failures:
        print(f"failure_log={output_dir / 'critic_dataset_formatter_failures.json'}")


if __name__ == "__main__":
    main()
