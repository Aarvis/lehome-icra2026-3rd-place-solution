from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


DEFAULT_INPUT_DIR = Path(__file__).resolve().parent / "all_garment_type_exports"
DEFAULT_GLOB = "*.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively count frames across episode JSONs inside all_garment_type_exports "
            "and print per-garment and global totals."
        )
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory to scan. Default: {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument("--glob", default=DEFAULT_GLOB, help=f"Filename glob. Default: {DEFAULT_GLOB}")
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Disable recursive scanning. By default the script scans recursively.",
    )
    return parser.parse_args()


def resolve_json_paths(input_dir: Path, pattern: str, recursive: bool) -> list[Path]:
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


def count_frames(obj: Any) -> int:
    if isinstance(obj, list):
        return len(obj)
    if isinstance(obj, dict):
        frames = obj.get("frames")
        if isinstance(frames, list):
            return len(frames)
    raise ValueError("Unsupported episode JSON structure. Expected a list or a dict with 'frames'.")


def is_supported_episode_json(obj: Any) -> bool:
    if isinstance(obj, list):
        return True
    if isinstance(obj, dict):
        return isinstance(obj.get("frames"), list)
    return False


def get_first_frame(obj: Any) -> dict[str, Any] | None:
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return obj[0]
    if isinstance(obj, dict):
        frames = obj.get("frames")
        if isinstance(frames, list) and frames and isinstance(frames[0], dict):
            return frames[0]
    return None


def garment_type_for_json(input_dir: Path, episode_json_path: Path, obj: Any) -> str:
    first_frame = get_first_frame(obj)
    if first_frame is not None:
        for key in ("garment_type", "garmet_type", "dataset_name"):
            value = first_frame.get(key)
            if isinstance(value, str) and value:
                return value

    relative_parts = episode_json_path.relative_to(input_dir).parts
    if not relative_parts:
        return "<root>"
    if len(relative_parts) >= 4 and relative_parts[2] == "json":
        return relative_parts[0]
    return episode_json_path.parent.parent.parent.name if len(episode_json_path.parents) >= 4 else relative_parts[0]


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    json_paths = resolve_json_paths(input_dir, args.glob, recursive=not bool(args.no_recursive))

    total_frames = 0
    garment_episode_counts: dict[str, int] = {}
    garment_frame_counts: dict[str, int] = {}
    skipped_unsupported_jsons = 0

    for json_path in tqdm(json_paths, desc="Episode JSONs", unit="json"):
        obj = load_json(json_path)
        if not is_supported_episode_json(obj):
            skipped_unsupported_jsons += 1
            continue
        frame_count = count_frames(obj)
        garment_type = garment_type_for_json(input_dir, json_path, obj)

        total_frames += frame_count
        garment_episode_counts[garment_type] = garment_episode_counts.get(garment_type, 0) + 1
        garment_frame_counts[garment_type] = garment_frame_counts.get(garment_type, 0) + frame_count

    print(f"Input dir: {input_dir}")
    print(f"Episode JSON files: {len(json_paths)}")
    print(f"Skipped unsupported JSON files: {skipped_unsupported_jsons}")
    print(f"Total frames: {total_frames}")
    print("Per garment type:")
    for garment_type in sorted(garment_frame_counts):
        print(
            f"  {garment_type}: episodes={garment_episode_counts[garment_type]}, "
            f"frames={garment_frame_counts[garment_type]}"
        )


if __name__ == "__main__":
    main()
