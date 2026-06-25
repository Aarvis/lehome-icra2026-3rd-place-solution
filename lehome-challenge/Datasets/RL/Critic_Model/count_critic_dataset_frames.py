from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


EXCLUDED_NAMES = {
    "critic_dataset_manifest.json",
    "critic_dataset_formatter_failures.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count total frames across critic dataset JSON files in one folder."
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Directory produced by critic_dataset_formatter.py. Scanned non-recursively.",
    )
    parser.add_argument(
        "--per-file",
        action="store_true",
        help="Also print frame count for each JSON file.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def find_dataset_jsons(dataset_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in dataset_dir.glob("*.json")
        if path.is_file() and path.name not in EXCLUDED_NAMES
    )


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset_dir}")

    json_paths = find_dataset_jsons(dataset_dir)
    if not json_paths:
        raise ValueError(f"No critic dataset JSON files found in {dataset_dir}")

    total_frames = 0
    per_file_counts: list[tuple[str, int]] = []

    progress = tqdm(json_paths, desc="Counting critic dataset frames", unit="json")
    for json_path in progress:
        progress.set_postfix_str(json_path.name)
        episode = load_json(json_path)
        frames = episode.get("frames")
        if not isinstance(frames, list):
            raise ValueError(f"JSON is missing a valid 'frames' list: {json_path}")
        frame_count = len(frames)
        total_frames += frame_count
        per_file_counts.append((json_path.name, frame_count))

    print(f"dataset_dir={dataset_dir}")
    print(f"episode_json_count={len(json_paths)}")
    print(f"total_frame_count={total_frames}")

    if args.per_file:
        for json_name, frame_count in per_file_counts:
            print(f"{json_name}: {frame_count}")


if __name__ == "__main__":
    main()
