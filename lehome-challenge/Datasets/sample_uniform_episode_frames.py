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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Uniformly sample a subset of whole episode JSON files from a directory tree "
            "and copy them intact to an output directory."
        )
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing episode JSON files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write sampled episode JSON files.")
    parser.add_argument("--glob", default=DEFAULT_GLOB, help=f"Filename glob. Default: {DEFAULT_GLOB}")
    parser.add_argument("--no-recursive", action="store_true", help="Disable recursive scanning.")
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=0,
        help="Number of episode JSONs to sample uniformly across the sorted file list. 0 means all episodes.",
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


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def uniform_sample_indices(total_count: int, sample_count: int) -> list[int]:
    if total_count <= 0:
        return []
    if sample_count <= 0 or sample_count >= total_count:
        return list(range(total_count))
    positions = np.linspace(0, total_count - 1, num=sample_count)
    indices = np.rint(positions).astype(int).tolist()
    deduped = []
    seen: set[int] = set()
    for index in indices:
        if index in seen:
            continue
        seen.add(index)
        deduped.append(index)
    if len(deduped) == sample_count:
        return deduped

    for index in range(total_count):
        if index in seen:
            continue
        deduped.append(index)
        seen.add(index)
        if len(deduped) == sample_count:
            break
    return deduped


def sample_episode_paths(episode_paths: list[Path], num_episodes: int) -> list[Path]:
    if num_episodes <= 0 or num_episodes >= len(episode_paths):
        return episode_paths
    indices = uniform_sample_indices(len(episode_paths), num_episodes)
    return [episode_paths[index] for index in indices]


def main() -> None:
    args = parse_args()
    if args.num_episodes < 0:
        raise ValueError("--num-episodes must be >= 0")

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    episode_paths = resolve_episode_json_paths(input_dir, args.glob, recursive=not bool(args.no_recursive))
    sampled_episode_paths = sample_episode_paths(episode_paths, int(args.num_episodes))

    for episode_json_path in tqdm(sampled_episode_paths, desc="Episodes", unit="episode"):
        relative_path = episode_json_path.relative_to(input_dir)
        output_path = (output_dir / relative_path).resolve()
        if output_path.exists() and not args.overwrite:
            continue

        episode = load_json(episode_json_path)
        dump_json(output_path, episode)

    print(
        "Done: "
        f"episodes_found={len(episode_paths)}, "
        f"episodes_sampled={len(sampled_episode_paths)}, "
        f"output_dir={output_dir}"
    )


if __name__ == "__main__":
    main()
