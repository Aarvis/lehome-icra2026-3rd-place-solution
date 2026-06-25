from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


FAILURE_GROUP_PREFIXES = (
    "top_long",
    "top_short",
    "pant_long",
    "pant_short",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize critic.monte_carlo_return statistics for success episodes and "
            "failure episode groups from a directory of *_with_mc.json files."
        )
    )
    parser.add_argument(
        "episode_json_dir",
        type=Path,
        help="Directory containing Monte Carlo episode JSONs such as *_with_mc.json.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Scan recursively under the input directory. Default is non-recursive.",
    )
    parser.add_argument(
        "--glob",
        default="*_with_mc.json",
        help="Filename glob to match. Default: *_with_mc.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Optional output JSON path. Defaults to "
            "<input_dir>/critic_monte_carlo_return_stats.json"
        ),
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


def slugify(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", value.lower())
    value = re.sub(r"_+", "_", value).strip("_")
    return value


def normalize_failure_group(source_garment_name: str) -> str:
    source_slug = slugify(source_garment_name)
    for prefix in FAILURE_GROUP_PREFIXES:
        if source_slug.startswith(prefix):
            return prefix
    return source_slug


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty values.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    position = (len(sorted_values) - 1) * (q / 100.0)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return float(sorted_values[lower_index])

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]
    weight = position - lower_index
    return float(lower_value + (upper_value - lower_value) * weight)


def compute_summary(values: list[float]) -> dict:
    if not values:
        return {
            "num_values": 0,
            "min": None,
            "mean": None,
            "median": None,
            "max": None,
            "p1": None,
            "p5": None,
            "p25": None,
            "p75": None,
            "p95": None,
            "p99": None,
            "variance": None,
            "std_dev": None,
        }

    sorted_values = sorted(float(value) for value in values)
    count = len(sorted_values)
    mean = sum(sorted_values) / count
    variance = sum((value - mean) ** 2 for value in sorted_values) / count

    return {
        "num_values": count,
        "min": float(sorted_values[0]),
        "mean": float(mean),
        "median": float(percentile(sorted_values, 50.0)),
        "max": float(sorted_values[-1]),
        "p1": float(percentile(sorted_values, 1.0)),
        "p5": float(percentile(sorted_values, 5.0)),
        "p25": float(percentile(sorted_values, 25.0)),
        "p75": float(percentile(sorted_values, 75.0)),
        "p95": float(percentile(sorted_values, 95.0)),
        "p99": float(percentile(sorted_values, 99.0)),
        "variance": float(variance),
        "std_dev": float(math.sqrt(variance)),
    }


def resolve_episode_json_paths(input_dir: Path, pattern: str, recursive: bool) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    iterator = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    episode_json_paths = sorted(path.resolve() for path in iterator if path.is_file())
    if not episode_json_paths:
        raise ValueError(f"No JSON files matching '{pattern}' found in {input_dir}")
    return episode_json_paths


def extract_mc_returns(episode: dict, episode_path: Path) -> list[float]:
    frames = episode.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"Episode JSON must contain a non-empty 'frames' list: {episode_path}")

    returns: list[float] = []
    for frame_index, frame in enumerate(frames):
        if "critic.monte_carlo_return" not in frame:
            raise KeyError(
                f"Missing 'critic.monte_carlo_return' in frame {frame_index} of {episode_path}"
            )
        returns.append(float(frame["critic.monte_carlo_return"]))
    return returns


def summarize_directory(input_dir: Path, pattern: str, recursive: bool) -> dict:
    episode_json_paths = resolve_episode_json_paths(input_dir, pattern, recursive)

    returns_by_source_group: dict[str, list[float]] = {}
    episode_counts_by_source_group: dict[str, int] = {}
    success_episode_counts_by_source_group: dict[str, int] = {}
    failure_episode_counts_by_source_group: dict[str, int] = {}

    for episode_json_path in tqdm(
        episode_json_paths,
        total=len(episode_json_paths),
        desc="Summarizing MC returns",
        unit="episode",
    ):
        episode = load_json(episode_json_path)
        if "success" not in episode:
            raise KeyError(f"Episode JSON is missing top-level 'success': {episode_json_path}")
        if "source_garment_name" not in episode:
            raise KeyError(f"Episode JSON is missing top-level 'source_garment_name': {episode_json_path}")

        mc_returns = extract_mc_returns(episode, episode_json_path)
        source_group = normalize_failure_group(str(episode["source_garment_name"]))
        returns_by_source_group.setdefault(source_group, []).extend(mc_returns)
        episode_counts_by_source_group[source_group] = episode_counts_by_source_group.get(source_group, 0) + 1

        if bool(episode["success"]):
            success_episode_counts_by_source_group[source_group] = (
                success_episode_counts_by_source_group.get(source_group, 0) + 1
            )
        else:
            failure_episode_counts_by_source_group[source_group] = (
                failure_episode_counts_by_source_group.get(source_group, 0) + 1
            )

    source_garment_type_groups = {}
    for source_group in sorted(returns_by_source_group):
        source_garment_type_groups[source_group] = {
            "episode_count": episode_counts_by_source_group.get(source_group, 0),
            "success_episode_count": success_episode_counts_by_source_group.get(source_group, 0),
            "failure_episode_count": failure_episode_counts_by_source_group.get(source_group, 0),
            "frame_count": len(returns_by_source_group[source_group]),
            "stats": compute_summary(returns_by_source_group[source_group]),
        }

    return {
        "input_dir": str(input_dir),
        "recursive": recursive,
        "glob": pattern,
        "num_episode_jsons": len(episode_json_paths),
        "source_garment_type_groups": source_garment_type_groups,
    }


def resolve_output_path(input_dir: Path, output: Path | None) -> Path:
    if output is not None:
        return output.resolve()
    return (input_dir / "critic_monte_carlo_return_stats.json").resolve()


def main() -> None:
    args = parse_args()
    input_dir = args.episode_json_dir.resolve()
    summary = summarize_directory(input_dir, args.glob, args.recursive)
    output_path = resolve_output_path(input_dir, args.output)
    dump_json(output_path, summary)
    print(output_path)


if __name__ == "__main__":
    main()
