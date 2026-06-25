#!/usr/bin/env python3
from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Any

from tqdm import tqdm


SUMMARY_JSON = "dataset_weight_summary.json"
EPISODE_GLOB = "episode_*.json"
INDENT = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add inverse-frequency dataset weights to exported episode JSON files."
    )
    parser.add_argument(
        "--parent-dir",
        type=Path,
        required=True,
        help="Directory containing one subdirectory per dataset export.",
    )
    parser.add_argument(
        "--summary-json",
        default=SUMMARY_JSON,
        help=f"Summary filename written under --parent-dir. Default: {SUMMARY_JSON}",
    )
    parser.add_argument(
        "--episode-glob",
        default=EPISODE_GLOB,
        help=f"Episode JSON glob searched recursively in each dataset. Default: {EPISODE_GLOB}",
    )
    return parser.parse_args()


def find_dataset_dirs(parent_dir: Path) -> list[Path]:
    return sorted(path for path in parent_dir.iterdir() if path.is_dir())


def find_episode_jsons(dataset_dir: Path, episode_glob: str) -> list[Path]:
    return sorted(dataset_dir.rglob(episode_glob))


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=INDENT), encoding="utf-8")


def main() -> None:
    args = parse_args()
    parent_dir = args.parent_dir.expanduser().resolve()

    if not parent_dir.exists():
        raise FileNotFoundError(f"Parent directory not found: {parent_dir}")

    dataset_dirs = find_dataset_dirs(parent_dir)
    if not dataset_dirs:
        raise RuntimeError(f"No dataset folders found in: {parent_dir}")

    dataset_stats: dict[str, dict[str, Any]] = {}
    total_rows = 0

    dataset_count_iter = tqdm(dataset_dirs, desc="Counting datasets", unit="dataset", dynamic_ncols=True)
    for dataset_dir in dataset_count_iter:
        episode_jsons = find_episode_jsons(dataset_dir, args.episode_glob)
        dataset_rows = 0
        valid_files = 0

        file_count_iter = tqdm(
            episode_jsons,
            desc=f"{dataset_dir.name} count",
            unit="json",
            leave=False,
            dynamic_ncols=True,
        )
        for json_path in file_count_iter:
            data = load_json(json_path)
            if not isinstance(data, list):
                continue
            dataset_rows += len(data)
            valid_files += 1

        if dataset_rows == 0:
            print(f"[Skip] {dataset_dir.name}: no valid episode rows found")
            continue

        dataset_stats[dataset_dir.name] = {
            "dataset_dir": dataset_dir,
            "episode_jsons": episode_jsons,
            "row_count": dataset_rows,
            "valid_episode_files": valid_files,
        }
        total_rows += dataset_rows

    if not dataset_stats:
        raise RuntimeError(f"No valid dataset rows found under: {parent_dir}")

    num_datasets = len(dataset_stats)

    for dataset_name, stats in dataset_stats.items():
        row_count = stats["row_count"]
        fraction = row_count / total_rows
        weight = total_rows / (num_datasets * row_count)
        stats["fraction"] = fraction
        stats["weight"] = weight

    dataset_update_iter = tqdm(
        sorted(dataset_stats.items()),
        desc="Updating datasets",
        unit="dataset",
        dynamic_ncols=True,
    )
    for dataset_name, stats in dataset_update_iter:
        weight = stats["weight"]
        updated_files = 0

        file_update_iter = tqdm(
            stats["episode_jsons"],
            desc=f"{dataset_name} update",
            unit="json",
            leave=False,
            dynamic_ncols=True,
        )
        for json_path in file_update_iter:
            data = load_json(json_path)
            if not isinstance(data, list):
                continue

            changed = False
            for item in data:
                if isinstance(item, dict):
                    item["weight"] = weight
                    changed = True

            if changed:
                save_json(json_path, data)
                updated_files += 1

        stats["updated_episode_files"] = updated_files

    summary = {
        "parent_dir": str(parent_dir),
        "total_rows": total_rows,
        "num_datasets": num_datasets,
        "weight_formula": "weight = total_rows / (num_datasets * dataset_rows)",
        "datasets": [],
    }

    for dataset_name in sorted(dataset_stats):
        stats = dataset_stats[dataset_name]
        summary["datasets"].append(
            {
                "dataset_name": dataset_name,
                "dataset_dir": str(stats["dataset_dir"]),
                "row_count": stats["row_count"],
                "fraction": stats["fraction"],
                "weight": stats["weight"],
                "valid_episode_files": stats["valid_episode_files"],
                "updated_episode_files": stats["updated_episode_files"],
            }
        )

    summary_path = parent_dir / args.summary_json
    save_json(summary_path, summary)

    print(f"[Done] Updated weights under: {parent_dir}")
    print(f"[Done] Summary written to: {summary_path}")
    print()
    print("Dataset fractions and weights:")
    for item in summary["datasets"]:
        print(
            f"  {item['dataset_name']}: "
            f"rows={item['row_count']}, "
            f"fraction={item['fraction']:.6f}, "
            f"weight={item['weight']:.6f}"
        )


if __name__ == "__main__":
    main()
