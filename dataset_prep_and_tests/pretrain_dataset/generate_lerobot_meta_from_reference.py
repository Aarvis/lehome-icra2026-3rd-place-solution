from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import PRETRAIN_DATASET_ROOT, PRETRAIN_DATASET_SOURCE_ROOT


def _load_reference_info(reference_root: Path) -> tuple[dict, dict, str]:
    meta_dir = reference_root / "meta"
    info = json.loads((meta_dir / "info.json").read_text())
    task_record = json.loads((meta_dir / "tasks.jsonl").read_text().splitlines()[0])
    episode_stats_record = json.loads((meta_dir / "episodes_stats.jsonl").read_text().splitlines()[0])
    image_stats = episode_stats_record["stats"]["observation.images.top_rgb"]
    return info, image_stats, task_record["task"]


def _episode_index_from_path(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def _compute_vector_stats(values: np.ndarray) -> dict:
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [int(values.shape[0])],
    }


def _compute_scalar_stats(values: np.ndarray) -> dict:
    return {
        "min": [values.min().item()],
        "max": [values.max().item()],
        "mean": [values.mean().item()],
        "std": [values.std().item()],
        "count": [int(values.shape[0])],
    }


def _compute_episode_stats(parquet_path: Path, image_stats_template: dict) -> tuple[int, dict]:
    table = pq.read_table(
        parquet_path,
        columns=[
            "observation.state",
            "actions",
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        ],
    )
    num_rows = table.num_rows
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
    timestamp = table["timestamp"].to_numpy(zero_copy_only=False)
    frame_index = table["frame_index"].to_numpy(zero_copy_only=False)
    episode_index = table["episode_index"].to_numpy(zero_copy_only=False)
    index = table["index"].to_numpy(zero_copy_only=False)
    task_index = table["task_index"].to_numpy(zero_copy_only=False)

    stats = {
        "observation.images.top_rgb": image_stats_template,
        "observation.state": _compute_vector_stats(state),
        "actions": _compute_vector_stats(actions),
        "timestamp": _compute_scalar_stats(timestamp),
        "frame_index": _compute_scalar_stats(frame_index),
        "episode_index": _compute_scalar_stats(episode_index),
        "index": _compute_scalar_stats(index),
        "task_index": _compute_scalar_stats(task_index),
    }
    return num_rows, stats


def _make_info(reference_info: dict, total_episodes: int, total_frames: int, total_chunks: int) -> dict:
    info = dict(reference_info)
    info["total_episodes"] = total_episodes
    info["total_frames"] = total_frames
    info["total_chunks"] = total_chunks
    info["splits"] = {"train": f"0:{total_episodes}"}
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate missing LeRobot v2.1 meta files for a pretrain dataset.")
    parser.add_argument(
        "--target-root",
        default=str(PRETRAIN_DATASET_ROOT),
        help="Dataset root that contains data/ and is missing meta/.",
    )
    parser.add_argument(
        "--reference-root",
        default=str(PRETRAIN_DATASET_SOURCE_ROOT),
        help="Reference LeRobot dataset root that already contains meta/.",
    )
    args = parser.parse_args()

    target_root = Path(args.target_root)
    reference_root = Path(args.reference_root)
    target_data_root = target_root / "data"
    meta_root = target_root / "meta"
    meta_root.mkdir(parents=True, exist_ok=True)

    reference_info, image_stats_template, task_name = _load_reference_info(reference_root)
    parquet_files = sorted(target_data_root.rglob("episode_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No episode parquet files found under {target_data_root}")

    total_frames = 0
    total_chunks = len({path.parent.name for path in parquet_files})

    episodes_path = meta_root / "episodes.jsonl"
    episodes_stats_path = meta_root / "episodes_stats.jsonl"
    tasks_path = meta_root / "tasks.jsonl"
    info_path = meta_root / "info.json"

    with episodes_path.open("w", encoding="utf-8") as episodes_f, episodes_stats_path.open(
        "w", encoding="utf-8"
    ) as episodes_stats_f:
        for i, parquet_path in enumerate(parquet_files, start=1):
            episode_index = _episode_index_from_path(parquet_path)
            length, stats = _compute_episode_stats(parquet_path, image_stats_template)
            total_frames += length

            episodes_record = {
                "episode_index": episode_index,
                "tasks": [task_name],
                "length": length,
            }
            episodes_f.write(json.dumps(episodes_record) + "\n")

            episode_stats_record = {
                "episode_index": episode_index,
                "stats": stats,
            }
            episodes_stats_f.write(json.dumps(episode_stats_record) + "\n")

            if i % 100 == 0 or i == len(parquet_files):
                print(f"processed {i}/{len(parquet_files)} episodes")

    tasks_path.write_text(json.dumps({"task_index": 0, "task": task_name}) + "\n", encoding="utf-8")
    info = _make_info(reference_info, len(parquet_files), total_frames, total_chunks)
    info_path.write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")

    print(f"wrote {info_path}")
    print(f"wrote {episodes_path}")
    print(f"wrote {episodes_stats_path}")
    print(f"wrote {tasks_path}")
    print(f"total_episodes={len(parquet_files)} total_frames={total_frames} total_chunks={total_chunks}")


if __name__ == "__main__":
    main()
