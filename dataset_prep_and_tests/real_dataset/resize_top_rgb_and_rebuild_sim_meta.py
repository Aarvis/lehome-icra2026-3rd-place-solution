#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
from typing import Any
import sys

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import REAL_DATASET_WITH_IMAGES_ROOT


TARGET_HEIGHT = 480
TARGET_WIDTH = 640
STATE_DIM = 12
IMAGE_SAMPLE_COUNT = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resize top_rgb image payloads to 480x640 for a sim-style image-in-parquet dataset, "
            "rewrite parquet Hugging Face metadata, and rebuild meta files in sim layout."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REAL_DATASET_WITH_IMAGES_ROOT,
        help="Dataset root containing data/ and meta/.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 1) - 1),
        help="Number of parquet files to process in parallel.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional limit for testing.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_tasks_map(meta_root: Path) -> dict[int, str]:
    tasks_path = meta_root / "tasks.jsonl"
    task_map: dict[int, str] = {}
    if tasks_path.exists():
        for line in tasks_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            task_map[int(row["task_index"])] = str(row["task"])
    return task_map


def read_episode_task_map(meta_root: Path) -> dict[int, str]:
    episodes_path = meta_root / "episodes.jsonl"
    task_map: dict[int, str] = {}
    if episodes_path.exists():
        for line in episodes_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tasks = row.get("tasks") or []
            task_map[int(row["episode_index"])] = str(tasks[0]) if tasks else ""
    return task_map


def hf_features_metadata() -> dict[str, Any]:
    return {
        "observation.images.top_rgb": {"_type": "Image"},
        "observation.images.left_rgb": {"_type": "Image"},
        "observation.images.right_rgb": {"_type": "Image"},
        "observation.state": {
            "_type": "Sequence",
            "length": STATE_DIM,
            "feature": {"_type": "Value", "dtype": "float32"},
        },
        "actions": {
            "_type": "Sequence",
            "length": STATE_DIM,
            "feature": {"_type": "Value", "dtype": "float32"},
        },
        "timestamp": {"_type": "Value", "dtype": "float32"},
        "frame_index": {"_type": "Value", "dtype": "int64"},
        "episode_index": {"_type": "Value", "dtype": "int64"},
        "index": {"_type": "Value", "dtype": "int64"},
        "task_index": {"_type": "Value", "dtype": "int64"},
    }


def parquet_schema() -> pa.Schema:
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema(
        [
            pa.field("observation.images.top_rgb", image_type),
            pa.field("observation.images.left_rgb", image_type),
            pa.field("observation.images.right_rgb", image_type),
            pa.field("observation.state", pa.list_(pa.float32(), STATE_DIM)),
            pa.field("actions", pa.list_(pa.float32(), STATE_DIM)),
            pa.field("timestamp", pa.float32()),
            pa.field("frame_index", pa.int64()),
            pa.field("episode_index", pa.int64()),
            pa.field("index", pa.int64()),
            pa.field("task_index", pa.int64()),
        ]
    )
    metadata = {"info": {"features": hf_features_metadata()}}
    return schema.with_metadata({b"huggingface": json.dumps(metadata).encode("utf-8")})


def image_struct_array(items: list[dict[str, Any]]) -> pa.StructArray:
    return pa.StructArray.from_arrays(
        [
            pa.array([item["bytes"] for item in items], type=pa.binary()),
            pa.array([item["path"] for item in items], type=pa.string()),
        ],
        names=["bytes", "path"],
    )


def fixed_size_float32(values: np.ndarray) -> pa.FixedSizeListArray:
    flat = pa.array(values.astype(np.float32, copy=False).reshape(-1), type=pa.float32())
    return pa.FixedSizeListArray.from_arrays(flat, STATE_DIM)


def decode_rgb(image_bytes: bytes) -> np.ndarray:
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError("Failed to decode PNG image bytes")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def encode_png_from_rgb(image_rgb: np.ndarray) -> bytes:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG")
    return encoded.tobytes()


def resize_top_rgb_payload(top_item: dict[str, Any]) -> dict[str, Any]:
    image_rgb = decode_rgb(top_item["bytes"])
    resized = cv2.resize(image_rgb, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_AREA)
    return {"bytes": encode_png_from_rgb(resized), "path": top_item["path"]}


def scalar_stats(values: np.ndarray) -> dict[str, Any]:
    return {
        "min": [float(np.min(values))],
        "max": [float(np.max(values))],
        "mean": [float(np.mean(values))],
        "std": [float(np.std(values))],
        "count": [int(values.shape[0])],
    }


def vector_stats(values: np.ndarray) -> dict[str, Any]:
    return {
        "min": values.min(axis=0).astype(float).tolist(),
        "max": values.max(axis=0).astype(float).tolist(),
        "mean": values.mean(axis=0).astype(float).tolist(),
        "std": values.std(axis=0).astype(float).tolist(),
        "count": [int(values.shape[0])],
    }


def image_channel_stats(image_items: list[dict[str, Any]]) -> dict[str, Any]:
    sample_count = min(len(image_items), IMAGE_SAMPLE_COUNT)
    if sample_count == 0:
        zeros = [[[0.0]], [[0.0]], [[0.0]]]
        return {"min": zeros, "max": zeros, "mean": zeros, "std": zeros, "count": [0]}
    sample_indices = np.linspace(0, len(image_items) - 1, num=sample_count, dtype=int)
    channel_means = []
    for idx in sample_indices:
        image_rgb = decode_rgb(image_items[int(idx)]["bytes"]).astype(np.float32) / 255.0
        channel_means.append(image_rgb.mean(axis=(0, 1)))
    channel_means_arr = np.stack(channel_means, axis=0)

    def pack(values: np.ndarray) -> list[list[list[float]]]:
        return [[[float(v)]] for v in values.tolist()]

    return {
        "min": pack(channel_means_arr.min(axis=0)),
        "max": pack(channel_means_arr.max(axis=0)),
        "mean": pack(channel_means_arr.mean(axis=0)),
        "std": pack(channel_means_arr.std(axis=0)),
        "count": [int(sample_count)],
    }


def rewrite_parquet_in_place(
    parquet_path: Path,
    schema: pa.Schema,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    table = pq.read_table(parquet_path)
    rows = table.to_pylist()
    if not rows:
        raise ValueError(f"Parquet file is empty: {parquet_path}")

    top_items = [resize_top_rgb_payload(dict(row["observation.images.top_rgb"])) for row in rows]
    left_items = [dict(row["observation.images.left_rgb"]) for row in rows]
    right_items = [dict(row["observation.images.right_rgb"]) for row in rows]

    state_values = np.asarray([row["observation.state"] for row in rows], dtype=np.float32)
    action_values = np.asarray([row["actions"] for row in rows], dtype=np.float32)
    timestamp_values = np.asarray([row["timestamp"] for row in rows], dtype=np.float32)
    frame_index_values = np.asarray([row["frame_index"] for row in rows], dtype=np.int64)
    episode_index_values = np.asarray([row["episode_index"] for row in rows], dtype=np.int64)
    index_values = np.asarray([row["index"] for row in rows], dtype=np.int64)
    task_index_values = np.asarray([row["task_index"] for row in rows], dtype=np.int64)

    output_table = pa.Table.from_arrays(
        [
            image_struct_array(top_items),
            image_struct_array(left_items),
            image_struct_array(right_items),
            fixed_size_float32(state_values),
            fixed_size_float32(action_values),
            pa.array(timestamp_values.tolist(), type=pa.float32()),
            pa.array(frame_index_values.tolist(), type=pa.int64()),
            pa.array(episode_index_values.tolist(), type=pa.int64()),
            pa.array(index_values.tolist(), type=pa.int64()),
            pa.array(task_index_values.tolist(), type=pa.int64()),
        ],
        schema=schema,
    )

    tmp_path = parquet_path.with_suffix(".tmp.parquet")
    pq.write_table(output_table, tmp_path)
    os.replace(tmp_path, parquet_path)

    episode_stats = {
        "observation.images.top_rgb": image_channel_stats(top_items),
        "observation.images.left_rgb": image_channel_stats(left_items),
        "observation.images.right_rgb": image_channel_stats(right_items),
        "observation.state": vector_stats(state_values),
        "actions": vector_stats(action_values),
        "timestamp": scalar_stats(timestamp_values),
        "frame_index": scalar_stats(frame_index_values.astype(np.float64)),
        "episode_index": scalar_stats(episode_index_values.astype(np.float64)),
        "index": scalar_stats(index_values.astype(np.float64)),
        "task_index": scalar_stats(task_index_values.astype(np.float64)),
    }
    summary = {
        "episode_index": int(episode_index_values[0]),
        "task_index": int(task_index_values[0]),
        "length": int(len(rows)),
        "stats": episode_stats,
    }
    return top_items, left_items, right_items, summary


def process_one_parquet(job: dict[str, Any]) -> dict[str, Any]:
    parquet_path = Path(job["parquet_path"])
    schema = parquet_schema()
    _, _, _, summary = rewrite_parquet_in_place(parquet_path, schema)
    summary["parquet_path"] = str(parquet_path)
    return summary


def build_info_json(existing_info: dict[str, Any], total_episodes: int, total_frames: int, total_tasks: int) -> dict[str, Any]:
    return {
        "codebase_version": "v2.1",
        "robot_type": existing_info.get("robot_type", ""),
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": total_tasks,
        "total_videos": 0,
        "total_chunks": int(math.ceil(total_episodes / existing_info.get("chunks_size", 1000))),
        "chunks_size": int(existing_info.get("chunks_size", 1000)),
        "fps": existing_info.get("fps", 30),
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.top_rgb": {
                "dtype": "image",
                "shape": [TARGET_HEIGHT, TARGET_WIDTH, 3],
                "names": ["height", "width", "channel"],
            },
            "observation.images.left_rgb": {
                "dtype": "image",
                "shape": [TARGET_HEIGHT, TARGET_WIDTH, 3],
                "names": ["height", "width", "channel"],
            },
            "observation.images.right_rgb": {
                "dtype": "image",
                "shape": [TARGET_HEIGHT, TARGET_WIDTH, 3],
                "names": ["height", "width", "channel"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [STATE_DIM],
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": [STATE_DIM],
                "names": ["actions"],
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    meta_root = dataset_root / "meta"
    data_root = dataset_root / "data"
    if not meta_root.exists() or not data_root.exists():
        raise FileNotFoundError(f"Expected dataset root with data/ and meta/: {dataset_root}")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    existing_info = load_json(meta_root / "info.json")
    task_map = read_tasks_map(meta_root)
    episode_task_map = read_episode_task_map(meta_root)
    parquet_files = sorted(data_root.rglob("episode_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No episode parquet files found under {data_root}")
    if args.max_episodes is not None:
        parquet_files = parquet_files[: args.max_episodes]

    jobs = [{"parquet_path": str(path)} for path in parquet_files]
    results: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_one_parquet, job) for job in jobs]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Rewriting parquets", unit="episode"):
            results.append(future.result())

    results.sort(key=lambda item: int(item["episode_index"]))

    episodes_rows: list[dict[str, Any]] = []
    episodes_stats_rows: list[dict[str, Any]] = []
    seen_tasks: dict[int, str] = {}
    total_frames = 0

    for result in results:
        episode_index = int(result["episode_index"])
        task_index = int(result["task_index"])
        task_text = episode_task_map.get(episode_index) or task_map.get(task_index) or f"task_{task_index}"
        seen_tasks[task_index] = task_text
        episodes_rows.append(
            {
                "episode_index": episode_index,
                "tasks": [task_text],
                "length": int(result["length"]),
            }
        )
        episodes_stats_rows.append(
            {
                "episode_index": episode_index,
                "stats": result["stats"],
            }
        )
        total_frames += int(result["length"])

    tasks_rows = [{"task_index": task_index, "task": seen_tasks[task_index]} for task_index in sorted(seen_tasks)]
    info_payload = build_info_json(
        existing_info=existing_info,
        total_episodes=len(results),
        total_frames=total_frames,
        total_tasks=len(tasks_rows),
    )

    write_json(meta_root / "info.json", info_payload)
    write_jsonl(meta_root / "episodes.jsonl", episodes_rows)
    write_jsonl(meta_root / "episodes_stats.jsonl", episodes_stats_rows)
    write_jsonl(meta_root / "tasks.jsonl", tasks_rows)

    print(f"Dataset root: {dataset_root}")
    print(f"Parquets rewritten: {len(results)}")
    print(f"Frames covered: {total_frames}")
    print("Updated:")
    print(f"  - {meta_root / 'info.json'}")
    print(f"  - {meta_root / 'episodes.jsonl'}")
    print(f"  - {meta_root / 'episodes_stats.jsonl'}")
    print(f"  - {meta_root / 'tasks.jsonl'}")
    print("Parquet schema metadata rewritten to Hugging Face Image/Sequence/Value format.")


if __name__ == "__main__":
    main()
