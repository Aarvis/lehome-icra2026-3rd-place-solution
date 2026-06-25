#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import REAL_DATASET_ROOT, REAL_DATASET_WITH_IMAGES_ROOT


@dataclass(frozen=True)
class CameraSpec:
    output_key: str
    legacy_key: str


CAMERAS = (
    CameraSpec("observation.images.top_rgb", "observation.images.right_front"),
    CameraSpec("observation.images.left_rgb", "observation.images.left_wrist"),
    CameraSpec("observation.images.right_rgb", "observation.images.right_wrist"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a real LeRobot video-backed dataset into a sim-style parquet-image dataset "
            "with embedded PNG image columns."
        )
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        default=REAL_DATASET_ROOT,
        help="Source real dataset root.",
    )
    parser.add_argument(
        "--dst-root",
        type=Path,
        default=REAL_DATASET_WITH_IMAGES_ROOT,
        help="Destination dataset root. Written separately from the source dataset.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional cap for partial conversion/testing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove the destination directory first if it already exists.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 1) - 1),
        help="Number of episodes to process in parallel.",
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


def resolve_real_dataset_root(root: Path) -> Path:
    root = root.resolve()
    if (root / "data").exists() and (root / "meta").exists():
        return root
    candidates = [
        child
        for child in root.iterdir()
        if child.is_dir() and (child / "data").exists() and (child / "meta").exists()
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"Could not resolve dataset root from: {root}")


def load_episode_metadata(root: Path) -> pd.DataFrame:
    meta_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not meta_files:
        raise FileNotFoundError(f"No episode metadata parquet files found under {root / 'meta' / 'episodes'}")
    frames = [pd.read_parquet(path) for path in meta_files]
    meta = pd.concat(frames, ignore_index=True)
    meta = meta.sort_values("episode_index").reset_index(drop=True)
    return meta


def output_video_key(meta_row: pd.Series | dict[str, Any], camera: CameraSpec) -> str:
    preferred = f"videos/{camera.output_key}/chunk_index"
    if preferred in meta_row:
        return camera.output_key
    return camera.legacy_key


def source_video_path(root: Path, meta_row: pd.Series | dict[str, Any], camera: CameraSpec) -> Path:
    meta_key = output_video_key(meta_row, camera)
    chunk_index = int(meta_row[f"videos/{meta_key}/chunk_index"])
    file_index = int(meta_row[f"videos/{meta_key}/file_index"])
    candidates = [
        root / "videos" / camera.output_key / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.mp4",
        root / "videos" / camera.legacy_key / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.mp4",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find video for {camera.output_key}. Checked: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def source_start_frame(meta_row: pd.Series | dict[str, Any], camera: CameraSpec, fps: float) -> int:
    meta_key = output_video_key(meta_row, camera)
    start_ts = float(meta_row[f"videos/{meta_key}/from_timestamp"])
    return int(round(start_ts * fps))


def encode_episode_images(video_path: Path, start_frame: int, num_frames: int) -> list[dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        images: list[dict[str, Any]] = []
        for i in range(num_frames):
            ok, frame_bgr = cap.read()
            if not ok:
                raise RuntimeError(
                    f"Failed reading frame {start_frame + i} from {video_path} "
                    f"while extracting {num_frames} frames"
                )
            ok, encoded = cv2.imencode(".png", frame_bgr)
            if not ok:
                raise RuntimeError(f"Failed to PNG-encode frame {start_frame + i} from {video_path}")
            images.append({"bytes": encoded.tobytes(), "path": f"frame_{i:06d}.png"})
        return images
    finally:
        cap.release()


def image_struct_array(images: list[dict[str, Any]]) -> pa.StructArray:
    return pa.StructArray.from_arrays(
        [
            pa.array([item["bytes"] for item in images], type=pa.binary()),
            pa.array([item["path"] for item in images], type=pa.string()),
        ],
        names=["bytes", "path"],
    )


def fixed_size_float32(values: np.ndarray, size: int) -> pa.FixedSizeListArray:
    flat = pa.array(values.astype(np.float32, copy=False).reshape(-1), type=pa.float32())
    return pa.FixedSizeListArray.from_arrays(flat, size)


def normalize_task_name(value: Any) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        return str(value.reshape(-1)[0])
    if isinstance(value, (list, tuple)):
        if not value:
            return ""
        return str(value[0])
    return str(value)


def build_schema(info_features: dict[str, Any]) -> pa.Schema:
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema(
        [
            pa.field("observation.images.top_rgb", image_type),
            pa.field("observation.images.left_rgb", image_type),
            pa.field("observation.images.right_rgb", image_type),
            pa.field("observation.state", pa.list_(pa.float32(), 12)),
            pa.field("actions", pa.list_(pa.float32(), 12)),
            pa.field("timestamp", pa.float32()),
            pa.field("frame_index", pa.int64()),
            pa.field("episode_index", pa.int64()),
            pa.field("index", pa.int64()),
            pa.field("task_index", pa.int64()),
        ]
    )
    hf_metadata = {
        "info": {
            "features": info_features,
        }
    }
    return schema.with_metadata({b"huggingface": json.dumps(hf_metadata).encode("utf-8")})


def write_episode_parquet(
    output_path: Path,
    episode_df: pd.DataFrame,
    top_images: list[dict[str, Any]],
    left_images: list[dict[str, Any]],
    right_images: list[dict[str, Any]],
    schema: pa.Schema,
) -> None:
    table = pa.Table.from_arrays(
        [
            image_struct_array(top_images),
            image_struct_array(left_images),
            image_struct_array(right_images),
            fixed_size_float32(np.stack(episode_df["observation.state"].to_list()), 12),
            fixed_size_float32(np.stack(episode_df["actions"].to_list()), 12),
            pa.array(episode_df["timestamp"].astype(np.float32).to_list(), type=pa.float32()),
            pa.array(episode_df["frame_index"].astype(np.int64).to_list(), type=pa.int64()),
            pa.array(episode_df["episode_index"].astype(np.int64).to_list(), type=pa.int64()),
            pa.array(episode_df["index"].astype(np.int64).to_list(), type=pa.int64()),
            pa.array(episode_df["task_index"].astype(np.int64).to_list(), type=pa.int64()),
        ],
        schema=schema,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path)


def make_output_info(
    src_info: dict[str, Any], total_episodes: int, total_frames: int, total_tasks: int
) -> dict[str, Any]:
    features = {
        "observation.images.top_rgb": {
            "dtype": "image",
            "shape": src_info["features"]["observation.images.top_rgb"]["shape"],
            "names": ["height", "width", "channel"],
        },
        "observation.images.left_rgb": {
            "dtype": "image",
            "shape": src_info["features"]["observation.images.left_rgb"]["shape"],
            "names": ["height", "width", "channel"],
        },
        "observation.images.right_rgb": {
            "dtype": "image",
            "shape": src_info["features"]["observation.images.right_rgb"]["shape"],
            "names": ["height", "width", "channel"],
        },
        "observation.state": src_info["features"]["observation.state"],
        "actions": src_info["features"]["actions"],
        "timestamp": {
            "dtype": "float32",
            "shape": [1],
            "names": None,
        },
        "frame_index": {
            "dtype": "int64",
            "shape": [1],
            "names": None,
        },
        "episode_index": {
            "dtype": "int64",
            "shape": [1],
            "names": None,
        },
        "index": {
            "dtype": "int64",
            "shape": [1],
            "names": None,
        },
        "task_index": {
            "dtype": "int64",
            "shape": [1],
            "names": None,
        },
    }
    return {
        "codebase_version": "v2.1",
        "robot_type": src_info["robot_type"],
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": total_tasks,
        "total_videos": 0,
        "total_chunks": int(math.ceil(total_episodes / src_info["chunks_size"])),
        "chunks_size": src_info["chunks_size"],
        "fps": src_info["fps"],
        "splits": {
            "train": f"0:{total_episodes}",
        },
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def episode_output_path(dst_root: Path, chunks_size: int, episode_index: int) -> Path:
    episode_chunk = episode_index // chunks_size
    return dst_root / "data" / f"chunk-{episode_chunk:03d}" / f"episode_{episode_index:06d}.parquet"


def convert_one_episode(job: dict[str, Any]) -> dict[str, Any]:
    src_root = Path(job["src_root"])
    dst_root = Path(job["dst_root"])
    episode_path = Path(job["episode_path"])
    episode_index = int(job["episode_index"])
    meta_row = job["meta_row"]
    fps = float(job["fps"])
    chunks_size = int(job["chunks_size"])
    schema = build_schema(job["output_features"])

    episode_df = pd.read_parquet(episode_path)
    if episode_df.empty:
        raise ValueError(f"Episode parquet is empty: {episode_path}")

    num_frames = len(episode_df)
    images_by_key: dict[str, list[dict[str, Any]]] = {}
    for camera in CAMERAS:
        images_by_key[camera.output_key] = encode_episode_images(
            source_video_path(src_root, meta_row, camera),
            source_start_frame(meta_row, camera, fps),
            num_frames,
        )

    write_episode_parquet(
        episode_output_path(dst_root, chunks_size, episode_index),
        episode_df,
        images_by_key["observation.images.top_rgb"],
        images_by_key["observation.images.left_rgb"],
        images_by_key["observation.images.right_rgb"],
        schema,
    )

    task_index = int(episode_df["task_index"].iloc[0])
    task_name = normalize_task_name(meta_row["tasks"])
    return {
        "episode_index": episode_index,
        "task_index": task_index,
        "task_name": task_name,
        "length": num_frames,
    }


def main() -> None:
    args = parse_args()
    src_root = resolve_real_dataset_root(args.src_root)
    dst_root = args.dst_root.resolve()

    if dst_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Destination exists: {dst_root}. Pass --overwrite to replace it.")
        shutil.rmtree(dst_root)

    src_info = load_json(src_root / "meta" / "info.json")
    episode_meta = load_episode_metadata(src_root)
    episode_meta_lookup = {
        int(record["episode_index"]): record for record in episode_meta.to_dict(orient="records")
    }

    episode_files = sorted((src_root / "data").rglob("episode_*.parquet"))
    if not episode_files:
        raise FileNotFoundError(f"No episode parquet files found under {src_root / 'data'}")
    if args.max_episodes is not None:
        episode_files = episode_files[: args.max_episodes]
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    output_info = make_output_info(
        src_info,
        total_episodes=len(episode_files),
        total_frames=0,
        total_tasks=int(src_info["total_tasks"]),
    )

    episodes_jsonl_path = dst_root / "meta" / "episodes.jsonl"
    tasks_jsonl_path = dst_root / "meta" / "tasks.jsonl"
    episodes_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, Any]] = []
    for episode_path in episode_files:
        episode_index = int(episode_path.stem.split("_")[-1])
        meta_row = episode_meta_lookup.get(episode_index)
        if meta_row is None:
            raise KeyError(f"Episode metadata not found for episode_index={episode_index}")
        jobs.append(
            {
                "src_root": str(src_root),
                "dst_root": str(dst_root),
                "episode_path": str(episode_path),
                "episode_index": episode_index,
                "meta_row": meta_row,
                "fps": float(src_info["fps"]),
                "chunks_size": int(src_info["chunks_size"]),
                "output_features": output_info["features"],
            }
        )

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(convert_one_episode, job) for job in jobs]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Converting episodes", unit="episode"):
            results.append(future.result())

    results.sort(key=lambda item: int(item["episode_index"]))
    task_lookup: dict[int, str] = {}
    total_frames = 0

    with episodes_jsonl_path.open("w", encoding="utf-8") as episodes_file:
        for result in results:
            task_lookup[int(result["task_index"])] = str(result["task_name"])
            episodes_file.write(
                json.dumps(
                    {
                        "episode_index": int(result["episode_index"]),
                        "tasks": [str(result["task_name"])],
                        "length": int(result["length"]),
                    }
                )
                + "\n"
            )
            total_frames += int(result["length"])

    with tasks_jsonl_path.open("w", encoding="utf-8") as tasks_file:
        for task_index in sorted(task_lookup):
            tasks_file.write(json.dumps({"task_index": task_index, "task": task_lookup[task_index]}) + "\n")

    output_info = make_output_info(
        src_info,
        total_episodes=len(episode_files),
        total_frames=total_frames,
        total_tasks=len(task_lookup),
    )
    write_json(dst_root / "meta" / "info.json", output_info)

    print(f"Source dataset: {src_root}")
    print(f"Converted dataset: {dst_root}")
    print(f"Episodes written: {len(episode_files)}")
    print(f"Frames written: {total_frames}")
    print("Output structure:")
    print(f"  - {dst_root / 'data'}")
    print(f"  - {dst_root / 'meta' / 'info.json'}")
    print(f"  - {dst_root / 'meta' / 'episodes.jsonl'}")
    print(f"  - {dst_root / 'meta' / 'tasks.jsonl'}")


if __name__ == "__main__":
    main()
