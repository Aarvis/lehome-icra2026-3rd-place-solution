#!/usr/bin/env python3
"""
Extract one episode from LeRobot-style parquet files and save:
1) episode rows as CSV/JSON with image frame paths
2) decoded RGB image frames from episode video ranges

Default output image root:
  Datasets/sample_episode_images
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any

import cv2
import numpy as np
import pandas as pd


CAMERA_KEYS = {
    "top": "observation.images.top_rgb",
    "right": "observation.images.right_rgb",
    "left": "observation.images.left_rgb",
}


def _to_py(value: Any) -> Any:
    """Convert numpy/pandas scalars and arrays to Python-native types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _extract_prompt(tasks_value: Any) -> str:
    if isinstance(tasks_value, (list, tuple)) and len(tasks_value) > 0:
        return str(tasks_value[0])
    if isinstance(tasks_value, np.ndarray) and tasks_value.size > 0:
        return str(tasks_value.tolist()[0])
    return str(tasks_value)


def load_episode_metadata(episodes_parquet: Path, episode_index: int) -> pd.Series:
    episodes_df = pd.read_parquet(episodes_parquet)
    hit = episodes_df.loc[episodes_df["episode_index"] == episode_index]
    if hit.empty:
        raise ValueError(f"episode_index={episode_index} not found in {episodes_parquet}")
    return hit.iloc[0]


def load_episode_rows(data_parquet: Path, episode_meta: pd.Series, episode_index: int) -> pd.DataFrame:
    columns = [
        "observation.state",
        "action",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    ]
    data_df = pd.read_parquet(data_parquet, columns=columns)

    # Prefer direct episode filter (most robust).
    rows = data_df.loc[data_df["episode_index"] == episode_index].copy()
    if rows.empty:
        # Fallback to metadata boundaries if needed.
        # In this dataset, dataset_to_index behaves like an exclusive bound.
        start_idx = int(episode_meta["dataset_from_index"])
        end_idx = int(episode_meta["dataset_to_index"])
        rows = data_df.iloc[start_idx:end_idx].copy()
        rows = rows.loc[rows["episode_index"] == episode_index].copy()

    if rows.empty:
        raise ValueError(f"No rows found for episode_index={episode_index} in {data_parquet}")

    rows.reset_index(drop=True, inplace=True)
    return rows


def resolve_video_path(dataset_root: Path, episode_meta: pd.Series, camera_key: str) -> Path:
    chunk = int(episode_meta[f"videos/{camera_key}/chunk_index"])
    file_idx = int(episode_meta[f"videos/{camera_key}/file_index"])
    return dataset_root / "videos" / camera_key / f"chunk-{chunk:03d}" / f"file-{file_idx:03d}.mp4"


def get_episode_video_bounds(episode_meta: pd.Series, camera_key: str) -> tuple[float, float]:
    start_ts = float(episode_meta[f"videos/{camera_key}/from_timestamp"])
    end_ts = float(episode_meta[f"videos/{camera_key}/to_timestamp"])
    if end_ts < start_ts:
        raise ValueError(f"Invalid video timestamp bounds for {camera_key}: {start_ts} -> {end_ts}")
    return start_ts, end_ts


def extract_camera_frames(
    video_path: Path,
    out_dir: Path,
    start_ts: float,
    end_ts: float,
    decoder: str = "auto",
) -> tuple[dict[int, str], int, int]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("frame_*.jpg"):
        stale.unlink()

    # Probe metadata with OpenCV first.
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.isOpened() else 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    if cap.isOpened():
        cap.release()

    # Fallback metadata probe via ffprobe if OpenCV metadata is invalid.
    if fps <= 0.0 or frame_count <= 0:
        ffprobe_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(video_path),
        ]
        try:
            probe = subprocess.run(ffprobe_cmd, capture_output=True, text=True, check=True)
            info = json.loads(probe.stdout)
            stream = (info.get("streams") or [{}])[0]
            rate = str(stream.get("avg_frame_rate", "0/1"))
            num, den = rate.split("/")
            num_f = float(num)
            den_f = float(den) if float(den) != 0.0 else 1.0
            fps = num_f / den_f

            nb_frames = stream.get("nb_frames")
            if nb_frames is not None and str(nb_frames).isdigit():
                frame_count = int(nb_frames)
            else:
                duration = float(stream.get("duration", 0.0) or 0.0)
                frame_count = int(round(duration * fps)) if duration > 0.0 and fps > 0.0 else 0
        except Exception as exc:
            raise RuntimeError(
                f"Invalid video metadata for {video_path}: fps={fps}, frame_count={frame_count}. "
                f"ffprobe also failed: {exc}"
            ) from exc

    if fps <= 0.0 or frame_count <= 0:
        raise RuntimeError(f"Invalid video metadata for {video_path}: fps={fps}, frame_count={frame_count}")

    start_frame = max(0, min(frame_count - 1, int(round(start_ts * fps))))
    end_frame = max(start_frame, min(frame_count - 1, int(round(end_ts * fps))))

    def _extract_with_opencv() -> dict[int, str]:
        frame_map: dict[int, str] = {}
        cap_local = cv2.VideoCapture(str(video_path))
        if not cap_local.isOpened():
            return frame_map
        cap_local.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        current = start_frame
        while current <= end_frame:
            ok, frame = cap_local.read()
            if not ok:
                break
            out_path = out_dir / f"frame_{current:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            frame_map[current] = out_path.as_posix()
            current += 1
        cap_local.release()
        return frame_map

    def _extract_with_ffmpeg() -> dict[int, str]:
        duration = max(0.0, end_ts - start_ts)
        if duration <= 0.0:
            duration = max(1.0 / fps, 1e-3)
        # Force software decode path to avoid AV1 hardware-decoder failures.
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-hwaccel",
            "none",
            "-ss",
            f"{start_ts:.6f}",
            "-i",
            str(video_path),
            "-t",
            f"{duration:.6f}",
            "-q:v",
            "2",
            "-vsync",
            "0",
            "-start_number",
            str(start_frame),
            str(out_dir / "frame_%06d.jpg"),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or "").strip()
            raise RuntimeError(f"ffmpeg extraction failed for {video_path}: {stderr}") from exc

        frame_map: dict[int, str] = {}
        for p in sorted(out_dir.glob("frame_*.jpg")):
            try:
                idx = int(p.stem.split("_")[-1])
            except Exception:
                continue
            frame_map[idx] = p.as_posix()
        return frame_map

    frame_path_map: dict[int, str] = {}
    if decoder in {"opencv", "auto"}:
        frame_path_map = _extract_with_opencv()
        # If OpenCV gave partial output in auto mode, keep it only if non-empty.
        if decoder == "auto" and not frame_path_map:
            frame_path_map = _extract_with_ffmpeg()
    elif decoder == "ffmpeg":
        frame_path_map = _extract_with_ffmpeg()
    else:
        raise ValueError(f"Invalid decoder={decoder}. Expected one of: auto, opencv, ffmpeg")

    if not frame_path_map:
        raise RuntimeError(f"No frames extracted from {video_path} [{start_frame}:{end_frame}]")

    extracted_frames = sorted(frame_path_map.keys())
    return frame_path_map, extracted_frames[0], extracted_frames[-1]


def map_row_to_frame_idx(row_pos: int, num_rows: int, first_frame: int, last_frame: int) -> int:
    if num_rows <= 1 or first_frame >= last_frame:
        return first_frame
    alpha = row_pos / float(num_rows - 1)
    return int(round(first_frame + alpha * (last_frame - first_frame)))


def nearest_available_frame(target_frame: int, available_frames: list[int]) -> int:
    if target_frame in available_frames:
        return target_frame
    return min(available_frames, key=lambda x: abs(x - target_frame))


def build_episode_table(
    rows: pd.DataFrame,
    prompt: str,
    camera_frame_maps: dict[str, dict[int, str]],
    camera_frame_ranges: dict[str, tuple[int, int]],
) -> list[dict[str, Any]]:
    num_rows = len(rows)
    available_by_cam = {cam: sorted(frame_map.keys()) for cam, frame_map in camera_frame_maps.items()}

    output: list[dict[str, Any]] = []
    for i, row in rows.iterrows():
        top_target = map_row_to_frame_idx(i, num_rows, *camera_frame_ranges["top"])
        right_target = map_row_to_frame_idx(i, num_rows, *camera_frame_ranges["right"])
        left_target = map_row_to_frame_idx(i, num_rows, *camera_frame_ranges["left"])

        top_frame = nearest_available_frame(top_target, available_by_cam["top"])
        right_frame = nearest_available_frame(right_target, available_by_cam["right"])
        left_frame = nearest_available_frame(left_target, available_by_cam["left"])

        output.append(
            {
                "prompt": prompt,
                "observation.state": _to_py(row["observation.state"]),
                "action": _to_py(row["action"]),
                "timestamp": _to_py(row["timestamp"]),
                "index": _to_py(row["index"]),
                "episode_index": _to_py(row["episode_index"]),
                "frame_index": _to_py(row["frame_index"]),
                "task_index": _to_py(row["task_index"]),
                "observation.image.top_rgb": camera_frame_maps["top"][top_frame],
                "observation.image.right_rgb": camera_frame_maps["right"][right_frame],
                "observation.image.left_rgb": camera_frame_maps["left"][left_frame],
            }
        )
    return output


def save_outputs(
    records: list[dict[str, Any]],
    output_root: Path,
    episode_index: int,
    output_format: str,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / f"episode_{episode_index}.json"
    csv_path = output_root / f"episode_{episode_index}.csv"

    if output_format in {"json", "both"}:
        json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"[Saved] JSON: {json_path}")

    if output_format in {"csv", "both"}:
        df = pd.DataFrame(records)
        df_csv = df.copy()
        df_csv["observation.state"] = df_csv["observation.state"].apply(lambda x: json.dumps(x))
        df_csv["action"] = df_csv["action"].apply(lambda x: json.dumps(x))
        df_csv.to_csv(csv_path, index=False)
        print(f"[Saved] CSV:  {csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract one episode to CSV/JSON and decoded frame paths.")
    parser.add_argument(
        "--data-parquet",
        type=Path,
        default=Path("Datasets/example/top_long_merged/data/chunk-000/file-000.parquet"),
        help="Path to data parquet file.",
    )
    parser.add_argument(
        "--episodes-parquet",
        type=Path,
        default=Path("Datasets/example/top_long_merged/meta/episodes/chunk-000/file-000.parquet"),
        help="Path to episode metadata parquet file.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=200,
        help="Episode index to extract.",
    )
    parser.add_argument(
        "--images-output-root",
        type=Path,
        default=Path("Datasets/sample_episode_images"),
        help="Root directory for extracted image frames.",
    )
    parser.add_argument(
        "--table-output-root",
        type=Path,
        default=Path("Datasets"),
        help="Directory for output CSV/JSON files.",
    )
    parser.add_argument(
        "--output-format",
        choices=["csv", "json", "both"],
        default="both",
        help="Output table format.",
    )
    parser.add_argument(
        "--decoder",
        choices=["auto", "opencv", "ffmpeg"],
        default="auto",
        help=(
            "Video decoder backend. "
            "'auto' tries OpenCV first, then ffmpeg software decode fallback."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data_parquet.exists():
        raise FileNotFoundError(f"data parquet not found: {args.data_parquet}")
    if not args.episodes_parquet.exists():
        raise FileNotFoundError(f"episodes parquet not found: {args.episodes_parquet}")

    dataset_root = args.episodes_parquet.parents[3]
    episode_meta = load_episode_metadata(args.episodes_parquet, args.episode_index)
    rows = load_episode_rows(args.data_parquet, episode_meta, args.episode_index)
    prompt = _extract_prompt(episode_meta["tasks"])

    print(f"[Info] dataset_root={dataset_root}")
    print(f"[Info] episode_index={args.episode_index}, rows={len(rows)}, prompt={prompt!r}")

    episode_img_root = args.images_output_root / f"episode_{args.episode_index}"
    camera_frame_maps: dict[str, dict[int, str]] = {}
    camera_frame_ranges: dict[str, tuple[int, int]] = {}

    for short_name, camera_key in CAMERA_KEYS.items():
        video_path = resolve_video_path(dataset_root, episode_meta, camera_key)
        from_ts, to_ts = get_episode_video_bounds(episode_meta, camera_key)
        out_dir = episode_img_root / short_name
        frame_map, first_frame, last_frame = extract_camera_frames(
            video_path, out_dir, from_ts, to_ts, decoder=args.decoder
        )
        camera_frame_maps[short_name] = frame_map
        camera_frame_ranges[short_name] = (first_frame, last_frame)
        print(
            f"[Info] {short_name}: video={video_path.name}, ts=[{from_ts:.3f},{to_ts:.3f}], "
            f"frames=[{first_frame},{last_frame}], extracted={len(frame_map)}"
        )

    records = build_episode_table(rows, prompt, camera_frame_maps, camera_frame_ranges)
    save_outputs(records, args.table_output_root, args.episode_index, args.output_format)

    print(f"[Done] Extracted frames under: {episode_img_root}")


if __name__ == "__main__":
    main()
