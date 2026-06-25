#!/usr/bin/env python3
"""
Stitch per-frame images from one episode JSON into top/right/left MP4 videos.

Supported frame image keys:
  - observation.image.top_rgb
  - observation.image.right_rgb
  - observation.image.left_rgb
  - observation.image.top_rgb_frame
  - observation.image.right_rgb_frame
  - observation.image.left_rgb_frame
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2


CAMERA_FIELD_CANDIDATES = {
    "top": ["observation.image.top_rgb_frame", "observation.image.top_rgb"],
    "right": ["observation.image.right_rgb_frame", "observation.image.right_rgb"],
    "left": ["observation.image.left_rgb_frame", "observation.image.left_rgb"],
}


def _load_episode_rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict) and isinstance(data.get("frames"), list):
        rows = data["frames"]
    else:
        raise ValueError(f"Unsupported episode JSON structure: {path}")

    if not rows:
        raise ValueError(f"Episode JSON has no frames: {path}")
    return sorted(rows, key=lambda row: int(row.get("frame_index", 0)))


def _resolve_image_path(image_path: str, json_path: Path) -> Path:
    path = Path(image_path)
    if path.is_absolute():
        return path.resolve()
    return (json_path.parent / path).resolve()


def _find_camera_field(rows: list[dict[str, Any]], field_candidates: list[str]) -> str:
    for field in field_candidates:
        for row in rows:
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                return field
    raise KeyError(f"No image field found from candidates: {field_candidates}")


def _first_existing_frame(rows: list[dict[str, Any]], field: str, json_path: Path) -> Path:
    for row in rows:
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        image_path = _resolve_image_path(value, json_path)
        if image_path.exists():
            return image_path
    raise FileNotFoundError(f"No existing images found for field: {field}")


def _write_video(rows: list[dict[str, Any]], json_path: Path, field: str, out_path: Path, fps: int) -> int:
    seed_path = _first_existing_frame(rows, field, json_path)
    seed_frame = cv2.imread(str(seed_path), cv2.IMREAD_COLOR)
    if seed_frame is None:
        raise RuntimeError(f"Failed to read image: {seed_path}")

    height, width = seed_frame.shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {out_path}")

    written = 0
    try:
        for row in rows:
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                continue

            image_path = _resolve_image_path(value, json_path)
            if not image_path.exists():
                raise FileNotFoundError(f"Missing frame image: {image_path}")

            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"Failed to read image: {image_path}")

            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

            writer.write(frame)
            written += 1
    finally:
        writer.release()

    if written == 0:
        raise ValueError(f"No frames written for field: {field}")
    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stitch per-frame episode images into top/right/left MP4 videos."
    )
    parser.add_argument("--episode-json", type=Path, required=True, help="Path to one episode JSON.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write videos. Default: sibling 'videos' directory next to the episode JSON.",
    )
    parser.add_argument("--fps", type=int, default=30, help="Output video FPS.")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    json_path = args.episode_json.resolve()
    if not json_path.exists():
        raise FileNotFoundError(f"Episode JSON not found: {json_path}")
    if args.fps <= 0:
        raise ValueError("--fps must be > 0")

    output_dir = args.output_dir.resolve() if args.output_dir is not None else (json_path.parent / "videos").resolve()
    rows = _load_episode_rows(json_path)

    for camera_name, field_candidates in CAMERA_FIELD_CANDIDATES.items():
        field = _find_camera_field(rows, field_candidates)
        out_path = output_dir / f"{camera_name}_rgb.mp4"
        frames_written = _write_video(rows, json_path, field, out_path, args.fps)
        print(f"[Done] {camera_name}: {frames_written} frames -> {out_path}")


if __name__ == "__main__":
    main()
