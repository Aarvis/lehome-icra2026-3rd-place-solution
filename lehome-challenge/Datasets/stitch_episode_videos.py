#!/usr/bin/env python3
from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Any

import cv2


CAMERA_FIELD_CANDIDATES = {
    "top": ["observation.image.top_rgb", "observation.image.top_rgb_frame"],
    "right": ["observation.image.right_rgb", "observation.image.right_rgb_frame"],
    "left": ["observation.image.left_rgb", "observation.image.left_rgb_frame"],
}

DEFAULT_FPS = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stitch top/right/left frame images referenced by an episode JSON into MP4 videos."
    )
    parser.add_argument(
        "episode_json",
        type=Path,
        help="Episode JSON with camera image path fields.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory where top_rgb.mp4, right_rgb.mp4, and left_rgb.mp4 will be written.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help=f"Output frame rate. Default: {DEFAULT_FPS}",
    )
    return parser.parse_args()


def load_episode_records(json_path: Path) -> list[dict[str, Any]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected a non-empty list of frame records in: {json_path}")
    return sorted(data, key=lambda row: int(row.get("frame_index", 0)))


def resolve_path(path_str: str, json_path: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (json_path.parent / path).resolve()


def find_camera_field(records: list[dict[str, Any]], candidates: list[str]) -> str:
    for field in candidates:
        for record in records:
            value = record.get(field)
            if isinstance(value, str) and value.strip():
                return field
    raise ValueError(f"No image field found from candidates: {candidates}")


def first_existing_image(records: list[dict[str, Any]], field: str, json_path: Path) -> Path:
    for record in records:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        image_path = resolve_path(value, json_path)
        if image_path.exists():
            return image_path
    raise FileNotFoundError(f"No existing images found for field: {field}")


def build_video(
    records: list[dict[str, Any]],
    json_path: Path,
    image_field: str,
    output_path: Path,
    fps: int,
) -> int:
    seed_image_path = first_existing_image(records, image_field, json_path)
    seed_frame = cv2.imread(str(seed_image_path))
    if seed_frame is None:
        raise RuntimeError(f"Failed to read seed image: {seed_image_path}")

    height, width = seed_frame.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create video writer: {output_path}")

    written = 0
    try:
        for record in records:
            value = record.get(image_field)
            if not isinstance(value, str) or not value.strip():
                continue

            image_path = resolve_path(value, json_path)
            if not image_path.exists():
                raise FileNotFoundError(f"Missing frame image: {image_path}")

            frame = cv2.imread(str(image_path))
            if frame is None:
                raise RuntimeError(f"Failed to read image: {image_path}")

            if frame.shape[0] != height or frame.shape[1] != width:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

            writer.write(frame)
            written += 1
    finally:
        writer.release()

    if written == 0:
        raise ValueError(f"No frames were written for field: {image_field}")
    return written


def main() -> None:
    args = parse_args()

    json_path = args.episode_json.expanduser().resolve()
    if not json_path.exists():
        raise FileNotFoundError(f"Episode JSON not found: {json_path}")

    output_dir = args.output_dir.expanduser().resolve()
    fps = args.fps
    if fps <= 0:
        raise ValueError("fps must be > 0")

    records = load_episode_records(json_path)

    print(f"[Info] Episode JSON: {json_path}")
    print(f"[Info] Output dir:   {output_dir}")
    print(f"[Info] FPS:          {fps}")

    for camera_name, field_candidates in CAMERA_FIELD_CANDIDATES.items():
        field = find_camera_field(records, field_candidates)
        output_path = output_dir / f"{camera_name}_rgb.mp4"
        frames_written = build_video(records, json_path, field, output_path, fps)
        print(f"[Done] {camera_name}: {frames_written} frames -> {output_path}")


if __name__ == "__main__":
    main()
