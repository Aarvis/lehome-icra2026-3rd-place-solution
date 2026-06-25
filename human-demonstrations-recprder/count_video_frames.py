from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def get_frame_count(video_path: Path) -> int:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe was not found in PATH.")

    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in: {video_path}")

    frame_count = streams[0].get("nb_read_frames")
    if frame_count in (None, "N/A"):
        raise RuntimeError(f"Unable to read frame count for: {video_path}")

    return int(frame_count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report the decoded frame count for a single video with ffprobe."
    )
    parser.add_argument("video_path", type=Path, help="Path to the input video file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = args.video_path
    if not video_path.exists():
        print(f"File not found: {video_path}", file=sys.stderr)
        return 1

    frame_count = get_frame_count(video_path)
    print(f"Video: {video_path}")
    print(f"Frames: {frame_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
