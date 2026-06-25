from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


CAMERAS = ("top_rgb", "right_rgb", "left_rgb")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract local frame images into an images/ folder beside each episode JSON and "
            "rewrite observation.image.*_rgb_frame paths to those local images."
        )
    )
    parser.add_argument(
        "roots",
        nargs="+",
        type=Path,
        help="One or more root directories to scan recursively, for example Datasets/RL/Dataset.",
    )
    parser.add_argument(
        "--overwrite-images",
        action="store_true",
        help="Re-extract local images even if they already exist.",
    )
    parser.add_argument(
        "--overwrite-json",
        action="store_true",
        help="Rewrite JSON files even if frame paths already point into the local images folder.",
    )
    return parser.parse_args()


def find_episode_jsons(roots: list[Path]) -> list[Path]:
    files = []
    for root in roots:
        files.extend(root.resolve().rglob("episode_*.json"))
    return sorted(files)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def extract_video_frames(video_path: Path, output_dir: Path, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for png in output_dir.glob("*.png"):
            png.unlink()
    elif any(output_dir.glob("*.png")):
        return

    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-start_number",
        "0",
        str(output_dir / "%06d.png"),
    ]
    subprocess.run(command, check=True)


def frame_path_key(camera_name: str) -> str:
    return f"observation.image.{camera_name}_frame"


def video_path_key(camera_name: str) -> str:
    return f"observation.image.{camera_name}_video"


def local_images_exist_for_all_frames(frames: list[dict], episode_dir: Path) -> bool:
    for frame in frames:
        for camera in CAMERAS:
            frame_path = frame.get(frame_path_key(camera))
            if not isinstance(frame_path, str) or not frame_path.startswith(f"images/{camera}/"):
                return False
            if not (episode_dir / frame_path).exists():
                return False
    return True


def local_images_exist_for_camera(frames: list[dict], episode_dir: Path, camera: str) -> bool:
    for frame in frames:
        frame_index = int(frame.get("frame_index", frame.get("index", 0)))
        expected_path = episode_dir / "images" / camera / f"{frame_index:06d}.png"
        if not expected_path.exists():
            return False
    return True


def update_episode_json(episode_json_path: Path, overwrite_images: bool, overwrite_json: bool) -> bool:
    episode = load_json(episode_json_path)
    frames = episode.get("frames", [])
    if not frames:
        return False

    episode_dir = episode_json_path.parent
    local_images_dir = episode_dir / "images"

    if not overwrite_json and local_images_exist_for_all_frames(frames, episode_dir):
        return False

    sample_frame = frames[0]
    for camera in CAMERAS:
        video_rel_path = episode.get(video_path_key(camera))
        if video_rel_path is None:
            video_rel_path = sample_frame.get(video_path_key(camera))
        if video_rel_path is None:
            raise KeyError(f"Missing {video_path_key(camera)} in {episode_json_path}")

        video_path = (episode_dir / video_rel_path).resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found for {camera}: {video_path}")

        if overwrite_images or not local_images_exist_for_camera(frames, episode_dir, camera):
            extract_video_frames(video_path, local_images_dir / camera, overwrite_images)

    for frame in frames:
        frame_index = int(frame.get("frame_index", frame.get("index", 0)))
        for camera in CAMERAS:
            frame[frame_path_key(camera)] = f"images/{camera}/{frame_index:06d}.png"

    dump_json(episode_json_path, episode)
    return True


def main() -> None:
    args = parse_args()
    episode_json_paths = find_episode_jsons([root.resolve() for root in args.roots])

    updated = 0
    progress = tqdm(episode_json_paths, desc="Localizing episode frame images", unit="json")
    for episode_json_path in progress:
        progress.set_postfix_str(episode_json_path.parent.name)
        if update_episode_json(
            episode_json_path,
            overwrite_images=args.overwrite_images,
            overwrite_json=args.overwrite_json,
        ):
            updated += 1

    print(f"episode_jsons_scanned={len(episode_json_paths)}")
    print(f"episode_jsons_updated={updated}")


if __name__ == "__main__":
    main()
