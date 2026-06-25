#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import random
import re
from pathlib import Path
import sys
from typing import Any

import imageio.v2 as imageio
import matplotlib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import PRETRAIN_DATASET_ROOT, artifacts_path


DEFAULT_ROOT = PRETRAIN_DATASET_ROOT
DEFAULT_OUT_DIR = artifacts_path("pretrain_dataset", "check_4")
IMAGE_COLUMN = "observation.images.top_rgb"
XYZ_DIMS = (("x", 0, 8), ("y", 1, 9), ("z", 2, 10))


def dimension_index_caption() -> str:
    return ", ".join(f"{label.upper()}: left={left_dim}, right={right_dim}" for label, left_dim, right_dim in XYZ_DIMS)


def episode_index_from_path(path: Path) -> int:
    match = re.search(r"episode_(\d+)\.parquet$", path.name)
    if not match:
        raise ValueError(f"Could not infer episode index from {path}")
    return int(match.group(1))


def select_episode_files(root: Path, *, samples: int, seed: int, episodes_csv: str, glob: str) -> list[Path]:
    files = sorted(root.glob(glob))
    if not files:
        raise FileNotFoundError(f"No parquets found under {root} with glob {glob!r}")
    if episodes_csv.strip():
        by_episode = {episode_index_from_path(path): path for path in files}
        wanted = [int(v.strip()) for v in episodes_csv.split(",") if v.strip()]
        missing = [episode for episode in wanted if episode not in by_episode]
        if missing:
            raise FileNotFoundError(f"Episodes not found: {missing}")
        return [by_episode[episode] for episode in wanted]
    rng = random.Random(seed)
    rng.shuffle(files)
    return files[:samples]


def image_from_cell(cell: Any, *, root: Path) -> Image.Image:
    if isinstance(cell, dict):
        if cell.get("bytes") is not None:
            return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if cell.get("path"):
            path = Path(cell["path"])
            if not path.is_absolute():
                path = root / path
            return Image.open(path).convert("RGB")
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell)).convert("RGB")
    raise TypeError(f"Unsupported image cell type: {type(cell)!r}")


def infer_fps(timestamps: np.ndarray, *, every: int) -> float:
    deltas = np.diff(np.asarray(timestamps, dtype=np.float64))
    deltas = deltas[np.isfinite(deltas) & (deltas > 0)]
    if deltas.size == 0:
        raise ValueError("Cannot infer FPS from timestamp values")
    return 1.0 / (float(np.median(deltas)) * every)


def render_plot_frame(frame_idx: int, frames: np.ndarray, pose16: np.ndarray, *, width: int, height: int, title: str) -> Image.Image:
    fig, axes = plt.subplots(3, 1, figsize=(width / 100, height / 100), dpi=100, sharex=True)
    for ax, (label, left_dim, right_dim) in zip(axes, XYZ_DIMS, strict=True):
        ax.plot(frames, pose16[:, left_dim], label=f"left {label} (dim {left_dim})", color="#2563eb", linewidth=1.8)
        ax.plot(frames, pose16[:, right_dim], label=f"right {label} (dim {right_dim})", color="#dc2626", linewidth=1.8)
        ax.axvline(frames[frame_idx], color="#111827", linestyle="--", linewidth=1.0)
        ax.scatter([frames[frame_idx]], [pose16[frame_idx, left_dim]], color="#2563eb", s=18, zorder=3)
        ax.scatter([frames[frame_idx]], [pose16[frame_idx, right_dim]], color="#dc2626", s=18, zorder=3)
        ax.set_ylabel(label)
        ax.set_title(f"{label.upper()} axis: left dim {left_dim}, right dim {right_dim}", fontsize=10)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("frame")
    fig.suptitle(f"{title}\n{dimension_index_caption()}")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def render_static_plot(frames: np.ndarray, pose16: np.ndarray, out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), dpi=140, sharex=True)
    for ax, (label, left_dim, right_dim) in zip(axes, XYZ_DIMS, strict=True):
        ax.plot(frames, pose16[:, left_dim], label=f"left {label} (dim {left_dim})", color="#2563eb", linewidth=1.6)
        ax.plot(frames, pose16[:, right_dim], label=f"right {label} (dim {right_dim})", color="#dc2626", linewidth=1.6)
        ax.set_ylabel(label)
        ax.set_title(f"{label.upper()} axis: left dim {left_dim}, right dim {right_dim}")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("frame")
    fig.suptitle(f"{title}\n{dimension_index_caption()}")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def write_top_with_plot_video(
    image_cells: list[Any],
    indices: list[int],
    frames: np.ndarray,
    pose16: np.ndarray,
    out_path: Path,
    *,
    dataset_root: Path,
    fps: float,
    title: str,
) -> None:
    first = image_from_cell(image_cells[indices[0]], root=dataset_root)
    img_width = 640
    img_height = int(first.height * (img_width / first.width))
    plot_width = 768
    plot_height = img_height
    canvas_size = (img_width + plot_width, img_height)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8, macro_block_size=16) as writer:
        for idx in tqdm(indices, desc=out_path.stem, leave=False):
            image = image_from_cell(image_cells[idx], root=dataset_root).resize((img_width, img_height), Image.Resampling.BILINEAR)
            plot = render_plot_frame(idx, frames, pose16, width=plot_width, height=plot_height, title=title)
            canvas = Image.new("RGB", canvas_size, "white")
            canvas.paste(image, (0, 0))
            canvas.paste(plot, (img_width, 0))
            writer.append_data(np.asarray(canvas))


def write_top_only_video(
    image_cells: list[Any],
    indices: list[int],
    out_path: Path,
    *,
    dataset_root: Path,
    fps: float,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8, macro_block_size=16) as writer:
        for idx in tqdm(indices, desc=out_path.stem, leave=False):
            image = image_from_cell(image_cells[idx], root=dataset_root)
            writer.append_data(np.asarray(image))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate top+XYZ videos for random pretrain 16D LeHome episodes. No FK/DIK is used."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--glob", default="data/**/*.parquet")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=str, default="", help="Optional comma-separated episode_index list.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--pose-column", choices=("observation.state", "actions"), default="observation.state")
    parser.add_argument("--fps", default="auto")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all frames.")
    parser.add_argument("--image-width", type=int, default=640)
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    if args.samples < 1 or args.every < 1:
        raise ValueError("--samples and --every must be >= 1")

    episode_files = select_episode_files(root, samples=args.samples, seed=args.seed, episodes_csv=args.episodes, glob=args.glob)
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    for sample_idx, episode_path in enumerate(tqdm(episode_files, desc="Samples", unit="episode"), start=1):
        table = pq.read_table(
            episode_path,
            columns=[IMAGE_COLUMN, "observation.state", "actions", "timestamp", "frame_index", "episode_index"],
        )
        image_cells = table[IMAGE_COLUMN].to_pylist()
        pose16 = np.asarray(table[args.pose_column].to_pylist(), dtype=np.float32)
        if pose16.ndim != 2 or pose16.shape[1] != 16:
            raise ValueError(f"{episode_path}: {args.pose_column} expected Hx16, got {pose16.shape}")
        timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        frames = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
        episode_indices = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
        episode_index = int(episode_indices[0]) if episode_indices.size else episode_index_from_path(episode_path)

        every = max(1, args.every)
        fps = infer_fps(timestamps, every=every) if str(args.fps).lower() == "auto" else float(args.fps)
        indices = list(range(0, len(frames), every))
        if args.max_frames > 0:
            indices = indices[: args.max_frames]
        if not indices:
            raise RuntimeError(f"No frames selected for {episode_path}")

        sample_dir = out_root / f"sample_{sample_idx}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        stem = f"episode_{episode_index:06d}_{args.pose_column.replace('.', '_')}"
        title = f"pretrain episode {episode_index:06d} raw 16D xyz ({args.pose_column})"
        plot_path = sample_dir / f"{stem}_xyz.png"
        top_video = sample_dir / f"{stem}_top_xyz.mp4"
        top_only_video = sample_dir / f"{stem}_top_rgb.mp4"

        render_static_plot(frames, pose16, plot_path, title)
        write_top_with_plot_video(
            image_cells,
            indices,
            frames,
            pose16,
            top_video,
            dataset_root=root,
            fps=fps,
            title=title,
        )
        write_top_only_video(
            image_cells,
            indices,
            top_only_video,
            dataset_root=root,
            fps=fps,
        )

        sample_report = {
            "sample": sample_idx,
            "episode_index": episode_index,
            "frames": int(len(frames)),
            "written_frames": int(len(indices)),
            "fps": float(fps),
            "data_path": str(episode_path),
            "pose_column": args.pose_column,
            "image_column": IMAGE_COLUMN,
            "plot": str(plot_path),
            "top_video": str(top_video),
            "top_only_video": str(top_only_video),
        }
        manifest.append(sample_report)
        (sample_dir / f"episode_{episode_index:06d}_manifest.json").write_text(
            json.dumps(sample_report, indent=2),
            encoding="utf-8",
        )

    full_report = {
        "root": str(root),
        "out_dir": str(out_root),
        "transform": "none; raw 16D pretrain pose",
        "fk_dik": "not used",
        "samples": manifest,
    }
    (out_root / "manifest.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print(f"root: {root}")
    print(f"output dir: {out_root}")
    print("transform: none; raw 16D")
    print("FK/DIK: not used")
    print("images: embedded top RGB parquet PNG bytes")
    print("outputs per sample: xyz png, top+xyz mp4, top-only mp4")
    print(f"manifest: {out_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
