#!/usr/bin/env python3
"""
Plot observation EE XYZ trajectories (left/right) in camera frame.

Expected per-frame keys (default):
  - observation.ee_pose_fk_state_cam_cv.left
  - observation.ee_pose_fk_state_cam_cv.right

Each arm pose is pose8: [x, y, z, q0, q1, q2, q3, gripper].
This script plots x/y/z over timestep and saves PNG figures.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm


def _resolve_path(path_like: Path, project_root: Path) -> Path:
    if path_like.is_absolute():
        return path_like.resolve()
    p1 = (Path.cwd() / path_like).resolve()
    if p1.exists():
        return p1
    if path_like.parts and path_like.parts[0] == project_root.name:
        stripped = Path(*path_like.parts[1:]) if len(path_like.parts) > 1 else Path(".")
        return (project_root / stripped).resolve()
    return (project_root / path_like).resolve()


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_frames(obj: Any, src: str) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        if not obj:
            raise ValueError(f"Empty episode JSON: {src}")
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("frames"), list):
        frames = obj["frames"]
        if not frames:
            raise ValueError(f"Empty 'frames' in episode JSON: {src}")
        return frames
    raise ValueError(f"Unsupported episode JSON structure: {src}")


def _discover_episodes(input_dir: Path, pattern: str) -> list[Path]:
    return sorted([p for p in input_dir.rglob(pattern) if p.is_file()])


def _extract_pose8_pair(
    frame: dict[str, Any],
    key_prefix: str,
) -> tuple[np.ndarray, np.ndarray]:
    lk = f"{key_prefix}.left"
    rk = f"{key_prefix}.right"
    if lk in frame and rk in frame:
        left = np.asarray(frame[lk], dtype=np.float64).reshape(-1)
        right = np.asarray(frame[rk], dtype=np.float64).reshape(-1)
        if left.size != 8 or right.size != 8:
            raise ValueError(f"Expected 8D pose8 at {lk}/{rk}")
        return left, right

    if key_prefix in frame:
        both = np.asarray(frame[key_prefix], dtype=np.float64).reshape(-1)
        if both.size != 16:
            raise ValueError(f"Expected 16D combined pose at {key_prefix}, got {both.size}")
        return both[:8].copy(), both[8:16].copy()

    raise KeyError(
        f"Missing keys '{lk}' and '{rk}' (or combined '{key_prefix}') in frame."
    )


def _quat_wxyz_to_rot(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError(f"Expected 4D quaternion, got {q}")
    w, x, y, z = q.tolist()
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_xyzw_to_rot(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError(f"Expected 4D quaternion, got {q}")
    x, y, z, w = q.tolist()
    return _quat_wxyz_to_rot(np.asarray([w, x, y, z], dtype=np.float64))


def _pose8_quat_to_rpy(
    pose8: np.ndarray,
    quat_order: str,
    orientation_unit: str,
) -> np.ndarray:
    q = np.asarray(pose8[3:7], dtype=np.float64).reshape(-1)
    if quat_order == "wxyz":
        R = _quat_wxyz_to_rot(q)
    elif quat_order == "xyzw":
        R = _quat_xyzw_to_rot(q)
    else:
        raise ValueError(f"Unsupported quat order: {quat_order}")

    # ZYX convention (yaw-pitch-roll), returned as roll/pitch/yaw.
    sy = math.sqrt(float(R[0, 0] ** 2 + R[1, 0] ** 2))
    singular = sy < 1e-8
    if not singular:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        pitch = math.atan2(float(-R[2, 0]), sy)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        pitch = math.atan2(float(-R[2, 0]), sy)
        yaw = 0.0

    rpy = np.asarray([roll, pitch, yaw], dtype=np.float64)
    if orientation_unit == "deg":
        rpy = np.rad2deg(rpy)
    return rpy


def _pose8_quat_wxyz(pose8: np.ndarray, quat_order: str) -> np.ndarray:
    q = np.asarray(pose8[3:7], dtype=np.float64).reshape(-1)
    if quat_order == "wxyz":
        return q.copy()
    if quat_order == "xyzw":
        x, y, z, w = q.tolist()
        return np.asarray([w, x, y, z], dtype=np.float64)
    raise ValueError(f"Unsupported quat order: {quat_order}")


def _continuous_quaternions(q_wxyz_seq: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz_seq, dtype=np.float64).copy()
    if q.ndim != 2 or q.shape[1] != 4:
        raise ValueError(f"Expected quaternion sequence (N,4), got {q.shape}")
    if q.shape[0] == 0:
        return q
    for i in range(1, q.shape[0]):
        if float(np.dot(q[i - 1], q[i])) < 0.0:
            q[i] = -q[i]
    # Normalize after sign alignment.
    n = np.linalg.norm(q, axis=1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    return q / n


def _plot_episode_xyz_and_orientation(
    episode_path: Path,
    out_png_xyz: Path,
    out_png_orientation: Path,
    obs_key_prefix: str,
    frame_index_key: str,
    pose_quat_order: str,
    orientation_repr: str,
    orientation_unit: str,
    dpi: int,
    fig_w: float,
    fig_h: float,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError(
            "matplotlib is required. Install with: pip install matplotlib"
        ) from exc

    obj = _load_json(episode_path)
    frames = _extract_frames(obj, src=str(episode_path))

    t_vals: list[float] = []
    left_xyz: list[list[float]] = []
    right_xyz: list[list[float]] = []
    left_ori: list[list[float]] = []
    right_ori: list[list[float]] = []

    for i, fr in enumerate(frames):
        l8, r8 = _extract_pose8_pair(fr, key_prefix=obs_key_prefix)
        left_xyz.append([float(l8[0]), float(l8[1]), float(l8[2])])
        right_xyz.append([float(r8[0]), float(r8[1]), float(r8[2])])
        if orientation_repr == "rpy":
            left_ori.append(
                _pose8_quat_to_rpy(
                    pose8=l8,
                    quat_order=pose_quat_order,
                    orientation_unit=orientation_unit,
                ).tolist()
            )
            right_ori.append(
                _pose8_quat_to_rpy(
                    pose8=r8,
                    quat_order=pose_quat_order,
                    orientation_unit=orientation_unit,
                ).tolist()
            )
        elif orientation_repr == "quat_continuous":
            left_ori.append(_pose8_quat_wxyz(l8, quat_order=pose_quat_order).tolist())
            right_ori.append(_pose8_quat_wxyz(r8, quat_order=pose_quat_order).tolist())
        else:
            raise ValueError(f"Unsupported orientation_repr: {orientation_repr}")
        t_vals.append(float(fr.get(frame_index_key, i)))

    t = np.asarray(t_vals, dtype=np.float64)
    left_xyz_arr = np.asarray(left_xyz, dtype=np.float64)
    right_xyz_arr = np.asarray(right_xyz, dtype=np.float64)
    left_ori_arr = np.asarray(left_ori, dtype=np.float64)
    right_ori_arr = np.asarray(right_ori, dtype=np.float64)
    if orientation_repr == "quat_continuous":
        left_ori_arr = _continuous_quaternions(left_ori_arr)
        right_ori_arr = _continuous_quaternions(right_ori_arr)

    fig, axes = plt.subplots(2, 1, figsize=(fig_w, fig_h), sharex=True)
    colors = {"x": "#d62728", "y": "#2ca02c", "z": "#1f77b4"}

    axes[0].plot(t, left_xyz_arr[:, 0], color=colors["x"], linewidth=1.2, label="x")
    axes[0].plot(t, left_xyz_arr[:, 1], color=colors["y"], linewidth=1.2, label="y")
    axes[0].plot(t, left_xyz_arr[:, 2], color=colors["z"], linewidth=1.2, label="z")
    axes[0].set_ylabel("Left EE (m)")
    axes[0].set_title("Observation EE XYZ in Camera(OpenCV) Frame")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(t, right_xyz_arr[:, 0], color=colors["x"], linewidth=1.2, label="x")
    axes[1].plot(t, right_xyz_arr[:, 1], color=colors["y"], linewidth=1.2, label="y")
    axes[1].plot(t, right_xyz_arr[:, 2], color=colors["z"], linewidth=1.2, label="z")
    axes[1].set_ylabel("Right EE (m)")
    axes[1].set_xlabel(frame_index_key)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    out_png_xyz.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png_xyz, dpi=dpi)
    plt.close(fig)

    fig2, axes2 = plt.subplots(2, 1, figsize=(fig_w, fig_h), sharex=True)
    if orientation_repr == "rpy":
        ori_unit_label = "deg" if orientation_unit == "deg" else "rad"
        colors_rpy = {"roll": "#d62728", "pitch": "#2ca02c", "yaw": "#1f77b4"}
        axes2[0].plot(t, left_ori_arr[:, 0], color=colors_rpy["roll"], linewidth=1.2, label="roll")
        axes2[0].plot(t, left_ori_arr[:, 1], color=colors_rpy["pitch"], linewidth=1.2, label="pitch")
        axes2[0].plot(t, left_ori_arr[:, 2], color=colors_rpy["yaw"], linewidth=1.2, label="yaw")
        axes2[1].plot(t, right_ori_arr[:, 0], color=colors_rpy["roll"], linewidth=1.2, label="roll")
        axes2[1].plot(t, right_ori_arr[:, 1], color=colors_rpy["pitch"], linewidth=1.2, label="pitch")
        axes2[1].plot(t, right_ori_arr[:, 2], color=colors_rpy["yaw"], linewidth=1.2, label="yaw")
        axes2[0].set_ylabel(f"Left EE ({ori_unit_label})")
        axes2[1].set_ylabel(f"Right EE ({ori_unit_label})")
        axes2[0].set_title("Observation EE Orientation (RPY) in Camera(OpenCV) Frame")
    else:
        colors_q = {"w": "#d62728", "x": "#2ca02c", "y": "#1f77b4", "z": "#9467bd"}
        axes2[0].plot(t, left_ori_arr[:, 0], color=colors_q["w"], linewidth=1.2, label="w")
        axes2[0].plot(t, left_ori_arr[:, 1], color=colors_q["x"], linewidth=1.2, label="x")
        axes2[0].plot(t, left_ori_arr[:, 2], color=colors_q["y"], linewidth=1.2, label="y")
        axes2[0].plot(t, left_ori_arr[:, 3], color=colors_q["z"], linewidth=1.2, label="z")
        axes2[1].plot(t, right_ori_arr[:, 0], color=colors_q["w"], linewidth=1.2, label="w")
        axes2[1].plot(t, right_ori_arr[:, 1], color=colors_q["x"], linewidth=1.2, label="x")
        axes2[1].plot(t, right_ori_arr[:, 2], color=colors_q["y"], linewidth=1.2, label="y")
        axes2[1].plot(t, right_ori_arr[:, 3], color=colors_q["z"], linewidth=1.2, label="z")
        axes2[0].set_ylabel("Left EE quat")
        axes2[1].set_ylabel("Right EE quat")
        axes2[0].set_title("Observation EE Orientation (Continuous Quaternion) in Camera(OpenCV) Frame")

    axes2[0].grid(True, alpha=0.3)
    axes2[0].legend(loc="best")
    axes2[1].grid(True, alpha=0.3)
    axes2[1].legend(loc="best")
    axes2[1].set_xlabel(frame_index_key)

    fig2.tight_layout()
    out_png_orientation.parent.mkdir(parents=True, exist_ok=True)
    fig2.savefig(out_png_orientation, dpi=dpi)
    plt.close(fig2)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot observation EE x/y/z for left and right arms in camera frame and save PNG."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to lehome-challenge root.",
    )
    parser.add_argument(
        "--episode-json",
        type=Path,
        default=None,
        help="Single episode JSON path.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory to recursively search episode JSON files.",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="episode_*.json",
        help="Filename pattern for --input-dir recursive search.",
    )
    parser.add_argument(
        "--obs-key-prefix",
        type=str,
        default="observation.ee_pose_fk_state_cam_cv",
        help="Pose key prefix. Uses <prefix>.left/<prefix>.right or combined <prefix>.",
    )
    parser.add_argument(
        "--frame-index-key",
        type=str,
        default="frame_index",
        help="Frame index field for x-axis. Falls back to sequential index.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dik_solver_workflow/output/plots_obs_ee_xyz_camera"),
        help="Output folder for PNG files.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help="Output image DPI.",
    )
    parser.add_argument(
        "--figsize",
        type=str,
        default="12,8",
        help="Figure size in inches as 'width,height'.",
    )
    parser.add_argument(
        "--pose-quat-order",
        type=str,
        default="wxyz",
        choices=["wxyz", "xyzw"],
        help="Quaternion order used in pose8 fields.",
    )
    parser.add_argument(
        "--orientation-repr",
        type=str,
        default="quat_continuous",
        choices=["quat_continuous", "rpy"],
        help="Orientation plot representation.",
    )
    parser.add_argument(
        "--orientation-unit",
        type=str,
        default="deg",
        choices=["deg", "rad"],
        help="Unit for RPY orientation plot. Ignored for quat_continuous.",
    )
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--fail-fast", action="store_true", default=False)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    out_dir = _resolve_path(args.out_dir, project_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    vals = [v.strip() for v in str(args.figsize).split(",") if v.strip()]
    if len(vals) != 2:
        raise ValueError("--figsize must be 'width,height'")
    fig_w = float(vals[0])
    fig_h = float(vals[1])

    episodes: list[Path] = []
    if args.episode_json is not None:
        ep = _resolve_path(args.episode_json, project_root)
        if not ep.exists():
            raise FileNotFoundError(f"episode_json not found: {ep}")
        episodes = [ep]
    elif args.input_dir is not None:
        input_dir = _resolve_path(args.input_dir, project_root)
        if not input_dir.exists() or not input_dir.is_dir():
            raise FileNotFoundError(f"input_dir not found: {input_dir}")
        episodes = _discover_episodes(input_dir, args.glob)
        if not episodes:
            raise RuntimeError(f"No episodes matched '{args.glob}' under {input_dir}")
    else:
        raise ValueError("Provide one of --episode-json or --input-dir")

    done = 0
    failed = 0
    skipped = 0

    pbar = tqdm(episodes, desc="Plot EE XYZ (camera frame)", unit="episode")
    for ep_path in pbar:
        out_png_xyz = (out_dir / f"{ep_path.stem}_obs_ee_xyz_camera.png").resolve()
        ori_suffix = (
            "obs_ee_orientation_quat_continuous_camera.png"
            if args.orientation_repr == "quat_continuous"
            else "obs_ee_orientation_rpy_camera.png"
        )
        out_png_orientation = (out_dir / f"{ep_path.stem}_{ori_suffix}").resolve()
        if (out_png_xyz.exists() and out_png_orientation.exists()) and not args.overwrite:
            skipped += 1
            pbar.set_postfix(done=done, failed=failed, skipped=skipped)
            continue
        try:
            _plot_episode_xyz_and_orientation(
                episode_path=ep_path,
                out_png_xyz=out_png_xyz,
                out_png_orientation=out_png_orientation,
                obs_key_prefix=args.obs_key_prefix,
                frame_index_key=args.frame_index_key,
                pose_quat_order=args.pose_quat_order,
                orientation_repr=args.orientation_repr,
                orientation_unit=args.orientation_unit,
                dpi=int(args.dpi),
                fig_w=fig_w,
                fig_h=fig_h,
            )
            done += 1
            pbar.set_postfix(done=done, failed=failed, skipped=skipped)
        except Exception as exc:
            failed += 1
            pbar.set_postfix(done=done, failed=failed, skipped=skipped)
            print(f"[Warn] Failed {ep_path}: {exc}")
            if args.fail_fast:
                raise

    pbar.close()
    print(f"[Done] total={len(episodes)} done={done} failed={failed} skipped={skipped}")
    print(f"[Out] {out_dir.resolve()}")


if __name__ == "__main__":
    main()
