#!/usr/bin/env python3
"""
Batch-convert world-frame FK EE poses to top-camera OpenCV frame.

This script reads T_world_cam_cv from a camera config JSON (default:
dik_solver_workflow/output/top_camera_config_runtime_cv.json) and transforms
pose8 fields in each episode JSON.

By default it transforms these prefixes (if present):
  - observation.ee_pose_fk_state
  - action.ee_pose_fk

For each transformed prefix "<p>", it writes:
  - <p>_cam_cv.left
  - <p>_cam_cv.right
  - <p>_cam_cv

Pose format is pose8 per arm:
  [x, y, z, q0, q1, q2, q3, gripper]
Only xyz + quaternion are transformed. gripper scalar is copied unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm


def _fmt(x: float) -> float:
    return float(f"{x:.12g}")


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
            raise ValueError(f"Empty 'frames' list: {src}")
        return frames
    raise ValueError(f"Unsupported episode JSON structure: {src}")


def _mat4_from_any(x: Any, label: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"{label} must be 4x4, got shape={arr.shape}")
    return arr


def _is_row_vector_style(T: np.ndarray) -> bool:
    # Row-vector style often appears as:
    #   [ R 0 ]
    #   [ t 1 ]
    return (
        abs(float(T[3, 3]) - 1.0) < 1e-9
        and float(np.linalg.norm(T[3, :3])) > 1e-9
        and float(np.linalg.norm(T[:3, 3])) < 1e-9
    )


def _load_T_world_cam_cv(camera_cfg_path: Path) -> tuple[np.ndarray, str]:
    cfg = _load_json(camera_cfg_path)

    T_raw = None
    layout = "column-vector standard"
    if isinstance(cfg, dict):
        for k in ["T_world_cam_cv", "T_world_camera_cv", "T_world_camera", "T_world_cam"]:
            if k in cfg:
                T_raw = cfg[k]
                break
        if T_raw is None and isinstance(cfg.get("world_to_camera_source"), dict):
            w2c = cfg["world_to_camera_source"]
            for k in ["T_world_cam_cv", "T_world_camera_cv", "T_world_camera", "T_world_cam"]:
                if k in w2c:
                    T_raw = w2c[k]
                    break
    if T_raw is None:
        raise KeyError(
            f"No T_world_cam_cv-like key in camera config: {camera_cfg_path}"
        )

    T = _mat4_from_any(T_raw, "T_world_cam_cv")
    if _is_row_vector_style(T):
        T = T.T
        layout = "row-vector style in file (transposed to column-vector standard)"
    return T, layout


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
    return _quat_wxyz_to_rot(np.array([w, x, y, z], dtype=np.float64))


def _rot_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    quat = np.asarray([qx, qy, qz, qw], dtype=np.float64)
    n = float(np.linalg.norm(quat))
    if n < 1e-12:
        return np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return quat / n


def _quat_xyzw_to_order(q_xyzw: np.ndarray, quat_order: str) -> list[float]:
    x, y, z, w = np.asarray(q_xyzw, dtype=np.float64).reshape(4).tolist()
    if quat_order == "xyzw":
        return [_fmt(x), _fmt(y), _fmt(z), _fmt(w)]
    if quat_order == "wxyz":
        return [_fmt(w), _fmt(x), _fmt(y), _fmt(z)]
    raise ValueError(f"Unsupported quat order: {quat_order}")


def _pose8_to_transform(pose8: list[float], quat_order: str) -> np.ndarray:
    v = np.asarray(pose8, dtype=np.float64).reshape(-1)
    if v.size != 8:
        raise ValueError(f"Expected 8D pose8, got {v.size}")
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = v[:3]
    q = v[3:7]
    if quat_order == "wxyz":
        T[:3, :3] = _quat_wxyz_to_rot(q)
    elif quat_order == "xyzw":
        T[:3, :3] = _quat_xyzw_to_rot(q)
    else:
        raise ValueError(f"Unsupported quat order: {quat_order}")
    return T


def _transform_to_pose8(T: np.ndarray, gripper: float, quat_order: str) -> list[float]:
    pos = [_fmt(float(v)) for v in T[:3, 3].tolist()]
    q_xyzw = _rot_to_quat_xyzw(T[:3, :3])
    return pos + _quat_xyzw_to_order(q_xyzw, quat_order) + [_fmt(float(gripper))]


def _discover_episode_jsons(input_dir: Path, pattern: str) -> list[Path]:
    return sorted([p for p in input_dir.rglob(pattern) if p.is_file()])


def _extract_pose8_pair(frame: dict[str, Any], key_prefix: str) -> tuple[list[float], list[float]]:
    left_key = f"{key_prefix}.left"
    right_key = f"{key_prefix}.right"
    if left_key in frame and right_key in frame:
        left = np.asarray(frame[left_key], dtype=np.float64).reshape(-1)
        right = np.asarray(frame[right_key], dtype=np.float64).reshape(-1)
        if left.size != 8 or right.size != 8:
            raise ValueError(f"Expected 8D poses for {left_key}/{right_key}")
        return left.tolist(), right.tolist()

    if key_prefix in frame:
        both = np.asarray(frame[key_prefix], dtype=np.float64).reshape(-1)
        if both.size != 16:
            raise ValueError(f"Expected 16D combined pose at '{key_prefix}', got {both.size}")
        return both[:8].tolist(), both[8:16].tolist()

    raise KeyError(f"Missing pose key: '{key_prefix}' (or split left/right keys)")


def _frame_has_pose_prefix(frame: dict[str, Any], key_prefix: str) -> bool:
    return (
        (f"{key_prefix}.left" in frame and f"{key_prefix}.right" in frame)
        or (key_prefix in frame)
    )


def _convert_world_pose8_to_cam_cv(
    pose8_world: list[float],
    T_cam_cv_world: np.ndarray,
    in_quat_order: str,
    out_quat_order: str,
) -> list[float]:
    T_world_obj = _pose8_to_transform(pose8_world, quat_order=in_quat_order)
    T_cam_obj = T_cam_cv_world @ T_world_obj
    return _transform_to_pose8(T_cam_obj, float(pose8_world[7]), quat_order=out_quat_order)


def _pose8_get_quat_wxyz(pose8: list[float], quat_order: str) -> np.ndarray:
    q = np.asarray(pose8[3:7], dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError(f"pose8 quaternion must have 4 values, got {q.size}")
    if quat_order == "wxyz":
        out = q
    elif quat_order == "xyzw":
        x, y, z, w = q.tolist()
        out = np.asarray([w, x, y, z], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported quat order: {quat_order}")
    n = float(np.linalg.norm(out))
    if n < 1e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return out / n


def _pose8_set_quat_wxyz(pose8: list[float], quat_wxyz: np.ndarray, quat_order: str) -> list[float]:
    out = [float(v) for v in pose8]
    qw, qx, qy, qz = np.asarray(quat_wxyz, dtype=np.float64).reshape(4).tolist()
    if quat_order == "wxyz":
        out[3:7] = [_fmt(qw), _fmt(qx), _fmt(qy), _fmt(qz)]
    elif quat_order == "xyzw":
        out[3:7] = [_fmt(qx), _fmt(qy), _fmt(qz), _fmt(qw)]
    else:
        raise ValueError(f"Unsupported quat order: {quat_order}")
    return out


def _align_pose8_quaternion_sign(
    pose8: list[float],
    prev_quat_wxyz: np.ndarray | None,
    quat_order: str,
) -> tuple[list[float], np.ndarray]:
    q_cur = _pose8_get_quat_wxyz(pose8, quat_order=quat_order)
    if prev_quat_wxyz is not None and float(np.dot(prev_quat_wxyz, q_cur)) < 0.0:
        q_cur = -q_cur
        pose8 = _pose8_set_quat_wxyz(pose8, q_cur, quat_order=quat_order)
    return pose8, q_cur


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Transform world-frame FK EE poses to top-camera OpenCV frame using "
            "T_world_cam_cv from camera config JSON."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to lehome-challenge root.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory to recursively search for episode JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for converted JSON files.",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="episode_*.json",
        help="Filename pattern to match recursively under --input-dir.",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_with_camera_cv",
        help="Suffix added to output filename stem.",
    )
    parser.add_argument(
        "--camera-config-json",
        type=Path,
        default=Path("dik_solver_workflow/output/top_camera_config_runtime_cv.json"),
        help="Camera config JSON containing T_world_cam_cv (or T_world_camera).",
    )
    parser.add_argument(
        "--input-prefixes",
        type=str,
        default="observation.ee_pose_fk_state,action.ee_pose_fk",
        help=(
            "Comma-separated pose prefixes to transform. "
            "Examples: observation.ee_pose_fk_state,action.ee_pose_fk"
        ),
    )
    parser.add_argument(
        "--pose-quat-order-world",
        type=str,
        default="wxyz",
        choices=["wxyz", "xyzw"],
        help="Quaternion order currently used in input world-frame pose8.",
    )
    parser.add_argument(
        "--pose-quat-order-out",
        type=str,
        default="wxyz",
        choices=["wxyz", "xyzw"],
        help="Quaternion order for output camera-frame pose8.",
    )
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--fail-fast", action="store_true", default=False)
    parser.add_argument(
        "--out-stats-json",
        type=Path,
        default=None,
        help="Optional path for batch stats JSON.",
    )
    return parser


def _out_path_for_episode(ep: Path, input_root: Path, output_root: Path, suffix: str) -> Path:
    rel = ep.relative_to(input_root)
    out_name = f"{ep.stem}{suffix}.json"
    return (output_root / rel.parent / out_name).resolve()


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    input_dir = _resolve_path(args.input_dir, project_root)
    output_dir = _resolve_path(args.output_dir, project_root)
    camera_cfg_path = _resolve_path(args.camera_config_json, project_root)
    out_stats_json = _resolve_path(
        args.out_stats_json
        or (output_dir / "augment_action_from_ik_and_obs_fk_to_camera_cv_stats.json"),
        project_root,
    )

    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not camera_cfg_path.exists():
        raise FileNotFoundError(f"camera_config_json not found: {camera_cfg_path}")

    input_prefixes = [s.strip() for s in args.input_prefixes.split(",") if s.strip()]
    if not input_prefixes:
        raise ValueError("--input-prefixes cannot be empty.")

    T_world_cam_cv, matrix_layout_note = _load_T_world_cam_cv(camera_cfg_path)
    T_cam_cv_world = np.linalg.inv(T_world_cam_cv)

    episodes = _discover_episode_jsons(input_dir, args.glob)
    if not episodes:
        raise RuntimeError(f"No episodes matched '{args.glob}' under {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    done = 0
    skipped = 0
    failed = 0
    failed_items: list[dict[str, Any]] = []

    pbar = tqdm(episodes, desc="World->Camera(OpenCV) FK pose augmentation", unit="episode")
    for ep_path in pbar:
        out_path = _out_path_for_episode(ep_path, input_dir, output_dir, args.suffix)
        if out_path.exists() and not args.overwrite:
            skipped += 1
            pbar.set_postfix(done=done, failed=failed, skipped=skipped)
            continue

        try:
            obj = _load_json(ep_path)
            frames = _extract_frames(obj, src=str(ep_path))
            prev_quat_wxyz: dict[tuple[str, str], np.ndarray] = {}

            out_frames: list[dict[str, Any]] = []
            for fi, fr in enumerate(frames):
                out_fr = dict(fr)
                transformed_any = False

                for prefix in input_prefixes:
                    if not _frame_has_pose_prefix(fr, prefix):
                        continue
                    left_world, right_world = _extract_pose8_pair(fr, key_prefix=prefix)
                    left_cam = _convert_world_pose8_to_cam_cv(
                        left_world,
                        T_cam_cv_world=T_cam_cv_world,
                        in_quat_order=args.pose_quat_order_world,
                        out_quat_order=args.pose_quat_order_out,
                    )
                    right_cam = _convert_world_pose8_to_cam_cv(
                        right_world,
                        T_cam_cv_world=T_cam_cv_world,
                        in_quat_order=args.pose_quat_order_world,
                        out_quat_order=args.pose_quat_order_out,
                    )

                    key_left = (prefix, "left")
                    key_right = (prefix, "right")
                    left_cam, q_left = _align_pose8_quaternion_sign(
                        pose8=left_cam,
                        prev_quat_wxyz=prev_quat_wxyz.get(key_left),
                        quat_order=args.pose_quat_order_out,
                    )
                    right_cam, q_right = _align_pose8_quaternion_sign(
                        pose8=right_cam,
                        prev_quat_wxyz=prev_quat_wxyz.get(key_right),
                        quat_order=args.pose_quat_order_out,
                    )
                    prev_quat_wxyz[key_left] = q_left
                    prev_quat_wxyz[key_right] = q_right

                    out_prefix = f"{prefix}_cam_cv"
                    out_fr[f"{out_prefix}.left"] = left_cam
                    out_fr[f"{out_prefix}.right"] = right_cam
                    out_fr[out_prefix] = left_cam + right_cam
                    transformed_any = True

                if not transformed_any:
                    raise KeyError(
                        f"Frame {fi}: none of input prefixes found: {input_prefixes}"
                    )
                out_frames.append(out_fr)

            if isinstance(obj, list):
                out_obj: Any = out_frames
            else:
                out_obj = dict(obj)
                out_obj["frames"] = out_frames
                out_obj["camera_cv_append_meta"] = {
                    "source_episode_json": str(ep_path.resolve()),
                    "camera_config_json": str(camera_cfg_path.resolve()),
                    "camera_frame": "opencv_optical",
                    "camera_axes": {"x": "right", "y": "down", "z": "forward"},
                    "matrix_layout_note": matrix_layout_note,
                    "T_world_cam_cv": [[float(v) for v in row] for row in T_world_cam_cv.tolist()],
                    "T_cam_cv_world": [[float(v) for v in row] for row in T_cam_cv_world.tolist()],
                    "input_pose_quat_order_world": args.pose_quat_order_world,
                    "output_pose_quat_order_camera_cv": args.pose_quat_order_out,
                    "quaternion_sign_continuity_enforced": True,
                    "quaternion_sign_continuity_method": "if dot(q_prev, q_cur) < 0, use -q_cur",
                    "input_prefixes": input_prefixes,
                    "added_prefixes": [f"{p}_cam_cv" for p in input_prefixes],
                }

            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
            done += 1
            pbar.set_postfix(done=done, failed=failed, skipped=skipped)
        except Exception as exc:
            failed += 1
            failed_items.append({"episode_json": str(ep_path.resolve()), "error": str(exc)})
            pbar.set_postfix(done=done, failed=failed, skipped=skipped)
            if args.fail_fast:
                raise

    pbar.close()

    stats_obj = {
        "metadata": {
            "input_dir": str(input_dir.resolve()),
            "output_dir": str(output_dir.resolve()),
            "glob": args.glob,
            "suffix": args.suffix,
            "camera_config_json": str(camera_cfg_path.resolve()),
            "matrix_layout_note": matrix_layout_note,
            "pose_quat_order_world": args.pose_quat_order_world,
            "pose_quat_order_out": args.pose_quat_order_out,
            "quaternion_sign_continuity_enforced": True,
            "quaternion_sign_continuity_method": "if dot(q_prev, q_cur) < 0, use -q_cur",
            "input_prefixes": input_prefixes,
            "added_prefixes": [f"{p}_cam_cv" for p in input_prefixes],
            "T_world_cam_cv": [[float(v) for v in row] for row in T_world_cam_cv.tolist()],
            "T_cam_cv_world": [[float(v) for v in row] for row in T_cam_cv_world.tolist()],
        },
        "summary": {
            "episodes_matched": len(episodes),
            "episodes_succeeded": done,
            "episodes_failed": failed,
            "episodes_skipped": skipped,
        },
        "failed": failed_items,
    }
    out_stats_json.parent.mkdir(parents=True, exist_ok=True)
    out_stats_json.write_text(json.dumps(stats_obj, indent=2), encoding="utf-8")

    print(f"[Done] Matched={len(episodes)} Succeeded={done} Failed={failed} Skipped={skipped}")
    print(f"[Out] stats_json={out_stats_json.resolve()}")
    print(f"[Out] output_dir={output_dir.resolve()}")


if __name__ == "__main__":
    main()
