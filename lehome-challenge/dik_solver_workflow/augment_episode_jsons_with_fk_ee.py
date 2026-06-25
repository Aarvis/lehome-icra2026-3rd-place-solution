#!/usr/bin/env python3
"""
Offline FK augmentation for one or more episode JSON files.

For each frame, appends:
  - observation.ee_pose_fk_state.left
  - observation.ee_pose_fk_state.right
  - observation.ee_pose_fk_state
  - action.ee_pose_fk.left
  - action.ee_pose_fk.right
  - action.ee_pose_fk

No Isaac Sim runtime is required.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_DATASET_JOINT_ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def _fmt(x: float) -> float:
    return float(f"{x:.12g}")


def _mat_from_json(rows: list[list[float]]) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got shape={arr.shape}")
    return arr


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero vector.")
    return v / n


def _axis_angle_rot(axis: np.ndarray, q_rad: float) -> np.ndarray:
    u = _normalize(axis.astype(np.float64))
    ux, uy, uz = u
    c = math.cos(q_rad)
    s = math.sin(q_rad)
    v = 1.0 - c
    return np.array(
        [
            [ux * ux * v + c, ux * uy * v - uz * s, ux * uz * v + uy * s],
            [uy * ux * v + uz * s, uy * uy * v + c, uy * uz * v - ux * s],
            [uz * ux * v - uy * s, uz * uy * v + ux * s, uz * uz * v + c],
        ],
        dtype=np.float64,
    )


def _motion_matrix(joint_type: str, axis_joint: list[float], q_rad: float) -> np.ndarray:
    jt = (joint_type or "").lower()
    axis = np.asarray(axis_joint if axis_joint else [0.0, 0.0, 1.0], dtype=np.float64)
    if np.linalg.norm(axis) < 1e-12:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    T = np.eye(4, dtype=np.float64)
    if jt == "revolute":
        T[:3, :3] = _axis_angle_rot(axis, q_rad)
    elif jt == "prismatic":
        T[:3, 3] = _normalize(axis) * q_rad
    return T


def _rot_to_quat_xyzw(R: np.ndarray) -> list[float]:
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
    quat = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = float(np.linalg.norm(quat))
    if n < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return (quat / n).tolist()


def _quat_xyzw_to_order(quat_xyzw: list[float], quat_order: str) -> list[float]:
    x, y, z, w = quat_xyzw
    if quat_order == "xyzw":
        return [_fmt(x), _fmt(y), _fmt(z), _fmt(w)]
    if quat_order == "wxyz":
        return [_fmt(w), _fmt(x), _fmt(y), _fmt(z)]
    raise ValueError(f"Unsupported quat order: {quat_order}")


def _compute_ee_transform(
    T_world_base: np.ndarray,
    chain_joint_names: list[str],
    joint_transforms: dict[str, dict[str, Any]],
    joint_name_to_q: dict[str, float],
) -> np.ndarray:
    T = T_world_base.copy()
    for jn in chain_joint_names:
        rec = joint_transforms[jn]
        T_parent_joint = _mat_from_json(rec["T_parent_joint_static"])
        T_joint_child = _mat_from_json(rec["T_joint_child_static"])
        axis_joint = rec.get("axis_joint_frame", [0.0, 0.0, 1.0])
        q = float(joint_name_to_q[jn])
        T_motion = _motion_matrix(str(rec.get("type", "revolute")), axis_joint, q)
        T = T @ T_parent_joint @ T_motion @ T_joint_child
    return T


def _pose8_from_transform(T_world_ee: np.ndarray, gripper: float, quat_order: str) -> list[float]:
    pos = [_fmt(float(v)) for v in T_world_ee[:3, 3].tolist()]
    quat_xyzw = _rot_to_quat_xyzw(T_world_ee[:3, :3])
    quat_out = _quat_xyzw_to_order(quat_xyzw, quat_order)
    return pos + quat_out + [_fmt(float(gripper))]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_episode_frames(data: Any, src_label: str = "episode_json") -> list[dict[str, Any]]:
    if isinstance(data, list):
        if not data:
            raise ValueError(f"Episode json is empty: {src_label}")
        for i, frame in enumerate(data):
            if not isinstance(frame, dict):
                raise ValueError(f"Frame {i} is not a dict/object.")
        return data

    if isinstance(data, dict) and isinstance(data.get("frames"), list):
        frames = data["frames"]
        if not frames:
            raise ValueError(f"Episode json 'frames' is empty: {src_label}")
        return frames

    raise ValueError(
        f"Unsupported episode format: {src_label}. Expected list[dict] or dict with 'frames'."
    )


def _vec_from_frame(frame: dict[str, Any], key: str) -> np.ndarray:
    if key not in frame:
        raise KeyError(f"Frame missing key '{key}'. Keys: {list(frame.keys())}")
    vec = np.asarray(frame[key], dtype=np.float64).reshape(-1)
    if vec.size == 0:
        raise ValueError(f"Frame key '{key}' is empty.")
    return vec


def _compute_fk_ee_from_state(
    state_vec: np.ndarray,
    fk_data: dict[str, Any],
    dataset_joint_order: list[str],
    state_unit: str,
    fk_quat_order: str,
) -> tuple[list[float], list[float]]:
    chain_joint_names = list(fk_data["ordered_chains"]["ordered_joint_names_to_ee"])
    if len(chain_joint_names) not in {5, 6}:
        raise ValueError(
            f"Expected 5 or 6 actuated joints in chain-to-EE for SO101, got {len(chain_joint_names)}"
        )

    if state_vec.size < 12:
        raise ValueError(f"Input vector has {state_vec.size} values, expected at least 12")

    T_world_base_left = _mat_from_json(fk_data["base_setup"]["left_arm_base_world"]["T_world_base"])
    T_world_base_right = _mat_from_json(fk_data["base_setup"]["right_arm_base_world"]["T_world_base"])
    joint_transforms = dict(fk_data["joint_transforms"])

    name_to_idx = {name: i for i, name in enumerate(dataset_joint_order)}
    missing_names = [n for n in chain_joint_names + ["gripper"] if n not in name_to_idx]
    if missing_names:
        raise ValueError(
            f"dataset_joint_order missing required names: {missing_names}. "
            f"Got: {dataset_joint_order}"
        )

    left_state = np.asarray(state_vec[:6], dtype=np.float64).copy()
    right_state = np.asarray(state_vec[6:12], dtype=np.float64).copy()
    if state_unit == "deg":
        left_state = np.deg2rad(left_state)
        right_state = np.deg2rad(right_state)

    left_map = {n: float(left_state[name_to_idx[n]]) for n in chain_joint_names}
    right_map = {n: float(right_state[name_to_idx[n]]) for n in chain_joint_names}
    left_gripper = float(left_state[name_to_idx["gripper"]])
    right_gripper = float(right_state[name_to_idx["gripper"]])

    T_left = _compute_ee_transform(T_world_base_left, chain_joint_names, joint_transforms, left_map)
    T_right = _compute_ee_transform(T_world_base_right, chain_joint_names, joint_transforms, right_map)
    return (
        _pose8_from_transform(T_left, left_gripper, fk_quat_order),
        _pose8_from_transform(T_right, right_gripper, fk_quat_order),
    )


def _augment_frames_with_fk_only(
    frames: list[dict[str, Any]],
    fk_data: dict[str, Any],
    state_key: str,
    action_key: str,
    dataset_joint_order: list[str],
    state_unit: str,
    fk_quat_order: str,
) -> list[dict[str, Any]]:
    out_frames = [dict(f) for f in frames]
    for idx, fr in enumerate(frames):
        state_vec = _vec_from_frame(fr, state_key)
        action_vec = _vec_from_frame(fr, action_key)

        left_fk_pose8, right_fk_pose8 = _compute_fk_ee_from_state(
            state_vec=state_vec,
            fk_data=fk_data,
            dataset_joint_order=dataset_joint_order,
            state_unit=state_unit,
            fk_quat_order=fk_quat_order,
        )
        left_action_fk_pose8, right_action_fk_pose8 = _compute_fk_ee_from_state(
            state_vec=action_vec,
            fk_data=fk_data,
            dataset_joint_order=dataset_joint_order,
            state_unit=state_unit,
            fk_quat_order=fk_quat_order,
        )

        out_frames[idx]["observation.ee_pose_fk_state.left"] = left_fk_pose8
        out_frames[idx]["observation.ee_pose_fk_state.right"] = right_fk_pose8
        out_frames[idx]["observation.ee_pose_fk_state"] = left_fk_pose8 + right_fk_pose8
        out_frames[idx]["action.ee_pose_fk.left"] = left_action_fk_pose8
        out_frames[idx]["action.ee_pose_fk.right"] = right_action_fk_pose8
        out_frames[idx]["action.ee_pose_fk"] = left_action_fk_pose8 + right_action_fk_pose8
    return out_frames


def _resolve_path(path_like: Path, project_root: Path) -> Path:
    if path_like.is_absolute():
        return path_like.resolve()
    p1 = (Path.cwd() / path_like).resolve()
    if p1.exists():
        return p1
    # If user passed paths prefixed with repo dir name, strip that prefix.
    if path_like.parts and path_like.parts[0] == project_root.name:
        stripped = Path(*path_like.parts[1:]) if len(path_like.parts) > 1 else Path(".")
        return (project_root / stripped).resolve()
    return (project_root / path_like).resolve()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline FK augmentation for multiple episode JSON files. "
            "Adds observation.ee_pose_fk_state.* and action.ee_pose_fk.* fields."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to lehome-challenge root.",
    )
    parser.add_argument(
        "--episode-jsons",
        type=Path,
        nargs="+",
        required=True,
        help="One or more episode JSON files (same format as episode_200.json).",
    )
    parser.add_argument(
        "--fk-json",
        type=Path,
        default=None,
        help="Path to fk_from_usd_common.json (default: dik_solver_workflow/output/fk_from_usd_common.json).",
    )
    parser.add_argument("--action-key", type=str, default="action")
    parser.add_argument("--state-key", type=str, default="observation.state")
    parser.add_argument(
        "--state-unit",
        type=str,
        default="rad",
        choices=["rad", "deg"],
        help="Unit of observation.state/action values used in FK computation.",
    )
    parser.add_argument(
        "--dataset-joint-order",
        type=str,
        default=",".join(DEFAULT_DATASET_JOINT_ORDER),
        help=(
            "Comma-separated per-arm order for state/action vectors. "
            "Default: shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper"
        ),
    )
    parser.add_argument(
        "--fk-quat-order",
        type=str,
        default="wxyz",
        choices=["xyzw", "wxyz"],
        help="Quaternion order for FK EE outputs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for augmented files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite output JSONs if they already exist.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    fk_path = _resolve_path(
        args.fk_json or (project_root / "dik_solver_workflow" / "output" / "fk_from_usd_common.json"),
        project_root,
    )
    out_dir = _resolve_path(
        args.out_dir or (project_root / "dik_solver_workflow" / "output" / "episodes_with_fk_ee"),
        project_root,
    )
    if not fk_path.exists():
        raise FileNotFoundError(f"FK JSON not found: {fk_path}")

    dataset_joint_order = [s.strip() for s in args.dataset_joint_order.split(",") if s.strip()]
    if len(dataset_joint_order) != 6:
        raise ValueError(
            f"dataset_joint_order must contain 6 names per arm, got {len(dataset_joint_order)}."
        )

    fk_data = _load_json(fk_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0
    for ep in args.episode_jsons:
        ep_path = _resolve_path(ep, project_root)
        if not ep_path.exists():
            raise FileNotFoundError(f"Episode JSON not found: {ep_path}")

        out_path = (out_dir / f"{ep_path.stem}_with_fk_ee.json").resolve()
        if out_path.exists() and not args.overwrite:
            skipped += 1
            print(f"[Skip] Output exists (use --overwrite): {out_path}")
            continue

        episode_obj = _load_json(ep_path)
        frames = _extract_episode_frames(episode_obj, src_label=str(ep_path))
        augmented_frames = _augment_frames_with_fk_only(
            frames=frames,
            fk_data=fk_data,
            state_key=args.state_key,
            action_key=args.action_key,
            dataset_joint_order=dataset_joint_order,
            state_unit=args.state_unit,
            fk_quat_order=args.fk_quat_order,
        )

        if isinstance(episode_obj, list):
            out_payload: Any = augmented_frames
        else:
            out_payload = dict(episode_obj)
            out_payload["frames"] = augmented_frames
            out_payload["fk_ee_append_meta"] = {
                "source_episode_json": str(ep_path),
                "fk_json": str(fk_path),
                "note": (
                    "Offline FK-only augmentation from observation.state and action vectors. "
                    "No simulator replay was used."
                ),
                "action_key": args.action_key,
                "state_key": args.state_key,
                "state_unit": args.state_unit,
                "fk_quat_order_output": args.fk_quat_order,
                "added_keys": [
                    "observation.ee_pose_fk_state.left",
                    "observation.ee_pose_fk_state.right",
                    "observation.ee_pose_fk_state",
                    "action.ee_pose_fk.left",
                    "action.ee_pose_fk.right",
                    "action.ee_pose_fk",
                ],
                "dataset_joint_order_per_arm": dataset_joint_order,
            }

        out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        processed += 1
        print(f"[OK] Wrote augmented episode: {out_path}")

    print(
        f"[Done] Processed {processed} episode(s), skipped {skipped}, output_dir={out_dir}"
    )


if __name__ == "__main__":
    main()
