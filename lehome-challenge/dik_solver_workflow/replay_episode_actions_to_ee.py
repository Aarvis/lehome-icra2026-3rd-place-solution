#!/usr/bin/env python3
"""
Replay an episode JSON offline using observation.state joint values and compute EE poses per frame.

Inputs:
- episode_*.json (list-of-frames or columnar dict style)
- fk_from_usd_common.json produced by build_fk_from_usd_common.py

Output:
- JSON with per-frame left/right end-effector poses in world frame.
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


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _fmt(x: float) -> float:
    return float(f"{x:.12g}")


def _mat_from_json(rows: list[list[float]]) -> np.ndarray:
    arr = np.array(rows, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got shape={arr.shape}")
    return arr


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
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
    axis = np.array(axis_joint if axis_joint else [0.0, 0.0, 1.0], dtype=np.float64)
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
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S

    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    q = q / n
    return [_fmt(float(v)) for v in q.tolist()]


def _quat_xyzw_to_order(quat_xyzw: list[float], quat_order: str) -> list[float]:
    if quat_order == "xyzw":
        return [_fmt(float(v)) for v in quat_xyzw]
    if quat_order == "wxyz":
        return [_fmt(float(v)) for v in [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]]
    raise ValueError(f"Unsupported quat_order: {quat_order}")


def _extract_frames(dataset_obj: Any) -> list[dict[str, Any]]:
    # Common format in this repo: list[frame_dict]
    if isinstance(dataset_obj, list):
        frames = []
        for i, item in enumerate(dataset_obj):
            if not isinstance(item, dict):
                raise ValueError(f"Frame {i} is not an object/dict.")
            state = item.get("observation.state")
            if state is None:
                raise ValueError(f"Frame {i} missing 'observation.state'.")
            state_arr = np.asarray(state, dtype=np.float64).reshape(-1)
            frame_payload = {
                "frame_index": int(item.get("frame_index", i)),
                "timestamp": float(item.get("timestamp", i)),
                "state": state_arr.tolist(),
            }
            if "action" in item:
                action_arr = np.asarray(item["action"], dtype=np.float64).reshape(-1)
                frame_payload["action"] = action_arr.tolist()
            frames.append(frame_payload)
        return frames

    # Columnar fallback: {"observation.state":[...], "frame_index":[...], "timestamp":[...]}
    if isinstance(dataset_obj, dict):
        if "observation.state" not in dataset_obj:
            raise ValueError("Columnar dataset missing 'observation.state'.")
        raw_state = np.asarray(dataset_obj["observation.state"], dtype=np.float64).reshape(-1)

        frame_index = dataset_obj.get("frame_index")
        timestamp = dataset_obj.get("timestamp")

        if isinstance(frame_index, list) and frame_index:
            n = len(frame_index)
            dof = int(raw_state.size / n)
            if dof * n != raw_state.size:
                raise ValueError("Cannot infer observation.state DoF from columnar data.")
            state_2d = raw_state.reshape(n, dof)

            action_2d = None
            if "action" in dataset_obj:
                raw_action = np.asarray(dataset_obj["action"], dtype=np.float64).reshape(-1)
                action_dof = int(raw_action.size / n)
                if action_dof * n == raw_action.size:
                    action_2d = raw_action.reshape(n, action_dof)

            out = []
            for i in range(n):
                ts = float(timestamp[i]) if isinstance(timestamp, list) and i < len(timestamp) else float(i)
                payload = {
                    "frame_index": int(frame_index[i]),
                    "timestamp": ts,
                    "state": state_2d[i].tolist(),
                }
                if action_2d is not None:
                    payload["action"] = action_2d[i].tolist()
                out.append(payload)
            return out

        raise ValueError("Unsupported columnar dataset format: missing usable frame_index list.")

    raise ValueError("Unsupported episode JSON structure.")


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


def run_replay(
    fk_data: dict[str, Any],
    episode_frames: list[dict[str, Any]],
    dataset_joint_order: list[str],
    state_unit: str,
    fk_quat_order: str,
) -> dict[str, Any]:
    if state_unit not in {"rad", "deg"}:
        raise ValueError("state_unit must be one of: rad, deg")
    if fk_quat_order not in {"xyzw", "wxyz"}:
        raise ValueError("fk_quat_order must be one of: xyzw, wxyz")

    chain_joint_names = list(fk_data["ordered_chains"]["ordered_joint_names_to_ee"])
    if len(chain_joint_names) not in {5, 6}:
        raise ValueError(
            f"Expected 5 or 6 actuated joints in chain-to-EE for SO101, got {len(chain_joint_names)}"
        )

    T_world_base_left = _mat_from_json(fk_data["base_setup"]["left_arm_base_world"]["T_world_base"])
    T_world_base_right = _mat_from_json(fk_data["base_setup"]["right_arm_base_world"]["T_world_base"])
    joint_transforms = dict(fk_data["joint_transforms"])

    # Map expected action vector indices from dataset order.
    name_to_idx = {name: i for i, name in enumerate(dataset_joint_order)}
    missing_names = [n for n in chain_joint_names + ["gripper"] if n not in name_to_idx]
    if missing_names:
        raise ValueError(
            f"dataset_joint_order missing required names: {missing_names}. "
            f"Got: {dataset_joint_order}"
        )

    out_frames: list[dict[str, Any]] = []
    for i, frame in enumerate(episode_frames):
        state = np.asarray(frame["state"], dtype=np.float64).reshape(-1)
        if state.size < 12:
            raise ValueError(f"Frame {i} observation.state has {state.size} values, expected at least 12.")

        left_state = state[:6].copy()
        right_state = state[6:12].copy()
        if state_unit == "deg":
            left_state = np.deg2rad(left_state)
            right_state = np.deg2rad(right_state)

        left_map = {n: float(left_state[name_to_idx[n]]) for n in chain_joint_names}
        right_map = {n: float(right_state[name_to_idx[n]]) for n in chain_joint_names}
        left_gripper = float(left_state[name_to_idx["gripper"]])
        right_gripper = float(right_state[name_to_idx["gripper"]])

        T_left = _compute_ee_transform(T_world_base_left, chain_joint_names, joint_transforms, left_map)
        T_right = _compute_ee_transform(T_world_base_right, chain_joint_names, joint_transforms, right_map)

        payload = {
            "frame_index": int(frame["frame_index"]),
            "timestamp": _fmt(float(frame["timestamp"])),
            "observation.state": [_fmt(float(v)) for v in state.tolist()],
            "left_ee_pose_world": _pose8_from_transform(T_left, left_gripper, fk_quat_order),
            "right_ee_pose_world": _pose8_from_transform(T_right, right_gripper, fk_quat_order),
            "left_T_world_ee": [[_fmt(float(v)) for v in row] for row in T_left.tolist()],
            "right_T_world_ee": [[_fmt(float(v)) for v in row] for row in T_right.tolist()],
        }
        if "action" in frame:
            payload["action"] = [_fmt(float(v)) for v in np.asarray(frame["action"], dtype=np.float64).tolist()]
        out_frames.append(payload)

    return {
        "metadata": {
            "description": "Episode replay EE poses computed from observation.state values and FK matrices",
            "joint_source": "observation.state",
            "state_unit_input": state_unit,
            "fk_quaternion_order_output": fk_quat_order,
            "dataset_joint_order_per_arm": dataset_joint_order,
            "chain_joints_to_ee": chain_joint_names,
            "ee_link_name": fk_data["ordered_chains"]["ee_link_name"],
        },
        "frames": out_frames,
    }


def _default_paths(project_root: Path) -> tuple[Path, Path, Path]:
    workflow = project_root / "dik_solver_workflow" / "output"
    dataset_path = project_root / "Datasets" / "episode_200.json"
    fk_path = workflow / "fk_from_usd_common.json"
    out_path = workflow / "episode_200_replay_ee.json"
    return dataset_path, fk_path, out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay episode observation.state values and compute world-frame EE poses per timestep."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to lehome-challenge root.",
    )
    parser.add_argument(
        "--episode-json",
        type=Path,
        default=None,
        help="Path to episode JSON (default: Datasets/episode_200.json).",
    )
    parser.add_argument(
        "--fk-json",
        type=Path,
        default=None,
        help="Path to fk_from_usd_common.json.",
    )
    parser.add_argument(
        "--state-unit",
        type=str,
        default="rad",
        choices=["rad", "deg"],
        help="Unit of observation.state values in episode JSON.",
    )
    parser.add_argument(
        "--dataset-joint-order",
        type=str,
        default=",".join(DEFAULT_DATASET_JOINT_ORDER),
        help=(
            "Comma-separated per-arm order for observation.state vectors. "
            "Default: shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper"
        ),
    )
    parser.add_argument(
        "--fk-quat-order",
        type=str,
        default="wxyz",
        choices=["xyzw", "wxyz"],
        help="Quaternion order for FK EE outputs. Use wxyz to match raw Isaac sim tensors.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    dataset_default, fk_default, out_default = _default_paths(project_root)

    episode_path = (args.episode_json or dataset_default).resolve()
    fk_path = (args.fk_json or fk_default).resolve()
    out_path = (args.out or out_default).resolve()

    if not episode_path.exists():
        raise FileNotFoundError(f"Episode JSON not found: {episode_path}")
    if not fk_path.exists():
        raise FileNotFoundError(
            f"FK JSON not found: {fk_path}. Run build_fk_from_usd_common.py first."
        )

    dataset_joint_order = [s.strip() for s in args.dataset_joint_order.split(",") if s.strip()]
    if len(dataset_joint_order) != 6:
        raise ValueError(
            f"dataset_joint_order must contain 6 names per arm, got {len(dataset_joint_order)}."
        )

    episode_data = _load_json(episode_path)
    frames = _extract_frames(episode_data)
    fk_data = _load_json(fk_path)

    result = run_replay(
        fk_data=fk_data,
        episode_frames=frames,
        dataset_joint_order=dataset_joint_order,
        state_unit=args.state_unit,
        fk_quat_order=args.fk_quat_order,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"[OK] Replayed {len(frames)} frames and wrote EE output to: {out_path}")


if __name__ == "__main__":
    main()
