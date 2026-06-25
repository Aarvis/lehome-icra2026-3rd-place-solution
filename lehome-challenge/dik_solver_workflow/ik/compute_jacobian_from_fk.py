#!/usr/bin/env python3
"""
Compute geometric Jacobian matrices directly from fk_from_usd_common.json.

This script uses only the FK reconstruction data:
- base transforms
- ordered chain joint names
- per-joint static transforms and axis/type

It outputs per-arm:
- T_world_ee (4x4)
- J_spatial_6xn = [Jv; Jw]
- J_position_3xn
- J_angular_3xn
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


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object at {path}, got {type(obj)}")
    return obj


def _parse_csv_floats(text: str | None) -> np.ndarray | None:
    if text is None:
        return None
    vals = [s.strip() for s in text.split(",") if s.strip()]
    if not vals:
        return None
    return np.asarray([float(v) for v in vals], dtype=np.float64)


def _q_map_from_state(
    state_vec: np.ndarray,
    chain_joint_names: list[str],
    dataset_joint_order: list[str],
    arm: str,
    state_unit: str,
) -> dict[str, float]:
    dof = len(dataset_joint_order)
    if state_vec.size < 2 * dof:
        raise ValueError(
            f"state has {state_vec.size} values; expected at least {2 * dof} for two-arm state."
        )

    if arm == "left":
        arm_state = state_vec[:dof].copy()
    elif arm == "right":
        arm_state = state_vec[dof : 2 * dof].copy()
    else:
        raise ValueError(f"Unsupported arm: {arm}")

    if state_unit == "deg":
        arm_state = np.deg2rad(arm_state)

    name_to_idx = {name: i for i, name in enumerate(dataset_joint_order)}
    missing = [n for n in chain_joint_names if n not in name_to_idx]
    if missing:
        raise ValueError(
            f"dataset_joint_order missing required chain joints: {missing}. "
            f"dataset_joint_order={dataset_joint_order}"
        )
    return {jn: float(arm_state[name_to_idx[jn]]) for jn in chain_joint_names}


def _q_map_from_chain_vector(
    q_vec: np.ndarray,
    chain_joint_names: list[str],
    state_unit: str,
) -> dict[str, float]:
    if q_vec.size != len(chain_joint_names):
        raise ValueError(
            f"q vector length mismatch: got {q_vec.size}, expected {len(chain_joint_names)} "
            f"for chain {chain_joint_names}"
        )
    q = np.asarray(q_vec, dtype=np.float64).copy()
    if state_unit == "deg":
        q = np.deg2rad(q)
    return {jn: float(q[i]) for i, jn in enumerate(chain_joint_names)}


def _compute_fk_and_jacobian(
    T_world_base: np.ndarray,
    chain_joint_names: list[str],
    joint_transforms: dict[str, dict[str, Any]],
    joint_name_to_q: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
    - T_world_ee: (4,4)
    - J_spatial: (6,n) with top=linear, bottom=angular
    """
    T = T_world_base.copy()
    n = len(chain_joint_names)

    joint_types: list[str] = []
    joint_axis_world: list[np.ndarray] = []
    joint_origin_world: list[np.ndarray] = []

    for jn in chain_joint_names:
        rec = joint_transforms[jn]
        T_parent_joint = _mat_from_json(rec["T_parent_joint_static"])
        T_joint_child = _mat_from_json(rec["T_joint_child_static"])
        axis_joint = np.asarray(rec.get("axis_joint_frame", [0.0, 0.0, 1.0]), dtype=np.float64)
        if np.linalg.norm(axis_joint) < 1e-12:
            axis_joint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis_joint = _normalize(axis_joint)

        # Move to joint frame first: axis/origin are defined here.
        T = T @ T_parent_joint
        R_world_joint = T[:3, :3]
        o_world_joint = T[:3, 3].copy()
        z_world = R_world_joint @ axis_joint

        joint_types.append(str(rec.get("type", "revolute")).lower())
        joint_axis_world.append(z_world)
        joint_origin_world.append(o_world_joint)

        q = float(joint_name_to_q[jn])
        T_motion = _motion_matrix(str(rec.get("type", "revolute")), axis_joint.tolist(), q)
        T = T @ T_motion @ T_joint_child

    T_world_ee = T
    p_ee = T_world_ee[:3, 3].copy()

    J = np.zeros((6, n), dtype=np.float64)
    for i in range(n):
        jt = joint_types[i]
        z = joint_axis_world[i]
        o = joint_origin_world[i]
        if jt == "revolute":
            J[:3, i] = np.cross(z, p_ee - o)
            J[3:, i] = z
        elif jt == "prismatic":
            J[:3, i] = z
            J[3:, i] = 0.0
        else:
            J[:3, i] = 0.0
            J[3:, i] = 0.0

    return T_world_ee, J


def _matrix_to_list(mat: np.ndarray) -> list[list[float]]:
    return [[_fmt(float(v)) for v in row] for row in mat.tolist()]


def _vector_to_list(vec: np.ndarray) -> list[float]:
    return [_fmt(float(v)) for v in vec.tolist()]


def _make_arm_payload(
    arm: str,
    fk_data: dict[str, Any],
    q_map: dict[str, float],
) -> dict[str, Any]:
    chain_joint_names = list(fk_data["ordered_chains"]["ordered_joint_names_to_ee"])
    T_world_base = _mat_from_json(fk_data["base_setup"][f"{arm}_arm_base_world"]["T_world_base"])
    joint_transforms = dict(fk_data["joint_transforms"])

    T_world_ee, J = _compute_fk_and_jacobian(
        T_world_base=T_world_base,
        chain_joint_names=chain_joint_names,
        joint_transforms=joint_transforms,
        joint_name_to_q=q_map,
    )

    return {
        "chain_joint_names": chain_joint_names,
        "joint_values_rad": {jn: _fmt(float(q_map[jn])) for jn in chain_joint_names},
        "T_world_ee": _matrix_to_list(T_world_ee),
        "J_spatial_6xn": _matrix_to_list(J),
        "J_position_3xn": _matrix_to_list(J[:3, :]),
        "J_angular_3xn": _matrix_to_list(J[3:, :]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute left/right geometric Jacobian from fk_from_usd_common.json."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to lehome-challenge root.",
    )
    parser.add_argument(
        "--fk-json",
        type=Path,
        default=None,
        help="Path to fk_from_usd_common*.json (default: dik_solver_workflow/output/fk_from_usd_common.json).",
    )
    parser.add_argument(
        "--arm",
        type=str,
        default="both",
        choices=["left", "right", "both"],
        help="Which arm(s) to compute.",
    )
    parser.add_argument(
        "--left-q",
        type=str,
        default=None,
        help="Comma-separated left-arm chain joint values in chain order (rad by default).",
    )
    parser.add_argument(
        "--right-q",
        type=str,
        default=None,
        help="Comma-separated right-arm chain joint values in chain order (rad by default).",
    )
    parser.add_argument(
        "--state",
        type=str,
        default=None,
        help=(
            "Optional comma-separated full two-arm observation.state vector. "
            "If provided, chain joint values are read from this vector using --dataset-joint-order."
        ),
    )
    parser.add_argument(
        "--dataset-joint-order",
        type=str,
        default=",".join(DEFAULT_DATASET_JOINT_ORDER),
        help=(
            "Comma-separated per-arm order for values in --state. "
            "Default: shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper"
        ),
    )
    parser.add_argument(
        "--state-unit",
        type=str,
        default="rad",
        choices=["rad", "deg"],
        help="Unit for --state / --left-q / --right-q.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path. If omitted, prints JSON to stdout.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    fk_path = (args.fk_json or (project_root / "dik_solver_workflow" / "output" / "fk_from_usd_common.json")).resolve()
    if not fk_path.exists():
        raise FileNotFoundError(f"FK JSON not found: {fk_path}")

    fk_data = _load_json(fk_path)
    chain_joint_names = list(fk_data["ordered_chains"]["ordered_joint_names_to_ee"])
    if not chain_joint_names:
        raise ValueError("FK JSON chain is empty.")

    dataset_joint_order = [s.strip() for s in args.dataset_joint_order.split(",") if s.strip()]
    if not dataset_joint_order:
        raise ValueError("dataset_joint_order is empty.")

    state_vec = _parse_csv_floats(args.state)
    left_q_in = _parse_csv_floats(args.left_q)
    right_q_in = _parse_csv_floats(args.right_q)

    def _arm_q_map(which: str) -> dict[str, float]:
        if state_vec is not None:
            return _q_map_from_state(
                state_vec=state_vec,
                chain_joint_names=chain_joint_names,
                dataset_joint_order=dataset_joint_order,
                arm=which,
                state_unit=args.state_unit,
            )
        q_in = left_q_in if which == "left" else right_q_in
        if q_in is None:
            q_in = np.zeros(len(chain_joint_names), dtype=np.float64)
        return _q_map_from_chain_vector(
            q_vec=q_in,
            chain_joint_names=chain_joint_names,
            state_unit=args.state_unit,
        )

    payload: dict[str, Any] = {
        "metadata": {
            "source_fk_json": str(fk_path),
            "arm": args.arm,
            "state_unit_input": args.state_unit,
            "jacobian_definition": "J_spatial_6xn = [Jv; Jw], with task twist [vx,vy,vz,wx,wy,wz]",
            "note": "Computed from FK transform blocks only (no Isaac simulator state required).",
        }
    }

    if args.arm in {"left", "both"}:
        payload["left"] = _make_arm_payload("left", fk_data, _arm_q_map("left"))
    if args.arm in {"right", "both"}:
        payload["right"] = _make_arm_payload("right", fk_data, _arm_q_map("right"))

    text = json.dumps(payload, indent=2)
    if args.out is None:
        print(text)
        return

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"[OK] Wrote Jacobian payload: {out_path}")


if __name__ == "__main__":
    main()
