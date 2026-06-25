#!/usr/bin/env python3
"""
Damped Least Squares (DLS) IK solver using FK equations from fk_from_usd_common.json.

Update rule per iteration:
    dq = J^T (J J^T + lambda^2 I)^(-1) dx
    q_{k+1} = q_k + alpha * dq

where dx = [position_error_world; orientation_error_world].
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


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected object JSON at {path}, got {type(obj)}")
    return obj


def _parse_csv_floats(text: str | None) -> np.ndarray | None:
    if text is None:
        return None
    vals = [s.strip() for s in text.split(",") if s.strip()]
    if not vals:
        return None
    return np.asarray([float(v) for v in vals], dtype=np.float64)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero vector.")
    return v / n


def _mat_from_json(rows: list[list[float]]) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got shape={arr.shape}")
    return arr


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


def _rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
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
    q = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _so3_log_rotvec_world(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    # Left-invariant error: R_err @ R_current = R_target.
    R_err = R_target @ R_current.T
    tr = float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-9:
        return np.zeros(3, dtype=np.float64)

    # Near pi, sin(theta) approaches zero; use a numerically stable axis extraction.
    if abs(math.pi - theta) < 1e-6:
        axis = np.array(
            [
                math.sqrt(max((R_err[0, 0] + 1.0) * 0.5, 0.0)),
                math.sqrt(max((R_err[1, 1] + 1.0) * 0.5, 0.0)),
                math.sqrt(max((R_err[2, 2] + 1.0) * 0.5, 0.0)),
            ],
            dtype=np.float64,
        )
        k = int(np.argmax(axis))
        if axis[k] > 1e-12:
            if k == 0:
                axis[1] = (R_err[0, 1] + R_err[1, 0]) / (4.0 * axis[0])
                axis[2] = (R_err[0, 2] + R_err[2, 0]) / (4.0 * axis[0])
            elif k == 1:
                axis[0] = (R_err[0, 1] + R_err[1, 0]) / (4.0 * axis[1])
                axis[2] = (R_err[1, 2] + R_err[2, 1]) / (4.0 * axis[1])
            else:
                axis[0] = (R_err[0, 2] + R_err[2, 0]) / (4.0 * axis[2])
                axis[1] = (R_err[1, 2] + R_err[2, 1]) / (4.0 * axis[2])
        axis_n = float(np.linalg.norm(axis))
        if axis_n < 1e-12:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            axis = axis / axis_n
    else:
        denom = max(2.0 * math.sin(theta), 1e-12)
        w_hat = (R_err - R_err.T) / denom
        axis = np.array([w_hat[2, 1], w_hat[0, 2], w_hat[1, 0]], dtype=np.float64)
        axis_n = float(np.linalg.norm(axis))
        if axis_n < 1e-12:
            return np.zeros(3, dtype=np.float64)
        axis = axis / axis_n
    return axis * theta


def _weighted_error_cost(
    pos_norm: float,
    rot_norm: float,
    pos_weight: float,
    rot_weight: float,
) -> float:
    return float((pos_weight * pos_norm) ** 2 + (rot_weight * rot_norm) ** 2)


def _compute_fk_and_jacobian(
    T_world_base: np.ndarray,
    chain_joint_names: list[str],
    joint_transforms: dict[str, dict[str, Any]],
    joint_name_to_q: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      T_world_ee: (4,4)
      J_spatial_6xn: top=linear, bottom=angular
    """
    n = len(chain_joint_names)
    T = T_world_base.copy()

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
    return T_world_ee, J


def _extract_q_init(
    chain_joint_names: list[str],
    dataset_joint_order: list[str],
    arm: str,
    state_unit: str,
    q_init_csv: str | None,
    state_csv: str | None,
) -> np.ndarray:
    q_init = _parse_csv_floats(q_init_csv)
    state_vec = _parse_csv_floats(state_csv)

    if q_init is not None and state_vec is not None:
        raise ValueError("Provide only one of --q-init or --state.")

    if q_init is not None:
        if q_init.size != len(chain_joint_names):
            raise ValueError(
                f"--q-init has {q_init.size} values; expected {len(chain_joint_names)} "
                f"for chain {chain_joint_names}."
            )
        out = q_init.copy()
    elif state_vec is not None:
        dof = len(dataset_joint_order)
        if state_vec.size < 2 * dof:
            raise ValueError(
                f"--state has {state_vec.size} values; expected at least {2 * dof} for bimanual."
            )
        if arm == "left":
            arm_state = state_vec[:dof].copy()
        elif arm == "right":
            arm_state = state_vec[dof : 2 * dof].copy()
        else:
            raise ValueError(f"Unsupported arm: {arm}")
        name_to_idx = {name: i for i, name in enumerate(dataset_joint_order)}
        missing = [n for n in chain_joint_names if n not in name_to_idx]
        if missing:
            raise ValueError(
                f"--dataset-joint-order missing required chain joints: {missing}. "
                f"order={dataset_joint_order}"
            )
        out = np.asarray([float(arm_state[name_to_idx[n]]) for n in chain_joint_names], dtype=np.float64)
    else:
        out = np.zeros(len(chain_joint_names), dtype=np.float64)

    if state_unit == "deg":
        out = np.deg2rad(out)
    return out


def _parse_target_pose(target_pose_csv: str, quat_order: str) -> np.ndarray:
    v = _parse_csv_floats(target_pose_csv)
    if v is None or v.size != 7:
        raise ValueError("--target-pose must have 7 comma-separated values: x,y,z,q*,q*,q*,q*")
    pos = v[:3]
    quat = v[3:]
    if quat_order == "wxyz":
        R = _quat_wxyz_to_rot(quat)
    elif quat_order == "xyzw":
        R = _quat_xyzw_to_rot(quat)
    else:
        raise ValueError(f"Unsupported --target-quat-order: {quat_order}")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T


def _read_joint_limits(
    chain_joint_names: list[str],
    joint_transforms: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.full(len(chain_joint_names), -np.inf, dtype=np.float64)
    upper = np.full(len(chain_joint_names), np.inf, dtype=np.float64)
    for i, jn in enumerate(chain_joint_names):
        rec = joint_transforms[jn]
        lim = rec.get("limit_as_rad", {})
        lo = lim.get("lower")
        hi = lim.get("upper")
        if lo is not None:
            lower[i] = float(lo)
        if hi is not None:
            upper[i] = float(hi)
    return lower, upper


def solve_dls_ik(
    fk_data: dict[str, Any],
    arm: str,
    T_target_world_ee: np.ndarray,
    q_init_rad: np.ndarray,
    damping: float,
    alpha: float,
    pos_weight: float,
    rot_weight: float,
    max_iters: int,
    tol_pos_m: float,
    tol_rot_deg: float,
    max_step_norm: float,
    enforce_limits: bool,
    line_search_factors: list[float] | tuple[float, ...] | None = None,
    fallback_tol_factor: float = 1.1,
) -> dict[str, Any]:
    chain_joint_names = list(fk_data["ordered_chains"]["ordered_joint_names_to_ee"])
    joint_transforms = dict(fk_data["joint_transforms"])
    T_world_base = _mat_from_json(fk_data["base_setup"][f"{arm}_arm_base_world"]["T_world_base"])
    lower_lim, upper_lim = _read_joint_limits(chain_joint_names, joint_transforms)

    q = np.asarray(q_init_rad, dtype=np.float64).copy()
    if q.size != len(chain_joint_names):
        raise ValueError(
            f"q_init size mismatch: got {q.size}, expected {len(chain_joint_names)}."
        )

    tol_rot_rad = math.radians(tol_rot_deg)
    history: list[dict[str, Any]] = []
    strict_converged = False
    near_converged = False
    termination_reason = "max_iters"
    ls_factors = [1.0, 0.5, 0.25, 0.05, 1.5, 2.0] if line_search_factors is None else list(line_search_factors)
    if not ls_factors:
        ls_factors = [1.0]
    ls_factors = [float(v) for v in ls_factors if float(v) > 0.0]
    if not ls_factors:
        ls_factors = [1.0]

    for it in range(max_iters):
        q_map = {jn: float(q[i]) for i, jn in enumerate(chain_joint_names)}
        T_cur, J = _compute_fk_and_jacobian(
            T_world_base=T_world_base,
            chain_joint_names=chain_joint_names,
            joint_transforms=joint_transforms,
            joint_name_to_q=q_map,
        )

        p_cur = T_cur[:3, 3]
        R_cur = T_cur[:3, :3]
        p_tgt = T_target_world_ee[:3, 3]
        R_tgt = T_target_world_ee[:3, :3]

        e_pos = p_tgt - p_cur
        e_rot = _so3_log_rotvec_world(R_tgt, R_cur)

        pos_norm = float(np.linalg.norm(e_pos))
        rot_norm = float(np.linalg.norm(e_rot))
        err_cost = _weighted_error_cost(pos_norm, rot_norm, pos_weight, rot_weight)
        history.append(
            {
                "iter": float(it),
                "pos_error_norm_m": _fmt(pos_norm),
                "rot_error_norm_rad": _fmt(rot_norm),
                "rot_error_norm_deg": _fmt(math.degrees(rot_norm)),
                "weighted_error_cost": _fmt(err_cost),
            }
        )

        if pos_norm <= tol_pos_m and rot_norm <= tol_rot_rad:
            strict_converged = True
            termination_reason = "tolerance_met"
            break

        dx = np.concatenate([pos_weight * e_pos, rot_weight * e_rot], axis=0)
        W = np.diag(
            [pos_weight, pos_weight, pos_weight, rot_weight, rot_weight, rot_weight]
        )
        Jw = W @ J
        A = Jw @ Jw.T + (damping * damping) * np.eye(6, dtype=np.float64)
        y = np.linalg.solve(A, dx)
        dq = Jw.T @ y

        step_norm = float(np.linalg.norm(dq))
        if max_step_norm > 0.0 and step_norm > max_step_norm:
            dq = dq * (max_step_norm / max(step_norm, 1e-12))

        best_cost = float("inf")
        best_q: np.ndarray | None = None
        best_alpha = None
        for ls in ls_factors:
            alpha_eff = float(alpha * ls)
            q_try = q + alpha_eff * dq
            if enforce_limits:
                q_try = np.minimum(np.maximum(q_try, lower_lim), upper_lim)

            q_try_map = {jn: float(q_try[i]) for i, jn in enumerate(chain_joint_names)}
            T_try, _ = _compute_fk_and_jacobian(
                T_world_base=T_world_base,
                chain_joint_names=chain_joint_names,
                joint_transforms=joint_transforms,
                joint_name_to_q=q_try_map,
            )
            e_pos_try = p_tgt - T_try[:3, 3]
            e_rot_try = _so3_log_rotvec_world(R_tgt, T_try[:3, :3])
            pos_try = float(np.linalg.norm(e_pos_try))
            rot_try = float(np.linalg.norm(e_rot_try))
            cost_try = _weighted_error_cost(pos_try, rot_try, pos_weight, rot_weight)
            if cost_try < best_cost:
                best_cost = cost_try
                best_q = q_try
                best_alpha = alpha_eff

        if best_q is None:
            termination_reason = "line_search_invalid"
            break

        if best_cost < err_cost:
            q = best_q
            history[-1]["line_search_alpha"] = _fmt(float(best_alpha))
            history[-1]["line_search_cost"] = _fmt(best_cost)
        else:
            termination_reason = "line_search_stalled"
            history[-1]["line_search_alpha"] = None
            history[-1]["line_search_cost"] = _fmt(best_cost)
            break

    q_map_final = {jn: float(q[i]) for i, jn in enumerate(chain_joint_names)}
    T_final, _ = _compute_fk_and_jacobian(
        T_world_base=T_world_base,
        chain_joint_names=chain_joint_names,
        joint_transforms=joint_transforms,
        joint_name_to_q=q_map_final,
    )
    e_pos_final = T_target_world_ee[:3, 3] - T_final[:3, 3]
    e_rot_final = _so3_log_rotvec_world(T_target_world_ee[:3, :3], T_final[:3, :3])
    pos_final_norm = float(np.linalg.norm(e_pos_final))
    rot_final_norm = float(np.linalg.norm(e_rot_final))
    fallback_pos_tol = float(max(fallback_tol_factor, 1.0) * tol_pos_m)
    fallback_rot_tol = float(max(fallback_tol_factor, 1.0) * tol_rot_rad)
    if (not strict_converged) and (pos_final_norm <= fallback_pos_tol) and (rot_final_norm <= fallback_rot_tol):
        near_converged = True
        termination_reason = "fallback_tolerance_met"
    converged = bool(strict_converged or near_converged)

    q_deg = np.degrees(q)
    return {
        "arm": arm,
        "chain_joint_names": chain_joint_names,
        "converged": converged,
        "strict_converged": strict_converged,
        "near_converged": near_converged,
        "termination_reason": termination_reason,
        "iterations_executed": int(len(history)),
        "solver_params": {
            "damping_lambda": _fmt(damping),
            "alpha": _fmt(alpha),
            "line_search_alphas": [_fmt(float(v)) for v in ls_factors],
            "pos_weight": _fmt(pos_weight),
            "rot_weight": _fmt(rot_weight),
            "max_iters": int(max_iters),
            "tol_pos_m": _fmt(tol_pos_m),
            "tol_rot_deg": _fmt(tol_rot_deg),
            "fallback_tol_factor": _fmt(float(max(fallback_tol_factor, 1.0))),
            "max_step_norm_rad": _fmt(max_step_norm),
            "enforce_joint_limits": bool(enforce_limits),
        },
        "q_solution_rad": [_fmt(float(v)) for v in q.tolist()],
        "q_solution_deg": [_fmt(float(v)) for v in q_deg.tolist()],
        "q_solution_map_rad": {jn: _fmt(float(q[i])) for i, jn in enumerate(chain_joint_names)},
        "final_error": {
            "position_xyz_m": [_fmt(float(v)) for v in e_pos_final.tolist()],
            "position_norm_m": _fmt(pos_final_norm),
            "orientation_rotvec_rad": [_fmt(float(v)) for v in e_rot_final.tolist()],
            "orientation_norm_deg": _fmt(float(math.degrees(rot_final_norm))),
        },
        "target_pose_world": {
            "position_m": [_fmt(float(v)) for v in T_target_world_ee[:3, 3].tolist()],
            "quat_wxyz": [_fmt(float(v)) for v in _rot_to_quat_wxyz(T_target_world_ee[:3, :3]).tolist()],
        },
        "final_pose_world": {
            "position_m": [_fmt(float(v)) for v in T_final[:3, 3].tolist()],
            "quat_wxyz": [_fmt(float(v)) for v in _rot_to_quat_wxyz(T_final[:3, :3]).tolist()],
        },
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve IK with damped least squares using fk_from_usd_common.json."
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
        required=True,
        choices=["left", "right"],
        help="Arm to solve.",
    )
    parser.add_argument(
        "--target-pose",
        type=str,
        required=True,
        help="Target pose as x,y,z,q0,q1,q2,q3 (order set by --target-quat-order).",
    )
    parser.add_argument(
        "--target-quat-order",
        type=str,
        default="wxyz",
        choices=["wxyz", "xyzw"],
        help="Quaternion order used in --target-pose.",
    )
    parser.add_argument(
        "--q-init",
        type=str,
        default=None,
        help="Initial chain joints as CSV in chain order. Optional.",
    )
    parser.add_argument(
        "--state",
        type=str,
        default=None,
        help=(
            "Optional full two-arm observation.state CSV. "
            "Used to derive initial q with --dataset-joint-order."
        ),
    )
    parser.add_argument(
        "--dataset-joint-order",
        type=str,
        default=",".join(DEFAULT_DATASET_JOINT_ORDER),
        help=(
            "Per-arm order for --state. "
            "Default: shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper"
        ),
    )
    parser.add_argument(
        "--state-unit",
        type=str,
        default="rad",
        choices=["rad", "deg"],
        help="Unit for --q-init/--state inputs.",
    )
    parser.add_argument("--damping", type=float, default=0.03, help="DLS damping lambda.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Base step scale multiplied by line-search alphas.",
    )
    parser.add_argument(
        "--line-search-alphas",
        type=str,
        default="1,0.5,0.25,0.05,1.5,2",
        help="Comma-separated positive alpha multipliers tried each iteration.",
    )
    parser.add_argument(
        "--fallback-tol-factor",
        type=float,
        default=1.1,
        help="Fallback convergence factor applied to positional/rotational tolerances.",
    )
    parser.add_argument("--pos-weight", type=float, default=1.0, help="Position error weight.")
    parser.add_argument("--rot-weight", type=float, default=1.0, help="Orientation error weight.")
    parser.add_argument("--max-iters", type=int, default=100, help="Maximum IK iterations.")
    parser.add_argument("--tol-pos-m", type=float, default=1e-4, help="Position convergence tolerance.")
    parser.add_argument("--tol-rot-deg", type=float, default=0.2, help="Orientation convergence tolerance.")
    parser.add_argument(
        "--max-step-norm",
        type=float,
        default=0.2,
        help="Optional max ||dq|| per iteration in radians (<=0 disables clipping).",
    )
    parser.add_argument(
        "--no-enforce-limits",
        action="store_true",
        default=False,
        help="Disable joint limit clamping.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path. If omitted, prints JSON.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    fk_path = (
        args.fk_json
        or (project_root / "dik_solver_workflow" / "output" / "fk_from_usd_common.json")
    ).resolve()
    if not fk_path.exists():
        raise FileNotFoundError(f"FK JSON not found: {fk_path}")

    fk_data = _load_json(fk_path)
    chain_joint_names = list(fk_data["ordered_chains"]["ordered_joint_names_to_ee"])
    dataset_joint_order = [s.strip() for s in args.dataset_joint_order.split(",") if s.strip()]
    if not dataset_joint_order:
        raise ValueError("--dataset-joint-order is empty.")
    line_search_alphas = _parse_csv_floats(args.line_search_alphas)
    if line_search_alphas is None or line_search_alphas.size == 0:
        raise ValueError("--line-search-alphas must contain at least one value.")
    if np.any(line_search_alphas <= 0):
        raise ValueError("--line-search-alphas must be strictly positive.")
    if float(args.fallback_tol_factor) < 1.0:
        raise ValueError("--fallback-tol-factor must be >= 1.0.")

    q_init = _extract_q_init(
        chain_joint_names=chain_joint_names,
        dataset_joint_order=dataset_joint_order,
        arm=args.arm,
        state_unit=args.state_unit,
        q_init_csv=args.q_init,
        state_csv=args.state,
    )
    T_target = _parse_target_pose(args.target_pose, quat_order=args.target_quat_order)

    result = solve_dls_ik(
        fk_data=fk_data,
        arm=args.arm,
        T_target_world_ee=T_target,
        q_init_rad=q_init,
        damping=float(args.damping),
        alpha=float(args.alpha),
        pos_weight=float(args.pos_weight),
        rot_weight=float(args.rot_weight),
        max_iters=int(args.max_iters),
        tol_pos_m=float(args.tol_pos_m),
        tol_rot_deg=float(args.tol_rot_deg),
        max_step_norm=float(args.max_step_norm),
        enforce_limits=not bool(args.no_enforce_limits),
        line_search_factors=[float(v) for v in line_search_alphas.tolist()],
        fallback_tol_factor=float(args.fallback_tol_factor),
    )

    payload = {
        "metadata": {
            "source_fk_json": str(fk_path),
            "method": "DLS Lagrangian",
            "update_equation": "dq = J^T (J J^T + lambda^2 I)^(-1) dx",
            "dx_definition": "[pos_error_world, so3_log(R_target R_current^T)]",
        },
        "result": result,
    }
    text = json.dumps(payload, indent=2)
    if args.out is None:
        print(text)
        return
    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"[OK] Wrote DLS IK result: {out_path}")
    print(
        "[INFO] converged="
        f"{result['converged']} iterations={result['iterations_executed']} "
        f"pos_err_m={result['final_error']['position_norm_m']:.6g} "
        f"rot_err_deg={result['final_error']['orientation_norm_deg']:.6g}"
    )


if __name__ == "__main__":
    main()
