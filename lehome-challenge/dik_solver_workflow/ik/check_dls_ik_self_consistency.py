#!/usr/bin/env python3
"""
Run DLS IK self-consistency check over an episode.

For each frame and arm:
  - q_t from observation.state
  - x_{t+1} from action.ee_pose_fk (target pose from FK at action joint values)
  - solve IK(q_t -> x_{t+1}) -> q_hat_{t+1}
  - compare q_hat_{t+1} vs action joint values (ground truth for this self-check)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from dls_ik_solver import solve_dls_ik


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


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _as_frames(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("frames"), list):
        return obj["frames"]
    raise ValueError("Unsupported episode JSON structure: expected list or dict with 'frames'.")


def _parse_pose8(vec: Any) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size != 8:
        raise ValueError(f"Expected 8D pose [x,y,z,q0,q1,q2,q3,gripper], got {arr.size}")
    return arr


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


def _pose8_to_transform(pose8: np.ndarray, quat_order: str) -> np.ndarray:
    pos = pose8[:3]
    quat = pose8[3:7]
    if quat_order == "wxyz":
        R = _quat_wxyz_to_rot(quat)
    elif quat_order == "xyzw":
        R = _quat_xyzw_to_rot(quat)
    else:
        raise ValueError(f"Unsupported quat_order: {quat_order}")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T


def _get_action_fk_pose8(frame: dict[str, Any], arm: str) -> np.ndarray:
    split_key = f"action.ee_pose_fk.{arm}"
    if split_key in frame:
        return _parse_pose8(frame[split_key])
    if "action.ee_pose_fk" in frame:
        both = np.asarray(frame["action.ee_pose_fk"], dtype=np.float64).reshape(-1)
        if both.size != 16:
            raise ValueError(f"'action.ee_pose_fk' must be 16D, got {both.size}")
        if arm == "left":
            return both[:8]
        if arm == "right":
            return both[8:16]
    raise KeyError(
        f"Frame missing action FK pose for arm={arm}. "
        "Expected 'action.ee_pose_fk.<arm>' or 'action.ee_pose_fk'."
    )


def _arm_slice(vec: np.ndarray, arm: str, dof: int) -> np.ndarray:
    if arm == "left":
        return vec[:dof]
    if arm == "right":
        return vec[dof : 2 * dof]
    raise ValueError(f"Unsupported arm: {arm}")


def _stats(values: np.ndarray) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "rmse": float(np.sqrt(np.mean(v * v))),
        "p95": float(np.percentile(v, 95)),
        "max": float(np.max(v)),
    }


def run_self_check(
    episode_path: Path,
    fk_path: Path,
    state_key: str,
    action_key: str,
    state_unit: str,
    dataset_joint_order: list[str],
    pose_quat_order: str,
    damping: float,
    alpha: float,
    pos_weight: float,
    rot_weight: float,
    max_iters: int,
    tol_pos_m: float,
    tol_rot_deg: float,
    max_step_norm: float,
    enforce_limits: bool,
) -> dict[str, Any]:
    episode_obj = _load_json(episode_path)
    fk_data = _load_json(fk_path)
    frames = _as_frames(episode_obj)

    chain_joint_names = list(fk_data["ordered_chains"]["ordered_joint_names_to_ee"])
    dof = len(dataset_joint_order)
    name_to_idx = {n: i for i, n in enumerate(dataset_joint_order)}
    missing = [n for n in chain_joint_names if n not in name_to_idx]
    if missing:
        raise ValueError(
            f"dataset_joint_order missing required chain joints: {missing}. "
            f"dataset_joint_order={dataset_joint_order}"
        )

    arm_records: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}
    frame_results: list[dict[str, Any]] = []

    for i, fr in enumerate(frames):
        if state_key not in fr:
            raise KeyError(f"Frame {i} missing '{state_key}'.")
        if action_key not in fr:
            raise KeyError(f"Frame {i} missing '{action_key}'.")

        state = np.asarray(fr[state_key], dtype=np.float64).reshape(-1)
        action = np.asarray(fr[action_key], dtype=np.float64).reshape(-1)
        if state.size < 2 * dof:
            raise ValueError(f"Frame {i}: '{state_key}' has {state.size}, expected at least {2*dof}.")
        if action.size < 2 * dof:
            raise ValueError(f"Frame {i}: '{action_key}' has {action.size}, expected at least {2*dof}.")

        if state_unit == "deg":
            state = np.deg2rad(state)
            action = np.deg2rad(action)

        per_frame: dict[str, Any] = {
            "frame_index": int(fr.get("frame_index", i)),
            "timestamp": _fmt(float(fr.get("timestamp", i))),
        }

        for arm in ["left", "right"]:
            obs_arm = _arm_slice(state, arm, dof=dof)
            act_arm = _arm_slice(action, arm, dof=dof)

            q_init = np.asarray([obs_arm[name_to_idx[jn]] for jn in chain_joint_names], dtype=np.float64)
            q_gt = np.asarray([act_arm[name_to_idx[jn]] for jn in chain_joint_names], dtype=np.float64)
            target_pose8 = _get_action_fk_pose8(fr, arm=arm)
            T_target = _pose8_to_transform(target_pose8, quat_order=pose_quat_order)

            solve = solve_dls_ik(
                fk_data=fk_data,
                arm=arm,
                T_target_world_ee=T_target,
                q_init_rad=q_init,
                damping=damping,
                alpha=alpha,
                pos_weight=pos_weight,
                rot_weight=rot_weight,
                max_iters=max_iters,
                tol_pos_m=tol_pos_m,
                tol_rot_deg=tol_rot_deg,
                max_step_norm=max_step_norm,
                enforce_limits=enforce_limits,
            )

            q_hat = np.asarray(solve["q_solution_rad"], dtype=np.float64)
            dq = q_hat - q_gt
            rec = {
                "frame_index": int(per_frame["frame_index"]),
                "arm": arm,
                "converged": bool(solve["converged"]),
                "iterations_executed": int(solve["iterations_executed"]),
                "joint_diff_rad": dq.tolist(),
                "joint_diff_deg": np.degrees(dq).tolist(),
                "joint_diff_norm_rad": float(np.linalg.norm(dq)),
                "final_pos_err_m": float(solve["final_error"]["position_norm_m"]),
                "final_rot_err_deg": float(solve["final_error"]["orientation_norm_deg"]),
            }
            arm_records[arm].append(rec)
            per_frame[f"{arm}_ik"] = rec

        frame_results.append(per_frame)

    def _arm_summary(arm: str) -> dict[str, Any]:
        recs = arm_records[arm]
        if not recs:
            return {}
        diffs = np.asarray([r["joint_diff_rad"] for r in recs], dtype=np.float64)  # (N, n)
        diff_norm = np.asarray([r["joint_diff_norm_rad"] for r in recs], dtype=np.float64)
        pos_err = np.asarray([r["final_pos_err_m"] for r in recs], dtype=np.float64)
        rot_err = np.asarray([r["final_rot_err_deg"] for r in recs], dtype=np.float64)
        conv = np.asarray([1.0 if r["converged"] else 0.0 for r in recs], dtype=np.float64)

        per_joint = {}
        for j, jn in enumerate(chain_joint_names):
            per_joint[jn] = {
                "signed_rad": _stats(diffs[:, j]),
                "abs_rad": _stats(np.abs(diffs[:, j])),
                "signed_deg": _stats(np.degrees(diffs[:, j])),
                "abs_deg": _stats(np.abs(np.degrees(diffs[:, j]))),
            }

        return {
            "frames": int(len(recs)),
            "converged_rate": float(np.mean(conv)),
            "joint_diff_norm_rad": _stats(diff_norm),
            "joint_diff_norm_deg": _stats(np.degrees(diff_norm)),
            "ik_final_position_error_m": _stats(pos_err),
            "ik_final_orientation_error_deg": _stats(rot_err),
            "per_joint": per_joint,
        }

    return {
        "metadata": {
            "episode_json": str(episode_path.resolve()),
            "fk_json": str(fk_path.resolve()),
            "state_key": state_key,
            "action_key": action_key,
            "state_unit": state_unit,
            "action_target_pose_source": "action.ee_pose_fk.left/right",
            "pose_quaternion_order": pose_quat_order,
            "dataset_joint_order_per_arm": dataset_joint_order,
            "chain_joint_names": chain_joint_names,
            "ik_method": "DLS Lagrangian",
            "ik_equation": "dq = J^T (J J^T + lambda^2 I)^(-1) dx",
            "ik_params": {
                "damping": _fmt(damping),
                "alpha": _fmt(alpha),
                "pos_weight": _fmt(pos_weight),
                "rot_weight": _fmt(rot_weight),
                "max_iters": int(max_iters),
                "tol_pos_m": _fmt(tol_pos_m),
                "tol_rot_deg": _fmt(tol_rot_deg),
                "max_step_norm": _fmt(max_step_norm),
                "enforce_limits": bool(enforce_limits),
            },
        },
        "summary": {
            "left": _arm_summary("left"),
            "right": _arm_summary("right"),
        },
        "frames": frame_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Self-consistency check: IK(q_t -> x_{t+1,action_fk}) vs action joint angles."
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
        help="Path to replay JSON containing action.ee_pose_fk.* fields.",
    )
    parser.add_argument(
        "--fk-json",
        type=Path,
        default=None,
        help="Path to fk_from_usd_common*.json.",
    )
    parser.add_argument("--state-key", type=str, default="observation.state")
    parser.add_argument("--action-key", type=str, default="action")
    parser.add_argument(
        "--state-unit",
        type=str,
        default="rad",
        choices=["rad", "deg"],
        help="Unit for observation.state/action values.",
    )
    parser.add_argument(
        "--dataset-joint-order",
        type=str,
        default=",".join(DEFAULT_DATASET_JOINT_ORDER),
        help="Per-arm order for state/action vectors.",
    )
    parser.add_argument(
        "--pose-quat-order",
        type=str,
        default="wxyz",
        choices=["wxyz", "xyzw"],
        help="Quaternion order used by action.ee_pose_fk.* vectors.",
    )
    parser.add_argument("--damping", type=float, default=0.03)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--rot-weight", type=float, default=1.0)
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--tol-pos-m", type=float, default=1e-4)
    parser.add_argument("--tol-rot-deg", type=float, default=0.2)
    parser.add_argument("--max-step-norm", type=float, default=0.2)
    parser.add_argument("--no-enforce-limits", action="store_true", default=False)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output JSON path.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    episode_path = (
        args.episode_json
        or (project_root / "dik_solver_workflow" / "output" / "episode_200_with_sim_ee_jaw_wxyz.json")
    ).resolve()
    fk_path = (
        args.fk_json
        or (project_root / "dik_solver_workflow" / "output" / "fk_from_usd_common_jaw.json")
    ).resolve()
    out_path = (
        args.out_json
        or (project_root / "dik_solver_workflow" / "output" / "ik_self_consistency_stats.json")
    ).resolve()

    if not episode_path.exists():
        raise FileNotFoundError(f"episode_json not found: {episode_path}")
    if not fk_path.exists():
        raise FileNotFoundError(f"fk_json not found: {fk_path}")

    dataset_joint_order = [s.strip() for s in args.dataset_joint_order.split(",") if s.strip()]
    if len(dataset_joint_order) != 6:
        raise ValueError(f"dataset_joint_order must contain 6 names, got {len(dataset_joint_order)}")

    result = run_self_check(
        episode_path=episode_path,
        fk_path=fk_path,
        state_key=args.state_key,
        action_key=args.action_key,
        state_unit=args.state_unit,
        dataset_joint_order=dataset_joint_order,
        pose_quat_order=args.pose_quat_order,
        damping=float(args.damping),
        alpha=float(args.alpha),
        pos_weight=float(args.pos_weight),
        rot_weight=float(args.rot_weight),
        max_iters=int(args.max_iters),
        tol_pos_m=float(args.tol_pos_m),
        tol_rot_deg=float(args.tol_rot_deg),
        max_step_norm=float(args.max_step_norm),
        enforce_limits=not bool(args.no_enforce_limits),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    left = result["summary"]["left"]
    right = result["summary"]["right"]
    print(f"[OK] Wrote IK self-consistency stats: {out_path}")
    print(
        "[INFO] Left: converged_rate="
        f"{left['converged_rate']:.3f}, "
        f"joint_diff_norm_rmse_deg={left['joint_diff_norm_deg']['rmse']:.6f}"
    )
    print(
        "[INFO] Right: converged_rate="
        f"{right['converged_rate']:.3f}, "
        f"joint_diff_norm_rmse_deg={right['joint_diff_norm_deg']['rmse']:.6f}"
    )


if __name__ == "__main__":
    main()
