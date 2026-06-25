#!/usr/bin/env python3
"""
Batch DLS IK self-consistency over many episode JSON files.

For each episode (recursively discovered), computes per-arm:
  - convergence count/rate
  - joint error stats (per-joint abs/signed + all-joints aggregate)
  - joint error norm stats
  - final EE position error stats
  - final EE orientation error stats

Percentile stats include:
  min, p1, p5, median, p99, max
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from dls_ik_solver import _compute_fk_and_jacobian
from dls_ik_solver import _mat_from_json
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


def _qstats(values: np.ndarray) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size == 0:
        raise ValueError("Cannot compute stats on empty array.")
    return {
        "min": _fmt(float(np.min(v))),
        "p1": _fmt(float(np.percentile(v, 1))),
        "p5": _fmt(float(np.percentile(v, 5))),
        "median": _fmt(float(np.median(v))),
        "p99": _fmt(float(np.percentile(v, 99))),
        "max": _fmt(float(np.max(v))),
    }


def _summarize_arm_records(
    arm: str,
    recs: list[dict[str, Any]],
    chain_joint_names: list[str],
) -> dict[str, Any]:
    if not recs:
        return {}

    diffs = np.asarray([r["joint_diff_rad"] for r in recs], dtype=np.float64)  # (N, n)
    diff_abs = np.abs(diffs)
    diff_norm = np.asarray([r["joint_diff_norm_rad"] for r in recs], dtype=np.float64)
    pos_err = np.asarray([r["final_pos_err_m"] for r in recs], dtype=np.float64)
    rot_err = np.asarray([r["final_rot_err_deg"] for r in recs], dtype=np.float64)
    conv = np.asarray([1.0 if r["converged"] else 0.0 for r in recs], dtype=np.float64)

    per_joint = {}
    for j, jn in enumerate(chain_joint_names):
        per_joint[jn] = {
            "signed_rad": _qstats(diffs[:, j]),
            "abs_rad": _qstats(diff_abs[:, j]),
            "signed_deg": _qstats(np.degrees(diffs[:, j])),
            "abs_deg": _qstats(np.degrees(diff_abs[:, j])),
        }

    return {
        "arm": arm,
        "frames": int(len(recs)),
        "converged_count": int(np.sum(conv)),
        "converged_rate": _fmt(float(np.mean(conv))),
        "all_joints_abs_rad": _qstats(diff_abs.reshape(-1)),
        "all_joints_abs_deg": _qstats(np.degrees(diff_abs.reshape(-1))),
        "joint_diff_norm_rad": _qstats(diff_norm),
        "joint_diff_norm_deg": _qstats(np.degrees(diff_norm)),
        "ee_position_error_m": _qstats(pos_err),
        "ee_orientation_error_deg": _qstats(rot_err),
        "per_joint": per_joint,
    }


def _process_episode(
    episode_path: Path,
    fk_data: dict[str, Any],
    state_key: str,
    action_key: str,
    state_unit: str,
    dataset_joint_order: list[str],
    pose_quat_order: str,
    damping: float,
    alpha: float,
    line_search_alphas: list[float],
    fallback_tol_factor: float,
    pos_weight: float,
    rot_weight: float,
    max_iters: int,
    tol_pos_m: float,
    tol_rot_deg: float,
    max_step_norm: float,
    enforce_limits: bool,
) -> dict[str, Any]:
    episode_obj = _load_json(episode_path)
    frames = _as_frames(episode_obj)

    chain_joint_names = list(fk_data["ordered_chains"]["ordered_joint_names_to_ee"])
    joint_transforms = dict(fk_data["joint_transforms"])
    T_world_base_left = _mat_from_json(fk_data["base_setup"]["left_arm_base_world"]["T_world_base"])
    T_world_base_right = _mat_from_json(fk_data["base_setup"]["right_arm_base_world"]["T_world_base"])
    dof = len(dataset_joint_order)
    name_to_idx = {n: i for i, n in enumerate(dataset_joint_order)}
    missing = [n for n in chain_joint_names if n not in name_to_idx]
    if missing:
        raise ValueError(
            f"dataset_joint_order missing required chain joints: {missing}. "
            f"dataset_joint_order={dataset_joint_order}"
        )

    arm_records: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}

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

        for arm in ["left", "right"]:
            obs_arm = _arm_slice(state, arm, dof=dof)
            act_arm = _arm_slice(action, arm, dof=dof)

            q_init = np.asarray([obs_arm[name_to_idx[jn]] for jn in chain_joint_names], dtype=np.float64)
            q_gt = np.asarray([act_arm[name_to_idx[jn]] for jn in chain_joint_names], dtype=np.float64)

            if (f"action.ee_pose_fk.{arm}" in fr) or ("action.ee_pose_fk" in fr):
                target_pose8 = _get_action_fk_pose8(fr, arm=arm)
                T_target = _pose8_to_transform(target_pose8, quat_order=pose_quat_order)
            else:
                T_world_base = T_world_base_left if arm == "left" else T_world_base_right
                q_map_gt = {jn: float(q_gt[k]) for k, jn in enumerate(chain_joint_names)}
                T_target, _ = _compute_fk_and_jacobian(
                    T_world_base=T_world_base,
                    chain_joint_names=chain_joint_names,
                    joint_transforms=joint_transforms,
                    joint_name_to_q=q_map_gt,
                )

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
                line_search_factors=line_search_alphas,
                fallback_tol_factor=fallback_tol_factor,
            )

            q_hat = np.asarray(solve["q_solution_rad"], dtype=np.float64)
            dq = q_hat - q_gt
            arm_records[arm].append(
                {
                    "frame_index": int(fr.get("frame_index", i)),
                    "converged": bool(solve["converged"]),
                    "joint_diff_rad": dq.tolist(),
                    "joint_diff_norm_rad": float(np.linalg.norm(dq)),
                    "final_pos_err_m": float(solve["final_error"]["position_norm_m"]),
                    "final_rot_err_deg": float(solve["final_error"]["orientation_norm_deg"]),
                }
            )

    left_summary = _summarize_arm_records("left", arm_records["left"], chain_joint_names)
    right_summary = _summarize_arm_records("right", arm_records["right"], chain_joint_names)

    all_conv = np.asarray(
        [1.0 if r["converged"] else 0.0 for r in arm_records["left"] + arm_records["right"]],
        dtype=np.float64,
    )
    return {
        "episode_json": str(episode_path.resolve()),
        "frames": int(len(frames)),
        "chain_joint_names": chain_joint_names,
        "overall_converged_rate": _fmt(float(np.mean(all_conv))) if all_conv.size > 0 else None,
        "left": left_summary,
        "right": right_summary,
    }


def _discover_episode_jsons(root: Path, pattern: str) -> list[Path]:
    return sorted([p for p in root.rglob(pattern) if p.is_file()])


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Batch self-consistency check over episode JSONs in a folder. "
            "Writes one output stats JSON with one record per episode."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to lehome-challenge root.",
    )
    parser.add_argument(
        "--episodes-dir",
        type=Path,
        required=True,
        help="Directory to recursively search for episode JSONs.",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="episode_*.json",
        help="Filename pattern to match under --episodes-dir.",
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
    parser.add_argument(
        "--line-search-alphas",
        type=str,
        default="1,0.5,0.25,0.05,1.5,2",
        help="Comma-separated positive alpha multipliers tried each IK iteration.",
    )
    parser.add_argument(
        "--fallback-tol-factor",
        type=float,
        default=1.1,
        help="Fallback convergence factor applied to positional/rotational tolerances.",
    )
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
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        default=False,
        help="Stop on first episode failure.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    episodes_dir = _resolve_path(args.episodes_dir, project_root)
    if not episodes_dir.exists() or not episodes_dir.is_dir():
        raise FileNotFoundError(f"episodes_dir not found: {episodes_dir}")

    fk_path = _resolve_path(
        args.fk_json or (project_root / "dik_solver_workflow" / "output" / "fk_from_usd_common.json"),
        project_root,
    )
    if not fk_path.exists():
        raise FileNotFoundError(f"fk_json not found: {fk_path}")

    out_path = _resolve_path(
        args.out_json or (project_root / "dik_solver_workflow" / "output" / "ik_self_consistency_batch_stats.json"),
        project_root,
    )

    dataset_joint_order = [s.strip() for s in args.dataset_joint_order.split(",") if s.strip()]
    if len(dataset_joint_order) != 6:
        raise ValueError(f"dataset_joint_order must contain 6 names, got {len(dataset_joint_order)}")

    line_search_alphas = [float(x.strip()) for x in args.line_search_alphas.split(",") if x.strip()]
    if not line_search_alphas or any(v <= 0.0 for v in line_search_alphas):
        raise ValueError("--line-search-alphas must contain positive values.")
    if float(args.fallback_tol_factor) < 1.0:
        raise ValueError("--fallback-tol-factor must be >= 1.0.")

    fk_data = _load_json(fk_path)
    episodes = _discover_episode_jsons(episodes_dir, args.glob)
    if not episodes:
        raise RuntimeError(f"No episodes matched pattern '{args.glob}' under: {episodes_dir}")

    records: list[dict[str, Any]] = []
    failed_records: list[dict[str, Any]] = []

    pbar = tqdm(episodes, desc="IK self-consistency batch", unit="episode")
    for ep_path in pbar:
        try:
            rec = _process_episode(
                episode_path=ep_path,
                fk_data=fk_data,
                state_key=args.state_key,
                action_key=args.action_key,
                state_unit=args.state_unit,
                dataset_joint_order=dataset_joint_order,
                pose_quat_order=args.pose_quat_order,
                damping=float(args.damping),
                alpha=float(args.alpha),
                line_search_alphas=line_search_alphas,
                fallback_tol_factor=float(args.fallback_tol_factor),
                pos_weight=float(args.pos_weight),
                rot_weight=float(args.rot_weight),
                max_iters=int(args.max_iters),
                tol_pos_m=float(args.tol_pos_m),
                tol_rot_deg=float(args.tol_rot_deg),
                max_step_norm=float(args.max_step_norm),
                enforce_limits=not bool(args.no_enforce_limits),
            )
            records.append(rec)
        except Exception as exc:
            failed_records.append({"episode_json": str(ep_path.resolve()), "error": str(exc)})
            if args.fail_fast:
                raise
        pbar.set_postfix(done=len(records), failed=len(failed_records))

    payload = {
        "metadata": {
            "episodes_dir": str(episodes_dir),
            "glob": args.glob,
            "fk_json": str(fk_path),
            "state_key": args.state_key,
            "action_key": args.action_key,
            "state_unit": args.state_unit,
            "pose_quaternion_order": args.pose_quat_order,
            "target_pose_source": "action.ee_pose_fk.left/right if present, else FK(action joints)",
            "dataset_joint_order_per_arm": dataset_joint_order,
            "ik_method": "DLS Lagrangian",
            "ik_equation": "dq = J^T (J J^T + lambda^2 I)^(-1) dx",
            "ik_params": {
                "damping": _fmt(float(args.damping)),
                "alpha": _fmt(float(args.alpha)),
                "line_search_alphas": [_fmt(v) for v in line_search_alphas],
                "fallback_tol_factor": _fmt(float(args.fallback_tol_factor)),
                "pos_weight": _fmt(float(args.pos_weight)),
                "rot_weight": _fmt(float(args.rot_weight)),
                "max_iters": int(args.max_iters),
                "tol_pos_m": _fmt(float(args.tol_pos_m)),
                "tol_rot_deg": _fmt(float(args.tol_rot_deg)),
                "max_step_norm": _fmt(float(args.max_step_norm)),
                "enforce_limits": not bool(args.no_enforce_limits),
            },
        },
        "summary": {
            "episodes_matched": int(len(episodes)),
            "episodes_succeeded": int(len(records)),
            "episodes_failed": int(len(failed_records)),
        },
        "episodes": records,
        "failed_episodes": failed_records,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[OK] Wrote batch IK self-consistency stats: {out_path}")
    print(
        f"[INFO] episodes_matched={len(episodes)} succeeded={len(records)} failed={len(failed_records)}"
    )


if __name__ == "__main__":
    main()
