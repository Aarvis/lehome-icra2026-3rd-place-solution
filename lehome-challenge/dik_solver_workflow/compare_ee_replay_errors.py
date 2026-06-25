#!/usr/bin/env python3
"""
Compare computed EE replay output vs sim EE replay output at matching timesteps.

Expected inputs:
- Computed FK replay JSON (from replay_episode_actions_to_ee.py)
- Sim EE replay JSON (from replay_episode_actions_to_sim_ee.py)

Outputs:
- Per-dimension error statistics across all matched timesteps.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _as_frames(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("frames"), list):
        return obj["frames"]
    raise ValueError("Unsupported JSON structure: expected list or dict with 'frames'.")


def _read_combined_pose16(frame: dict[str, Any], key: str) -> np.ndarray | None:
    if key in frame:
        v = np.asarray(frame[key], dtype=np.float64).reshape(-1)
        if v.size != 16:
            raise ValueError(f"'{key}' must be 16D, got {v.size}")
        return v
    return None


def _read_split_pose16(frame: dict[str, Any], left_key: str, right_key: str) -> np.ndarray | None:
    if left_key in frame and right_key in frame:
        l = np.asarray(frame[left_key], dtype=np.float64).reshape(-1)
        r = np.asarray(frame[right_key], dtype=np.float64).reshape(-1)
        if l.size != 8 or r.size != 8:
            raise ValueError(
                f"Expected left/right 8D vectors for '{left_key}'/'{right_key}', "
                f"got left={l.size}, right={r.size}"
            )
        return np.concatenate([l, r], axis=0)
    return None


def _to_vec16(frame: dict[str, Any], source: str) -> np.ndarray:
    if source not in {"auto", "fk", "sim"}:
        raise ValueError(f"Unsupported source mode: {source}")

    candidates: list[np.ndarray | None] = []
    if source in {"sim", "auto"}:
        candidates.extend(
            [
                _read_combined_pose16(frame, "observation.ee_pose_sim"),
                _read_split_pose16(frame, "observation.ee_pose_sim.left", "observation.ee_pose_sim.right"),
            ]
        )
    if source in {"fk", "auto"}:
        candidates.extend(
            [
                _read_combined_pose16(frame, "observation.ee_pose_fk_state"),
                _read_split_pose16(frame, "observation.ee_pose_fk_state.left", "observation.ee_pose_fk_state.right"),
                _read_split_pose16(frame, "left_ee_pose_world", "right_ee_pose_world"),
            ]
        )

    for v in candidates:
        if v is not None:
            return v

    tried = {
        "sim": [
            "observation.ee_pose_sim",
            "observation.ee_pose_sim.left/right",
        ],
        "fk": [
            "observation.ee_pose_fk_state",
            "observation.ee_pose_fk_state.left/right",
            "left_ee_pose_world/right_ee_pose_world",
        ],
    }
    raise KeyError(
        f"Frame does not contain recognizable EE keys for source='{source}'. "
        f"Tried sim keys: {tried['sim']}; tried fk keys: {tried['fk']}."
    )


def _mode_approx(values: np.ndarray, decimals: int) -> tuple[float, int]:
    rounded = np.round(values, decimals=decimals)
    uniq, counts = np.unique(rounded, return_counts=True)
    idx = int(np.argmax(counts))
    return float(uniq[idx]), int(counts[idx])


def _dimension_stats(values: np.ndarray, mode_decimals: int) -> dict[str, float | int]:
    mode_val, mode_count = _mode_approx(values, decimals=mode_decimals)
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "median": float(np.median(values)),
        "mode_approx": mode_val,
        "mode_count": mode_count,
        "p5": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
    }


def _frame_key(frame: dict[str, Any], fallback_idx: int) -> tuple[int, float]:
    frame_index = int(frame.get("frame_index", fallback_idx))
    timestamp = float(frame.get("timestamp", fallback_idx))
    return frame_index, timestamp


def _quat_labels(quat_order: str) -> list[str]:
    if quat_order == "wxyz":
        return ["qw", "qx", "qy", "qz"]
    if quat_order == "xyzw":
        return ["qx", "qy", "qz", "qw"]
    raise ValueError(f"Unsupported quat_order: {quat_order}")


def _dim_names_for_quat_order(quat_order: str) -> list[str]:
    q = _quat_labels(quat_order)
    return [
        "left_x",
        "left_y",
        "left_z",
        f"left_{q[0]}",
        f"left_{q[1]}",
        f"left_{q[2]}",
        f"left_{q[3]}",
        "left_gripper",
        "right_x",
        "right_y",
        "right_z",
        f"right_{q[0]}",
        f"right_{q[1]}",
        f"right_{q[2]}",
        f"right_{q[3]}",
        "right_gripper",
    ]


def _extract_order_from_dict(d: dict[str, Any], key_path: list[str]) -> str | None:
    cur: Any = d
    for k in key_path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    if isinstance(cur, str) and cur in {"xyzw", "wxyz"}:
        return cur
    return None


def _infer_quat_order(obj: Any, frames: list[dict[str, Any]], preferred: str | None = None) -> str:
    if preferred in {"xyzw", "wxyz"}:
        return preferred

    if isinstance(obj, dict):
        for kp in [
            ["metadata", "fk_quaternion_order_output"],
            ["metadata", "fk_quat_order_output"],
            ["sim_ee_append_meta", "sim_quat_order_output"],
            ["sim_ee_append_meta", "fk_quat_order_output"],
        ]:
            v = _extract_order_from_dict(obj, kp)
            if v is not None:
                return v

    if frames:
        meta = frames[0].get("observation.ee_pose_sim_meta")
        if isinstance(meta, dict):
            for k in ["quat_order_output", "fk_quat_order_output"]:
                v = meta.get(k)
                if isinstance(v, str) and v in {"xyzw", "wxyz"}:
                    return v

    # Isaac/USD canonical default in this workflow.
    return "wxyz"


def _reorder_quat4(quat: np.ndarray, in_order: str, out_order: str) -> np.ndarray:
    if in_order == out_order:
        return quat
    if in_order == "xyzw" and out_order == "wxyz":
        return quat[..., [3, 0, 1, 2]]
    if in_order == "wxyz" and out_order == "xyzw":
        return quat[..., [1, 2, 3, 0]]
    raise ValueError(f"Unsupported quaternion reorder: {in_order} -> {out_order}")


def _reorder_pose16(arr: np.ndarray, in_order: str, out_order: str) -> np.ndarray:
    if in_order == out_order:
        return arr
    out = np.array(arr, copy=True)
    out[:, 3:7] = _reorder_quat4(arr[:, 3:7], in_order, out_order)
    out[:, 11:15] = _reorder_quat4(arr[:, 11:15], in_order, out_order)
    return out


def _align_frames(
    computed_frames: list[dict[str, Any]],
    sim_frames: list[dict[str, Any]],
    computed_source: str,
    sim_source: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float | int]]]:
    comp_map: dict[int, tuple[np.ndarray, float]] = {}
    sim_map: dict[int, tuple[np.ndarray, float]] = {}

    for i, fr in enumerate(computed_frames):
        k, ts = _frame_key(fr, i)
        comp_map[k] = (_to_vec16(fr, computed_source), ts)
    for i, fr in enumerate(sim_frames):
        k, ts = _frame_key(fr, i)
        sim_map[k] = (_to_vec16(fr, sim_source), ts)

    common_keys = sorted(set(comp_map.keys()) & set(sim_map.keys()))
    if not common_keys:
        raise ValueError("No overlapping frame_index values between computed and sim files.")

    comp_rows = []
    sim_rows = []
    align_info: list[dict[str, float | int]] = []
    for k in common_keys:
        comp_vec, comp_ts = comp_map[k]
        sim_vec, sim_ts = sim_map[k]
        comp_rows.append(comp_vec)
        sim_rows.append(sim_vec)
        align_info.append(
            {
                "frame_index": int(k),
                "computed_timestamp": float(comp_ts),
                "sim_timestamp": float(sim_ts),
                "timestamp_abs_diff": float(abs(comp_ts - sim_ts)),
            }
        )

    return np.stack(comp_rows, axis=0), np.stack(sim_rows, axis=0), align_info


def _quat_xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    return quat_xyzw[..., [3, 0, 1, 2]]


def _quat_to_wxyz(quat: np.ndarray, quat_order: str) -> np.ndarray:
    if quat_order == "wxyz":
        return quat
    if quat_order == "xyzw":
        return _quat_xyzw_to_wxyz(quat)
    raise ValueError(f"Unsupported quat_order: {quat_order}")


def _quat_angular_error_deg(q_a: np.ndarray, q_b: np.ndarray, quat_order: str) -> np.ndarray:
    qa = _quat_to_wxyz(np.asarray(q_a, dtype=np.float64), quat_order)
    qb = _quat_to_wxyz(np.asarray(q_b, dtype=np.float64), quat_order)

    qa = qa / np.maximum(np.linalg.norm(qa, axis=1, keepdims=True), 1e-12)
    qb = qb / np.maximum(np.linalg.norm(qb, axis=1, keepdims=True), 1e-12)
    dots = np.sum(qa * qb, axis=1)
    dots = np.clip(np.abs(dots), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _norm_rows(arr: np.ndarray) -> np.ndarray:
    return np.linalg.norm(arr, axis=1)


def _error_summary_1d(values: np.ndarray) -> dict[str, float]:
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "rmse": _rmse(vals),
        "p95": float(np.percentile(vals, 95)),
        "max": float(np.max(vals)),
    }


def _pose_error_summary(comp_arr: np.ndarray, sim_arr: np.ndarray, quat_order: str) -> dict[str, Any]:
    left_pos_delta = comp_arr[:, 0:3] - sim_arr[:, 0:3]
    right_pos_delta = comp_arr[:, 8:11] - sim_arr[:, 8:11]
    left_ang_deg = _quat_angular_error_deg(comp_arr[:, 3:7], sim_arr[:, 3:7], quat_order)
    right_ang_deg = _quat_angular_error_deg(comp_arr[:, 11:15], sim_arr[:, 11:15], quat_order)

    both_pos_delta = np.vstack([left_pos_delta, right_pos_delta])
    both_ang_deg = np.concatenate([left_ang_deg, right_ang_deg], axis=0)

    def _arm_payload(pos_delta: np.ndarray, ang_deg: np.ndarray, grip_delta: np.ndarray) -> dict[str, Any]:
        return {
            "position_rmse_xyz_m": [_rmse(pos_delta[:, i]) for i in range(3)],
            "position_rmse_norm_m": _rmse(_norm_rows(pos_delta)),
            "position_error_norm_m": _error_summary_1d(_norm_rows(pos_delta)),
            "orientation_angle_error_deg": _error_summary_1d(ang_deg),
            "gripper_rmse": _rmse(grip_delta),
        }

    return {
        "left": _arm_payload(left_pos_delta, left_ang_deg, comp_arr[:, 7] - sim_arr[:, 7]),
        "right": _arm_payload(right_pos_delta, right_ang_deg, comp_arr[:, 15] - sim_arr[:, 15]),
        "both_arms": {
            "position_rmse_xyz_m": [_rmse(both_pos_delta[:, i]) for i in range(3)],
            "position_rmse_norm_m": _rmse(_norm_rows(both_pos_delta)),
            "position_error_norm_m": _error_summary_1d(_norm_rows(both_pos_delta)),
            "orientation_angle_error_deg": _error_summary_1d(both_ang_deg),
            "gripper_rmse": _rmse(np.concatenate([comp_arr[:, 7] - sim_arr[:, 7], comp_arr[:, 15] - sim_arr[:, 15]])),
        },
    }


def compare(
    computed_json: Path,
    sim_json: Path,
    mode_decimals: int,
    computed_quat_order: str,
    sim_quat_order: str,
    target_quat_order: str,
    computed_source: str,
    sim_source: str,
) -> dict[str, Any]:
    comp_obj = _load_json(computed_json)
    sim_obj = _load_json(sim_json)
    comp_frames = _as_frames(comp_obj)
    sim_frames = _as_frames(sim_obj)
    comp_order = _infer_quat_order(
        comp_obj,
        comp_frames,
        None if computed_quat_order == "auto" else computed_quat_order,
    )
    sim_order = _infer_quat_order(
        sim_obj,
        sim_frames,
        None if sim_quat_order == "auto" else sim_quat_order,
    )

    same_file = computed_json.resolve() == sim_json.resolve()
    if same_file and computed_source == "auto" and sim_source == "auto":
        computed_source = "fk"
        sim_source = "sim"

    comp_arr, sim_arr, align_info = _align_frames(
        comp_frames,
        sim_frames,
        computed_source=computed_source,
        sim_source=sim_source,
    )
    comp_arr = _reorder_pose16(comp_arr, comp_order, target_quat_order)
    sim_arr = _reorder_pose16(sim_arr, sim_order, target_quat_order)
    dim_names = _dim_names_for_quat_order(target_quat_order)

    err_signed = comp_arr - sim_arr
    err_abs = np.abs(err_signed)

    per_dim: dict[str, Any] = {}
    for i, name in enumerate(dim_names):
        per_dim[name] = {
            "rmse": _rmse(err_signed[:, i]),
            "abs_error": _dimension_stats(err_abs[:, i], mode_decimals=mode_decimals),
            "signed_error": _dimension_stats(err_signed[:, i], mode_decimals=mode_decimals),
        }
    pose_summary = _pose_error_summary(comp_arr, sim_arr, target_quat_order)

    return {
        "metadata": {
            "computed_json": str(computed_json.resolve()),
            "sim_json": str(sim_json.resolve()),
            "matched_frames": int(err_abs.shape[0]),
            "computed_source": computed_source,
            "sim_source": sim_source,
            "computed_quat_order_input": comp_order,
            "sim_quat_order_input": sim_order,
            "quat_order_compared_in": target_quat_order,
            "dimensions": dim_names,
            "mode_note": f"mode_approx is computed after rounding to {mode_decimals} decimals",
        },
        "timing_alignment_summary": {
            "timestamp_abs_diff_min": float(np.min([x["timestamp_abs_diff"] for x in align_info])),
            "timestamp_abs_diff_median": float(np.median([x["timestamp_abs_diff"] for x in align_info])),
            "timestamp_abs_diff_max": float(np.max([x["timestamp_abs_diff"] for x in align_info])),
        },
        "pose_error_summary": pose_summary,
        "per_dimension": per_dim,
        "frame_alignment": align_info,
    }


def _write_csv(stats: dict[str, Any], csv_path: Path) -> None:
    headers = [
        "dimension",
        "error_type",
        "min",
        "max",
        "median",
        "mode_approx",
        "mode_count",
        "p5",
        "p25",
        "p75",
        "p95",
        "rmse",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for dim, dim_payload in stats["per_dimension"].items():
            for err_type in ["abs_error", "signed_error"]:
                row = {"dimension": dim, "error_type": err_type}
                row.update(dim_payload[err_type])
                row["rmse"] = dim_payload["rmse"]
                w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare computed vs sim EE replay outputs and compute per-dimension error stats."
    )
    parser.add_argument(
        "--computed-json",
        type=Path,
        default=Path("dik_solver_workflow/output/episode_200_replay_ee.json"),
        help="Path to computed EE replay JSON.",
    )
    parser.add_argument(
        "--sim-json",
        type=Path,
        default=Path("dik_solver_workflow/output/episode_200_with_sim_ee.json"),
        help="Path to sim EE replay JSON.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("dik_solver_workflow/output/episode_200_ee_error_stats.json"),
        help="Path to output JSON stats file.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("dik_solver_workflow/output/episode_200_ee_error_stats.csv"),
        help="Path to output CSV stats table.",
    )
    parser.add_argument(
        "--mode-decimals",
        type=int,
        default=6,
        help="Rounding decimals used for approximate mode on continuous values.",
    )
    parser.add_argument(
        "--computed-quat-order",
        type=str,
        default="auto",
        choices=["auto", "xyzw", "wxyz"],
        help="Quaternion order in computed file. Use auto to infer from metadata.",
    )
    parser.add_argument(
        "--sim-quat-order",
        type=str,
        default="auto",
        choices=["auto", "xyzw", "wxyz"],
        help="Quaternion order in sim file. Use auto to infer from metadata.",
    )
    parser.add_argument(
        "--target-quat-order",
        type=str,
        default="wxyz",
        choices=["xyzw", "wxyz"],
        help="Quaternion order used during comparison and in output dimension labels.",
    )
    parser.add_argument(
        "--computed-source",
        type=str,
        default="auto",
        choices=["auto", "fk", "sim"],
        help="Source key group for computed input (auto/fk/sim).",
    )
    parser.add_argument(
        "--sim-source",
        type=str,
        default="auto",
        choices=["auto", "fk", "sim"],
        help="Source key group for sim input (auto/fk/sim).",
    )
    args = parser.parse_args()

    if not args.computed_json.exists():
        raise FileNotFoundError(f"Computed JSON not found: {args.computed_json}")
    if not args.sim_json.exists():
        raise FileNotFoundError(f"Sim JSON not found: {args.sim_json}")

    stats = compare(
        computed_json=args.computed_json,
        sim_json=args.sim_json,
        mode_decimals=args.mode_decimals,
        computed_quat_order=args.computed_quat_order,
        sim_quat_order=args.sim_quat_order,
        target_quat_order=args.target_quat_order,
        computed_source=args.computed_source,
        sim_source=args.sim_source,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    _write_csv(stats, args.out_csv)

    print(f"[OK] Wrote JSON stats: {args.out_json.resolve()}")
    print(f"[OK] Wrote CSV stats:  {args.out_csv.resolve()}")
    print(f"[INFO] Matched frames: {stats['metadata']['matched_frames']}")
    left = stats["pose_error_summary"]["left"]
    right = stats["pose_error_summary"]["right"]
    print(
        "[INFO] Left: pos_rmse_norm_m="
        f"{left['position_rmse_norm_m']:.6f}, ang_rmse_deg={left['orientation_angle_error_deg']['rmse']:.6f}"
    )
    print(
        "[INFO] Right: pos_rmse_norm_m="
        f"{right['position_rmse_norm_m']:.6f}, ang_rmse_deg={right['orientation_angle_error_deg']['rmse']:.6f}"
    )


if __name__ == "__main__":
    main()
