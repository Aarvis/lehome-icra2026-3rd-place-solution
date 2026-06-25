#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import OPENPI_POLICY_DIR, OPENPI_SRC, REAL_DATASET_ROOT, artifacts_path


JOINTS_6D = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

_TRANSFORMER: Any | None = None


def _add_openpi_to_path(openpi_src: Path) -> None:
    src = str(openpi_src.resolve())
    if src not in sys.path:
        sys.path.insert(0, src)


def _init_worker(
    openpi_src: str,
    fk_json_path: str,
    camera_config_json_path: str,
    state_unit: str,
    dataset_joint_order_csv: str,
    pose_quat_order: str,
) -> None:
    global _TRANSFORMER
    _add_openpi_to_path(Path(openpi_src))
    from openpi.policies.lehome_camera_cv.fk_camera_transform import get_transformer_cached

    _TRANSFORMER = get_transformer_cached(
        fk_json_path=fk_json_path,
        camera_config_json_path=camera_config_json_path,
        state_unit=state_unit,
        dataset_joint_order_csv=dataset_joint_order_csv,
        pose_quat_order=pose_quat_order,
    )


def _find_action_column(schema_names: set[str], requested: str) -> str:
    if requested != "auto":
        if requested not in schema_names:
            raise ValueError(f"Requested action column {requested!r} not found. Available: {sorted(schema_names)}")
        return requested
    for candidate in ("actions", "action"):
        if candidate in schema_names:
            return candidate
    raise ValueError(f"No action column found. Tried actions/action. Available: {sorted(schema_names)}")


def _to_2d(values: Any, *, file_path: str, column: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{file_path}: column {column!r} is not 2D after loading; got shape {arr.shape}")
    if arr.shape[1] != 12:
        raise ValueError(f"{file_path}: column {column!r} must be 12D; got shape {arr.shape}")
    return arr


def _empty_stats() -> dict[str, np.ndarray]:
    return {
        "min_deg": np.full(12, np.inf, dtype=np.float64),
        "max_deg": np.full(12, -np.inf, dtype=np.float64),
        "count": np.zeros(12, dtype=np.int64),
    }


def _scan_one(path_text: str, state_column: str, action_column_arg: str, ik_kwargs: dict[str, Any]) -> dict[str, Any]:
    if _TRANSFORMER is None:
        raise RuntimeError("Worker transformer was not initialized.")

    file_path = Path(path_text)
    parquet_file = pq.ParquetFile(file_path)
    schema_names = set(parquet_file.schema_arrow.names)
    if state_column not in schema_names:
        raise ValueError(f"{file_path}: state column {state_column!r} not found")
    action_column = _find_action_column(schema_names, action_column_arg)

    table = pq.read_table(file_path, columns=[state_column, action_column])
    states = _to_2d(table[state_column].to_pylist(), file_path=path_text, column=state_column)
    actions = _to_2d(table[action_column].to_pylist(), file_path=path_text, column=action_column)
    if states.shape[0] != actions.shape[0]:
        raise ValueError(f"{file_path}: state/action row mismatch: {states.shape[0]} vs {actions.shape[0]}")

    local_min = np.full(12, np.inf, dtype=np.float64)
    local_max = np.full(12, -np.inf, dtype=np.float64)
    local_count = np.zeros(12, dtype=np.int64)

    for obs12, action12 in zip(states, actions, strict=True):
        # Full round-trip path:
        #   observation 12D -> FK 16D camera pose
        #   action 12D      -> FK 16D camera pose
        #   action pose + current observation joints -> DIK-estimated 12D action
        _ = _TRANSFORMER.state12_to_camera_pose16(obs12)
        action_cam16 = _TRANSFORMER.state12_to_camera_pose16(action12)
        action_world16 = _TRANSFORMER.camera_pose16_to_world_pose16(action_cam16)
        q_hat = _TRANSFORMER.solve_world_pose16_to_state12(
            target_pose16_world=action_world16,
            q_state12_current=obs12,
            **ik_kwargs,
        )
        q_hat_deg = np.rad2deg(np.asarray(q_hat[:12], dtype=np.float64))
        finite = np.isfinite(q_hat_deg)
        if np.any(finite):
            local_min[finite] = np.minimum(local_min[finite], q_hat_deg[finite])
            local_max[finite] = np.maximum(local_max[finite], q_hat_deg[finite])
            local_count[finite] += 1

    return {
        "frames": int(states.shape[0]),
        "min_deg": local_min,
        "max_deg": local_max,
        "count": local_count,
    }


def _merge_into(dst: dict[str, np.ndarray], src: dict[str, np.ndarray]) -> None:
    dst["min_deg"] = np.minimum(dst["min_deg"], src["min_deg"])
    dst["max_deg"] = np.maximum(dst["max_deg"], src["max_deg"])
    dst["count"] += src["count"]


def _dim_name(dim: int) -> tuple[str, str, str]:
    if dim < 6:
        arm = "left"
        joint = JOINTS_6D[dim]
    else:
        arm = "right"
        joint = JOINTS_6D[dim - 6]
    return arm, joint, f"{arm}_{joint}"


def _rows_for_stats(stats: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows = []
    for dim in range(12):
        arm, joint, dim_name = _dim_name(dim)
        rows.append(
            {
                "source": "dik_estimated_action",
                "dim": dim,
                "dim_name": dim_name,
                "arm": arm,
                "joint": joint,
                "min_deg": float(stats["min_deg"][dim]),
                "max_deg": float(stats["max_deg"][dim]),
                "count": int(stats["count"][dim]),
            }
        )
    return rows


def _print_table(rows: list[dict[str, Any]]) -> None:
    header = f"{'source':<22} {'dim':>3} {'dim_name':<24} {'min_deg':>12} {'max_deg':>12} {'count':>10}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['source']:<22} {row['dim']:>3} {row['dim_name']:<24} "
            f"{row['min_deg']:>12.6f} {row['max_deg']:>12.6f} {row['count']:>10}"
        )


def main() -> None:
    policy_data_dir = OPENPI_POLICY_DIR
    parser = argparse.ArgumentParser(
        description=(
            "Run real dataset frames through FK(action)->DIK with observation as the per-frame "
            "initial condition, then report min/max of the estimated 12D action in degrees."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REAL_DATASET_ROOT,
    )
    parser.add_argument("--glob", type=str, default="data/**/*.parquet")
    parser.add_argument("--openpi-src", type=Path, default=OPENPI_SRC)
    parser.add_argument("--fk-json", type=Path, default=policy_data_dir / "real_so101_fk_from_usd_common.json")
    parser.add_argument("--camera-config-json", type=Path, default=policy_data_dir / "real_top_camera_config_runtime_cv.json")
    parser.add_argument("--state-column", type=str, default="observation.state")
    parser.add_argument("--action-column", type=str, default="auto", help="auto, actions, or action")
    parser.add_argument(
        "--dataset-joint-order-csv",
        type=str,
        default="shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper",
    )
    parser.add_argument("--state-unit", type=str, default="rad", choices=("rad", "deg"))
    parser.add_argument("--pose-quat-order", type=str, default="wxyz", choices=("wxyz", "xyzw"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-files", type=int, default=0, help="0 means scan all matching parquets.")
    parser.add_argument("--damping", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--line-search-alphas-csv", type=str, default="1,0.5,0.25,0.05,1.5,2")
    parser.add_argument("--fallback-tol-factor", type=float, default=1.1)
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--rot-weight", type=float, default=1.0)
    parser.add_argument("--max-iters", type=int, default=80)
    parser.add_argument("--tol-pos-m", type=float, default=1e-4)
    parser.add_argument("--tol-rot-deg", type=float, default=0.2)
    parser.add_argument("--max-step-norm", type=float, default=0.2)
    parser.add_argument("--no-enforce-limits", action="store_true")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=artifacts_path("real_dataset", "scan_real_dik_estimated_action_ranges.csv"),
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")
    if not args.openpi_src.exists():
        raise FileNotFoundError(f"OpenPI src not found: {args.openpi_src}")
    if not args.fk_json.exists():
        raise FileNotFoundError(f"FK JSON not found: {args.fk_json}")
    if not args.camera_config_json.exists():
        raise FileNotFoundError(f"Camera config JSON not found: {args.camera_config_json}")

    files = sorted(root.glob(args.glob))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root} with glob {args.glob!r}")
    if args.max_files > 0:
        files = files[: args.max_files]

    line_search_alphas = tuple(
        float(v.strip()) for v in str(args.line_search_alphas_csv).split(",") if v.strip()
    )
    ik_kwargs = {
        "damping": float(args.damping),
        "alpha": float(args.alpha),
        "line_search_alphas": line_search_alphas,
        "fallback_tol_factor": float(args.fallback_tol_factor),
        "pos_weight": float(args.pos_weight),
        "rot_weight": float(args.rot_weight),
        "max_iters": int(args.max_iters),
        "tol_pos_m": float(args.tol_pos_m),
        "tol_rot_deg": float(args.tol_rot_deg),
        "max_step_norm": float(args.max_step_norm),
        "enforce_limits": not bool(args.no_enforce_limits),
    }

    stats = _empty_stats()
    frames = 0
    workers = max(1, int(args.workers))
    worker_args = (
        str(args.openpi_src),
        str(args.fk_json),
        str(args.camera_config_json),
        str(args.state_unit),
        str(args.dataset_joint_order_csv),
        str(args.pose_quat_order),
    )

    if workers == 1:
        _init_worker(*worker_args)
        for done, file_path in enumerate(files, start=1):
            result = _scan_one(str(file_path), args.state_column, args.action_column, ik_kwargs)
            frames += result["frames"]
            _merge_into(stats, result)
            if done % 25 == 0 or done == len(files):
                print(f"scanned {done}/{len(files)} files", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=worker_args) as executor:
            futures = [
                executor.submit(_scan_one, str(file_path), args.state_column, args.action_column, ik_kwargs)
                for file_path in files
            ]
            for done, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                frames += result["frames"]
                _merge_into(stats, result)
                if done % 25 == 0 or done == len(futures):
                    print(f"scanned {done}/{len(futures)} files", flush=True)

    rows = _rows_for_stats(stats)

    print(f"root: {root}")
    print(f"fk_json: {args.fk_json.resolve()}")
    print(f"camera_config_json: {args.camera_config_json.resolve()}")
    print(f"parquet files: {len(files)}")
    print(f"frames: {frames}")
    print(f"workers: {workers}")
    print()
    _print_table(rows)

    if str(args.out_csv).strip():
        out_csv = args.out_csv.resolve()
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print()
        print(f"Saved CSV: {out_csv}")


if __name__ == "__main__":
    main()
