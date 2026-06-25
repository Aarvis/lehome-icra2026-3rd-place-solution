#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import roundtrip_eval as base
from common.release_paths import OPENPI_POLICY_DIR, OPENPI_SRC, REAL_DATASET_ROOT, artifacts_path


DEFAULT_ROOT = REAL_DATASET_ROOT
DEFAULT_OPENPI_SRC = OPENPI_SRC
DEFAULT_POLICY_DATA_DIR = OPENPI_POLICY_DIR
DEFAULT_FK_JSON = DEFAULT_POLICY_DATA_DIR / "real_so101_fk_from_usd_common.json"
DEFAULT_CAMERA_JSON = DEFAULT_POLICY_DATA_DIR / "real_top_camera_config_runtime_cv.json"


def _prepare_transforms(args):
    base._prepare_import_path(args.openpi_src.resolve())
    from openpi.policies.lehome_camera_cv_policy import LehomeCameraCVInputs, LehomeCameraCVOutputs
    from openpi.training.config import LeRobotLehomeCameraCVMultiCoTrainDataConfig

    data_cfg = LeRobotLehomeCameraCVMultiCoTrainDataConfig()
    model_type = base._parse_model_type(args.model_type)
    input_tf = LehomeCameraCVInputs(
        model_type=model_type,
        fk_json_path=str(args.fk_json.resolve()),
        camera_config_json_path=str(args.camera_json.resolve()),
        state_unit=str(args.state_unit),
        dataset_joint_order_csv=str(args.dataset_joint_order),
        pose_quat_order=str(args.pose_quat_order),
    )
    output_tf = LehomeCameraCVOutputs(
        model_action_dim=int(data_cfg.action_dim),
        output_action_dim=int(data_cfg.output_action_dim),
        fk_json_path=str(args.fk_json.resolve()),
        camera_config_json_path=str(args.camera_json.resolve()),
        state_unit=str(args.state_unit),
        dataset_joint_order_csv=str(args.dataset_joint_order),
        pose_quat_order=str(args.pose_quat_order),
        damping=float(args.damping),
        alpha=float(args.alpha),
        line_search_alphas_csv=str(args.line_search_alphas),
        fallback_tol_factor=float(args.fallback_tol_factor),
        pos_weight=float(args.pos_weight),
        rot_weight=float(args.rot_weight),
        max_iters=int(args.max_iters),
        tol_pos_m=float(args.tol_pos_m),
        tol_rot_deg=float(args.tol_rot_deg),
        max_step_norm=float(args.max_step_norm),
        enforce_limits=bool(args.enforce_limits),
    )
    return input_tf, output_tf


def _selected_frame_count(length: int, *, frame_stride: int, max_frames_per_episode: int) -> int:
    count = len(range(0, length, max(frame_stride, 1)))
    if max_frames_per_episode > 0:
        count = min(count, max_frames_per_episode)
    return count


def _evaluate_parquet_worker(file_path_str: str, root_str: str, cfg: dict[str, Any]) -> dict[str, Any]:
    base._prepare_import_path(Path(str(cfg["openpi_src"])))

    from openpi.policies.lehome_camera_cv_policy import LehomeCameraCVInputs, LehomeCameraCVOutputs

    model_type = base._parse_model_type(str(cfg["model_type"]))
    input_tf = LehomeCameraCVInputs(
        model_type=model_type,
        fk_json_path=str(cfg["fk_json"]),
        camera_config_json_path=str(cfg["camera_json"]),
        state_unit=str(cfg["state_unit"]),
        dataset_joint_order_csv=str(cfg["dataset_joint_order"]),
        pose_quat_order=str(cfg["pose_quat_order"]),
    )
    output_tf = LehomeCameraCVOutputs(
        model_action_dim=int(cfg["action_dim"]),
        output_action_dim=int(cfg["output_action_dim"]),
        fk_json_path=str(cfg["fk_json"]),
        camera_config_json_path=str(cfg["camera_json"]),
        state_unit=str(cfg["state_unit"]),
        dataset_joint_order_csv=str(cfg["dataset_joint_order"]),
        pose_quat_order=str(cfg["pose_quat_order"]),
        damping=float(cfg["damping"]),
        alpha=float(cfg["alpha"]),
        line_search_alphas_csv=str(cfg["line_search_alphas"]),
        fallback_tol_factor=float(cfg["fallback_tol_factor"]),
        pos_weight=float(cfg["pos_weight"]),
        rot_weight=float(cfg["rot_weight"]),
        max_iters=int(cfg["max_iters"]),
        tol_pos_m=float(cfg["tol_pos_m"]),
        tol_rot_deg=float(cfg["tol_rot_deg"]),
        max_step_norm=float(cfg["max_step_norm"]),
        enforce_limits=bool(cfg["enforce_limits"]),
    )

    file_path = Path(file_path_str)
    root = Path(root_str)
    try:
        states, actions, episode_indices = base._load_file_arrays(
            file_path,
            state_column=str(cfg["state_column"]),
            action_column=str(cfg["action_column"]),
        )
        records: list[dict[str, Any]] = []
        pos_err_all: list[float] = []
        rot_err_all: list[float] = []
        pos_err_left: list[float] = []
        pos_err_right: list[float] = []
        rot_err_left: list[float] = []
        rot_err_right: list[float] = []
        frames_total = 0

        unique_episode_indices = np.unique(episode_indices)
        for episode_index in unique_episode_indices:
            episode_index_int = int(episode_index)
            mask = episode_indices == episode_index_int
            episode_ref = f"{file_path.relative_to(root)}::episode_index={episode_index_int}"
            rec = base._evaluate_episode_arrays(
                episode_ref=episode_ref,
                states=states[mask],
                actions=actions[mask],
                input_tf=input_tf,
                output_tf=output_tf,
                cfg=cfg,
            )
            frames_total += int(rec["frames"])
            pos_err_all.extend(rec["pos_all"])
            pos_err_left.extend(rec["pos_left"])
            pos_err_right.extend(rec["pos_right"])
            rot_err_all.extend(rec["rot_all"])
            rot_err_left.extend(rec["rot_left"])
            rot_err_right.extend(rec["rot_right"])
            records.append(
                {
                    "episode_ref": rec["episode_ref"],
                    "frames": int(rec["frames"]),
                    "ee_position_error_m": rec["ee_position_error_m"],
                    "ee_orientation_error_deg": rec["ee_orientation_error_deg"],
                }
            )

        return {
            "ok": True,
            "file": str(file_path),
            "rows": int(states.shape[0]),
            "episodes": records,
            "frames": frames_total,
            "pos_all": pos_err_all,
            "pos_left": pos_err_left,
            "pos_right": pos_err_right,
            "rot_all": rot_err_all,
            "rot_left": rot_err_left,
            "rot_right": rot_err_right,
        }
    except Exception as exc:
        return {"ok": False, "file": str(file_path), "error": repr(exc)}


def main() -> None:
    base._prepare_import_path(DEFAULT_OPENPI_SRC)
    from openpi.training.config import LeRobotLehomeCameraCVMultiCoTrainDataConfig

    data_cfg = LeRobotLehomeCameraCVMultiCoTrainDataConfig()

    parser = argparse.ArgumentParser(
        description="Real-dataset optimized FK/IK roundtrip test for LeRobot parquet files."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=None,
        help="Optional single parquet to process. If omitted, all files matching --glob are processed.",
    )
    parser.add_argument("--glob", type=str, default="data/**/*.parquet")
    parser.add_argument("--max-parquets", type=int, default=0, help="0 means all matching parquets.")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--state-column", type=str, default=base.STATE_COLUMN)
    parser.add_argument("--action-column", type=str, default="auto", help="auto, action, or actions")
    parser.add_argument("--openpi-src", type=Path, default=DEFAULT_OPENPI_SRC)
    parser.add_argument("--fk-json", type=Path, default=DEFAULT_FK_JSON)
    parser.add_argument("--camera-json", type=Path, default=DEFAULT_CAMERA_JSON)
    parser.add_argument("--state-unit", type=str, choices=("rad", "deg"), default=data_cfg.state_unit)
    parser.add_argument("--dataset-joint-order", type=str, default=data_cfg.inference_dataset_joint_order_csv)
    parser.add_argument("--pose-quat-order", type=str, choices=("wxyz", "xyzw"), default=data_cfg.pose_quat_order)
    parser.add_argument("--model-type", type=str, default="pi05", help="pi0 | pi05 | pi0_fast")
    parser.add_argument("--damping", type=float, default=data_cfg.damping)
    parser.add_argument("--alpha", type=float, default=data_cfg.alpha)
    parser.add_argument("--line-search-alphas", type=str, default=data_cfg.line_search_alphas_csv)
    parser.add_argument("--fallback-tol-factor", type=float, default=data_cfg.fallback_tol_factor)
    parser.add_argument("--pos-weight", type=float, default=data_cfg.pos_weight)
    parser.add_argument("--rot-weight", type=float, default=data_cfg.rot_weight)
    parser.add_argument("--max-iters", type=int, default=data_cfg.max_iters)
    parser.add_argument("--tol-pos-m", type=float, default=data_cfg.tol_pos_m)
    parser.add_argument("--tol-rot-deg", type=float, default=data_cfg.tol_rot_deg)
    parser.add_argument("--max-step-norm", type=float, default=data_cfg.max_step_norm)
    parser.add_argument("--enforce-limits", dest="enforce_limits", action="store_true", default=data_cfg.enforce_limits)
    parser.add_argument("--no-enforce-limits", dest="enforce_limits", action="store_false")
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames-per-episode", type=int, default=0, help="0 means all frames.")
    parser.add_argument("--max-episodes", type=int, default=0, help="0 means all episodes.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=artifacts_path("real_dataset", "check_2", "real_roundtrip.json"),
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")
    if args.parquet is not None:
        parquet_path = args.parquet if args.parquet.is_absolute() else root / args.parquet
        parquet_files = [parquet_path.resolve()]
        if not parquet_files[0].exists():
            raise FileNotFoundError(f"Parquet not found: {parquet_files[0]}")
    else:
        parquet_files = sorted(root.glob(args.glob))
        if args.max_parquets > 0:
            parquet_files = parquet_files[: args.max_parquets]
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found under {root} with glob {args.glob!r}")
    if not args.fk_json.resolve().exists():
        raise FileNotFoundError(f"FK JSON not found: {args.fk_json.resolve()}")
    if not args.camera_json.resolve().exists():
        raise FileNotFoundError(f"Camera JSON not found: {args.camera_json.resolve()}")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    print(f"root: {root}")
    if args.parquet is not None:
        print(f"parquet: {parquet_files[0]}")
    else:
        print(f"parquet files: {len(parquet_files)}")
        print(f"glob: {args.glob}")
    print(f"fk json: {args.fk_json.resolve()}")
    print(f"camera json: {args.camera_json.resolve()}")
    print(f"workers: {args.workers}")

    frame_stride = max(int(args.frame_stride), 1)
    max_frames_per_episode = max(int(args.max_frames_per_episode), 0)

    cfg = {
        "pose_quat_order": str(args.pose_quat_order),
        "frame_stride": frame_stride,
        "max_frames_per_episode": max_frames_per_episode,
        "openpi_src": str(args.openpi_src.resolve()),
        "fk_json": str(args.fk_json.resolve()),
        "camera_json": str(args.camera_json.resolve()),
        "state_unit": str(args.state_unit),
        "dataset_joint_order": str(args.dataset_joint_order),
        "model_type": str(args.model_type),
        "state_column": str(args.state_column),
        "action_column": str(args.action_column),
        "action_dim": int(data_cfg.action_dim),
        "output_action_dim": int(data_cfg.output_action_dim),
        "damping": float(args.damping),
        "alpha": float(args.alpha),
        "line_search_alphas": str(args.line_search_alphas),
        "fallback_tol_factor": float(args.fallback_tol_factor),
        "pos_weight": float(args.pos_weight),
        "rot_weight": float(args.rot_weight),
        "max_iters": int(args.max_iters),
        "tol_pos_m": float(args.tol_pos_m),
        "tol_rot_deg": float(args.tol_rot_deg),
        "max_step_norm": float(args.max_step_norm),
        "enforce_limits": bool(args.enforce_limits),
    }

    print("DIK/IK config params:")
    print(f"  source: openpi.training.config.LeRobotLehomeCameraCVMultiCoTrainDataConfig")
    print(f"  action_dim: {cfg['action_dim']}")
    print(f"  output_action_dim: {cfg['output_action_dim']}")
    print(f"  damping: {cfg['damping']}")
    print(f"  alpha: {cfg['alpha']}")
    print(f"  line_search_alphas: {cfg['line_search_alphas']}")
    print(f"  fallback_tol_factor: {cfg['fallback_tol_factor']}")
    print(f"  pos_weight: {cfg['pos_weight']}")
    print(f"  rot_weight: {cfg['rot_weight']}")
    print(f"  max_iters: {cfg['max_iters']}")
    print(f"  tol_pos_m: {cfg['tol_pos_m']}")
    print(f"  tol_rot_deg: {cfg['tol_rot_deg']}")
    print(f"  max_step_norm: {cfg['max_step_norm']}")
    print(f"  enforce_limits: {cfg['enforce_limits']}")

    pos_err_all: list[float] = []
    rot_err_all: list[float] = []
    pos_err_left: list[float] = []
    pos_err_right: list[float] = []
    rot_err_left: list[float] = []
    rot_err_right: list[float] = []
    episode_records: list[dict[str, Any]] = []
    frames_total = 0
    parquets_processed = 0
    rows_total = 0

    failures: list[dict[str, str]] = []

    def consume_result(result: dict[str, Any]) -> None:
        nonlocal parquets_processed, rows_total, frames_total
        if not result.get("ok"):
            failures.append(
                {
                    "file": str(result.get("file", "")),
                    "error": str(result.get("error", "")),
                }
            )
            return

        parquets_processed += 1
        rows_total += int(result["rows"])
        frames_total += int(result["frames"])
        pos_err_all.extend(result["pos_all"])
        pos_err_left.extend(result["pos_left"])
        pos_err_right.extend(result["pos_right"])
        rot_err_all.extend(result["rot_all"])
        rot_err_left.extend(result["rot_left"])
        rot_err_right.extend(result["rot_right"])
        episode_records.extend(result["episodes"])

    if args.workers == 1:
        parquet_iter = tqdm(parquet_files, desc="Parquets", unit="file", dynamic_ncols=True)
        for parquet_path in parquet_iter:
            result = _evaluate_parquet_worker(str(parquet_path), str(root), cfg)
            consume_result(result)
            parquet_iter.set_postfix(
                {
                    "episodes": len(episode_records),
                    "frames": frames_total,
                    "failed": len(failures),
                }
            )
            if args.max_episodes > 0 and len(episode_records) >= args.max_episodes:
                break
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(_evaluate_parquet_worker, str(parquet_path), str(root), cfg)
                for parquet_path in parquet_files
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Parquets", unit="file", dynamic_ncols=True):
                result = future.result()
                consume_result(result)
                if args.max_episodes > 0 and len(episode_records) >= args.max_episodes:
                    break

    if args.max_episodes > 0 and len(episode_records) > args.max_episodes:
        episode_records = episode_records[: args.max_episodes]

    if failures:
        print(f"failures: {len(failures)}")
    if not episode_records:
        raise RuntimeError(f"No episodes processed successfully. Failures: {failures[:5]}")

    dik_params = {
        "damping": float(args.damping),
        "alpha": float(args.alpha),
        "line_search_alphas": [
            float(v.strip()) for v in str(args.line_search_alphas).split(",") if v.strip()
        ],
        "fallback_tol_factor": float(args.fallback_tol_factor),
        "pos_weight": float(args.pos_weight),
        "rot_weight": float(args.rot_weight),
        "max_iters": int(args.max_iters),
        "tol_pos_m": float(args.tol_pos_m),
        "tol_rot_deg": float(args.tol_rot_deg),
        "max_step_norm": float(args.max_step_norm),
        "enforce_limits": bool(args.enforce_limits),
    }

    report = {
        "metadata": {
            "root": str(root),
            "parquet": str(parquet_files[0]) if args.parquet is not None else None,
            "glob": str(args.glob) if args.parquet is None else None,
            "parquets_matched": int(len(parquet_files)),
            "parquets_processed": int(parquets_processed),
            "episodes_processed": int(len(episode_records)),
            "frames_processed": int(frames_total),
            "rows_loaded": int(rows_total),
            "workers": int(args.workers),
            "failures": failures,
            "frame_stride": int(frame_stride),
            "max_frames_per_episode": int(max_frames_per_episode),
            "state_column": args.state_column,
            "action_column": args.action_column,
            "openpi_src": str(args.openpi_src.resolve()),
            "fk_json": str(args.fk_json.resolve()),
            "camera_json": str(args.camera_json.resolve()),
            "state_unit": args.state_unit,
            "dataset_joint_order": args.dataset_joint_order,
            "pose_quat_order": args.pose_quat_order,
            "model_type": args.model_type,
            "policy_transform_classes_tested": [
                "LehomeCameraCVInputs",
                "LehomeCameraCVOutputs",
            ],
            "dik_params_source": (
                "openpi.training.config.LeRobotLehomeCameraCVMultiCoTrainDataConfig"
            ),
            "dik_params": dik_params,
            "ik_params": dik_params,
        },
        "global_summary": {
            "ee_position_error_m": {
                "all_arms": base._summary(pos_err_all),
                "left": base._summary(pos_err_left),
                "right": base._summary(pos_err_right),
            },
            "ee_orientation_error_deg": {
                "all_arms": base._summary(rot_err_all),
                "left": base._summary(rot_err_left),
                "right": base._summary(rot_err_right),
            },
        },
        "episodes": episode_records,
    }

    out_json = args.out_json.resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved stats JSON: {out_json}")
    print(
        "Done: "
        f"episodes={len(episode_records)}, frames_processed={frames_total}, "
        f"arm_frame_samples={len(pos_err_all)}"
    )
    g_pos = report["global_summary"]["ee_position_error_m"]["all_arms"]
    g_rot = report["global_summary"]["ee_orientation_error_deg"]["all_arms"]
    if g_pos and g_rot:
        print(
            "Global all-arms position stats: "
            f"min={g_pos['min']:.6g}, p5={g_pos['p5']:.6g}, median={g_pos['median']:.6g}, "
            f"p75={g_pos['p75']:.6g}, p85={g_pos['p85']:.6g}, p90={g_pos['p90']:.6g}, "
            f"p95={g_pos['p95']:.6g}, p98={g_pos['p98']:.6g}, "
            f"p99={g_pos['p99']:.6g}, p99.5={g_pos['p99_5']:.6g}, p99.9={g_pos['p99_9']:.6g}, "
            f"p99.99={g_pos['p99_99']:.6g}, p99.999={g_pos['p99_999']:.6g}, max={g_pos['max']:.6g}"
        )
        print(
            "Global all-arms orientation stats: "
            f"min={g_rot['min']:.6g}, p5={g_rot['p5']:.6g}, median={g_rot['median']:.6g}, "
            f"p75={g_rot['p75']:.6g}, p85={g_rot['p85']:.6g}, p90={g_rot['p90']:.6g}, "
            f"p95={g_rot['p95']:.6g}, p98={g_rot['p98']:.6g}, "
            f"p99={g_rot['p99']:.6g}, p99.5={g_rot['p99_5']:.6g}, p99.9={g_rot['p99_9']:.6g}, "
            f"p99.99={g_rot['p99_99']:.6g}, p99.999={g_rot['p99_999']:.6g}, max={g_rot['max']:.6g}"
        )


if __name__ == "__main__":
    main()
