#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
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
DEFAULT_OUT_JSON = artifacts_path("real_dataset", "check_3", "output_check3_real_fk_16d_quaternion_continuity.json")
DEFAULT_OUT_FLIPS_CSV = artifacts_path("real_dataset", "check_3", "output_check3_real_fk_16d_quaternion_flips.csv")

QUAT_SLICES = {
    "left": slice(3, 7),
    "right": slice(11, 15),
}
CHECKS = ("observation_start", "action0_to_observation", "action_to_previous_action")


def _normalize_quat(q: np.ndarray) -> tuple[np.ndarray, float]:
    quat = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12:
        return quat.copy(), norm
    return quat / norm, norm


def _empty_check_stats() -> dict[str, Any]:
    return {
        "chunks": 0,
        "start_w_pos": 0,
        "start_w_neg": 0,
        "start_w_zero": 0,
        "pairs": 0,
        "negative_dots": 0,
        "strong_flips": 0,
        "min_dot": None,
        "min_norm": None,
        "max_norm": None,
        "max_abs_norm_error": 0.0,
    }


def _new_stats() -> dict[str, dict[str, dict[str, Any]]]:
    return {check: {arm: _empty_check_stats() for arm in QUAT_SLICES} for check in CHECKS}


def _update_min(current: float | None, value: float) -> float:
    return value if current is None else min(current, value)


def _update_max(current: float | None, value: float) -> float:
    return value if current is None else max(current, value)


def _update_norm_stats(stats: dict[str, Any], norm: float) -> None:
    stats["min_norm"] = _update_min(stats["min_norm"], norm)
    stats["max_norm"] = _update_max(stats["max_norm"], norm)
    stats["max_abs_norm_error"] = max(float(stats["max_abs_norm_error"]), abs(norm - 1.0))


def _update_start_sign(stats: dict[str, Any], q: np.ndarray) -> None:
    if q[0] > 0:
        stats["start_w_pos"] += 1
    elif q[0] < 0:
        stats["start_w_neg"] += 1
    else:
        stats["start_w_zero"] += 1


def _update_pair(
    *,
    stats: dict[str, Any],
    flips: list[dict[str, Any]],
    episode_ref: str,
    chunk_start: int,
    horizon_step: int,
    check: str,
    arm: str,
    prev_q: np.ndarray,
    q: np.ndarray,
) -> None:
    dot = float(np.dot(prev_q, q))
    stats["pairs"] += 1
    stats["min_dot"] = _update_min(stats["min_dot"], dot)
    if dot < 0.0:
        stats["negative_dots"] += 1
        strong_flip = dot < -0.5
        if strong_flip:
            stats["strong_flips"] += 1
        flips.append(
            {
                "episode_ref": episode_ref,
                "chunk_start": int(chunk_start),
                "horizon_step": int(horizon_step),
                "check": check,
                "arm": arm,
                "dot": dot,
                "strong_flip": bool(strong_flip),
                "prev_q": [float(v) for v in prev_q],
                "q": [float(v) for v in q],
            }
        )


def _merge_check_stats(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key in (
        "chunks",
        "start_w_pos",
        "start_w_neg",
        "start_w_zero",
        "pairs",
        "negative_dots",
        "strong_flips",
    ):
        dst[key] += int(src[key])
    for key in ("min_dot", "min_norm"):
        if src[key] is not None:
            dst[key] = src[key] if dst[key] is None else min(dst[key], src[key])
    if src["max_norm"] is not None:
        dst["max_norm"] = src["max_norm"] if dst["max_norm"] is None else max(dst["max_norm"], src["max_norm"])
    dst["max_abs_norm_error"] = max(float(dst["max_abs_norm_error"]), float(src["max_abs_norm_error"]))


def _merge_stats(dst: dict[str, dict[str, dict[str, Any]]], src: dict[str, dict[str, dict[str, Any]]]) -> None:
    for check in CHECKS:
        for arm in QUAT_SLICES:
            _merge_check_stats(dst[check][arm], src[check][arm])


def _prepare_input_transform(cfg: dict[str, Any]):
    base._prepare_import_path(Path(str(cfg["openpi_src"])))
    from openpi.policies.lehome_camera_cv_policy import LehomeCameraCVInputs

    model_type = base._parse_model_type(str(cfg["model_type"]))
    return LehomeCameraCVInputs(
        model_type=model_type,
        fk_json_path=str(cfg["fk_json"]),
        camera_config_json_path=str(cfg["camera_json"]),
        state_unit=str(cfg["state_unit"]),
        dataset_joint_order_csv=str(cfg["dataset_joint_order"]),
        pose_quat_order=str(cfg["pose_quat_order"]),
    )


def _check_episode(
    *,
    episode_ref: str,
    states: np.ndarray,
    actions: np.ndarray,
    input_tf,
    action_horizon: int,
    chunk_stride: int,
) -> dict[str, Any]:
    dummy_top = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy_left = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy_right = np.zeros((480, 640, 3), dtype=np.uint8)

    stats = _new_stats()
    flips: list[dict[str, Any]] = []
    frame_count = int(states.shape[0])
    chunk_count = 0

    if frame_count < action_horizon:
        return {
            "episode_ref": episode_ref,
            "frames": frame_count,
            "chunks": 0,
            "stats": stats,
            "flips": flips,
        }

    for chunk_start in range(0, frame_count - action_horizon + 1, chunk_stride):
        q_t = np.asarray(states[chunk_start], dtype=np.float64).reshape(-1)
        a_seq = np.asarray(actions[chunk_start : chunk_start + action_horizon], dtype=np.float64)
        if q_t.size != 12 or a_seq.ndim != 2 or a_seq.shape[1] != 12:
            raise ValueError(
                f"{episode_ref}: expected 12D state and Hx12 actions, got {q_t.size}/{a_seq.shape}"
            )

        payload = {
            "observation/top_rgb": dummy_top,
            "observation/left_rgb": dummy_left,
            "observation/right_rgb": dummy_right,
            "observation/state": q_t,
            "actions": a_seq,
            "prompt": "",
        }
        out = input_tf(payload)
        obs16 = np.asarray(out["state"], dtype=np.float64).reshape(-1)
        action16 = np.asarray(out["actions"], dtype=np.float64)
        if action16.ndim == 1:
            action16 = action16.reshape(1, -1)
        if obs16.size < 16 or action16.shape[0] != action_horizon or action16.shape[1] < 16:
            raise ValueError(
                f"{episode_ref}: invalid transformed shape obs={obs16.shape}, actions={action16.shape}"
            )

        chunk_count += 1
        for arm, quat_slice in QUAT_SLICES.items():
            obs_q, obs_norm = _normalize_quat(obs16[quat_slice])
            obs_stats = stats["observation_start"][arm]
            obs_stats["chunks"] += 1
            _update_norm_stats(obs_stats, obs_norm)
            _update_start_sign(obs_stats, obs_q)

            a0_q, a0_norm = _normalize_quat(action16[0, quat_slice])
            a0_stats = stats["action0_to_observation"][arm]
            a0_stats["chunks"] += 1
            _update_norm_stats(a0_stats, a0_norm)
            _update_pair(
                stats=a0_stats,
                flips=flips,
                episode_ref=episode_ref,
                chunk_start=chunk_start,
                horizon_step=0,
                check="action0_to_observation",
                arm=arm,
                prev_q=obs_q,
                q=a0_q,
            )

            prev_q = a0_q
            prev_stats = stats["action_to_previous_action"][arm]
            prev_stats["chunks"] += 1
            for horizon_step in range(1, action_horizon):
                q, norm = _normalize_quat(action16[horizon_step, quat_slice])
                _update_norm_stats(prev_stats, norm)
                _update_pair(
                    stats=prev_stats,
                    flips=flips,
                    episode_ref=episode_ref,
                    chunk_start=chunk_start,
                    horizon_step=horizon_step,
                    check="action_to_previous_action",
                    arm=arm,
                    prev_q=prev_q,
                    q=q,
                )
                prev_q = q

    return {
        "episode_ref": episode_ref,
        "frames": frame_count,
        "chunks": int(chunk_count),
        "stats": stats,
        "flips": flips,
    }


def _check_parquet_worker(file_path_str: str, root_str: str, cfg: dict[str, Any]) -> dict[str, Any]:
    file_path = Path(file_path_str)
    root = Path(root_str)
    try:
        input_tf = _prepare_input_transform(cfg)
        states, actions, episode_indices = base._load_file_arrays(
            file_path,
            state_column=str(cfg["state_column"]),
            action_column=str(cfg["action_column"]),
        )

        merged = _new_stats()
        episode_records: list[dict[str, Any]] = []
        flips: list[dict[str, Any]] = []
        chunks_total = 0

        for episode_index in np.unique(episode_indices):
            episode_index_int = int(episode_index)
            mask = episode_indices == episode_index_int
            episode_ref = f"{file_path.relative_to(root)}::episode_index={episode_index_int}"
            rec = _check_episode(
                episode_ref=episode_ref,
                states=states[mask],
                actions=actions[mask],
                input_tf=input_tf,
                action_horizon=int(cfg["action_horizon"]),
                chunk_stride=int(cfg["chunk_stride"]),
            )
            episode_records.append(
                {
                    "episode_ref": episode_ref,
                    "frames": int(rec["frames"]),
                    "chunks": int(rec["chunks"]),
                }
            )
            chunks_total += int(rec["chunks"])
            flips.extend(rec["flips"])
            _merge_stats(merged, rec["stats"])

        return {
            "ok": True,
            "file": str(file_path),
            "rows": int(states.shape[0]),
            "chunks": int(chunks_total),
            "episodes": episode_records,
            "stats": merged,
            "flips": flips,
        }
    except Exception as exc:
        return {"ok": False, "file": str(file_path), "error": repr(exc)}


def main() -> None:
    base._prepare_import_path(DEFAULT_OPENPI_SRC)
    from openpi.training.config import LeRobotLehomeCameraCVMultiCoTrainDataConfig

    data_cfg = LeRobotLehomeCameraCVMultiCoTrainDataConfig()

    parser = argparse.ArgumentParser(
        description=(
            "Check chunk-level quaternion continuity after OpenPI FK camera-CV input transform. "
            "Each sample is transformed as observation[t] plus actions[t:t+action_horizon]."
        )
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--glob", type=str, default="data/**/*.parquet")
    parser.add_argument("--max-parquets", type=int, default=0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--openpi-src", type=Path, default=DEFAULT_OPENPI_SRC)
    parser.add_argument("--fk-json", type=Path, default=DEFAULT_FK_JSON)
    parser.add_argument("--camera-json", type=Path, default=DEFAULT_CAMERA_JSON)
    parser.add_argument("--state-column", type=str, default=base.STATE_COLUMN)
    parser.add_argument("--action-column", type=str, default="auto", help="auto, action, or actions")
    parser.add_argument("--state-unit", type=str, choices=("rad", "deg"), default=data_cfg.state_unit)
    parser.add_argument("--dataset-joint-order", type=str, default=data_cfg.inference_dataset_joint_order_csv)
    parser.add_argument("--pose-quat-order", type=str, choices=("wxyz", "xyzw"), default=data_cfg.pose_quat_order)
    parser.add_argument("--model-type", type=str, default="pi05", help="pi0 | pi05 | pi0_fast")
    parser.add_argument("--action-horizon", type=int, default=5)
    parser.add_argument("--chunk-stride", type=int, default=1)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-flips-csv", type=Path, default=DEFAULT_OUT_FLIPS_CSV)
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")
    if not args.fk_json.resolve().exists():
        raise FileNotFoundError(f"FK JSON not found: {args.fk_json.resolve()}")
    if not args.camera_json.resolve().exists():
        raise FileNotFoundError(f"Camera JSON not found: {args.camera_json.resolve()}")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.action_horizon < 1:
        raise ValueError("--action-horizon must be >= 1")
    if args.chunk_stride < 1:
        raise ValueError("--chunk-stride must be >= 1")

    parquet_files = sorted(root.glob(args.glob))
    if args.max_parquets > 0:
        parquet_files = parquet_files[: args.max_parquets]
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {root} with glob {args.glob!r}")

    cfg = {
        "openpi_src": str(args.openpi_src.resolve()),
        "fk_json": str(args.fk_json.resolve()),
        "camera_json": str(args.camera_json.resolve()),
        "state_unit": str(args.state_unit),
        "dataset_joint_order": str(args.dataset_joint_order),
        "pose_quat_order": str(args.pose_quat_order),
        "model_type": str(args.model_type),
        "state_column": str(args.state_column),
        "action_column": str(args.action_column),
        "action_horizon": int(args.action_horizon),
        "chunk_stride": int(args.chunk_stride),
    }

    print(f"root: {root}")
    print(f"parquet files: {len(parquet_files)}")
    print(f"fk json: {args.fk_json.resolve()}")
    print(f"camera json: {args.camera_json.resolve()}")
    print("transform: OpenPI LehomeCameraCVInputs, observation[t] + actions[t:t+H]")
    print(f"action horizon: {args.action_horizon}")
    print(f"chunk stride: {args.chunk_stride}")
    print("checks: obs qw start sign, action[0] dot obs, action[k] dot action[k-1]")
    print("DIK/IK: not used for quaternion continuity; config source is MultiCoTrain")
    print(f"workers: {args.workers}")

    merged = _new_stats()
    failures: list[dict[str, str]] = []
    flips: list[dict[str, Any]] = []
    episode_records: list[dict[str, Any]] = []
    rows_total = 0
    chunks_total = 0
    files_processed = 0

    def consume(result: dict[str, Any]) -> None:
        nonlocal files_processed, rows_total, chunks_total
        if not result.get("ok"):
            failures.append({"file": str(result.get("file", "")), "error": str(result.get("error", ""))})
            return
        files_processed += 1
        rows_total += int(result["rows"])
        chunks_total += int(result["chunks"])
        episode_records.extend(result["episodes"])
        flips.extend(result["flips"])
        _merge_stats(merged, result["stats"])

    if args.workers == 1:
        for file_path in tqdm(parquet_files, desc="Checking parquets", unit="file"):
            consume(_check_parquet_worker(str(file_path), str(root), cfg))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(_check_parquet_worker, str(file_path), str(root), cfg)
                for file_path in parquet_files
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Checking parquets", unit="file"):
                consume(future.result())

    all_observation_starts_positive = all(
        merged["observation_start"][arm]["start_w_neg"] == 0
        and merged["observation_start"][arm]["start_w_zero"] == 0
        for arm in QUAT_SLICES
    )
    no_chunk_sign_flips = all(
        merged[check][arm]["negative_dots"] == 0
        for check in ("action0_to_observation", "action_to_previous_action")
        for arm in QUAT_SLICES
    )

    args.out_flips_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_flips_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "episode_ref",
            "chunk_start",
            "horizon_step",
            "check",
            "arm",
            "dot",
            "strong_flip",
            "prev_q",
            "q",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in flips:
            writer.writerow(
                {
                    **row,
                    "prev_q": json.dumps(row["prev_q"]),
                    "q": json.dumps(row["q"]),
                }
            )

    report = {
        "metadata": {
            "root": str(root),
            "glob": args.glob,
            "files_matched": len(parquet_files),
            "files_processed": files_processed,
            "rows_processed": rows_total,
            "chunks_processed": chunks_total,
            "episodes_processed": len(episode_records),
            "openpi_src": str(args.openpi_src.resolve()),
            "fk_json": str(args.fk_json.resolve()),
            "camera_json": str(args.camera_json.resolve()),
            "state_unit": args.state_unit,
            "dataset_joint_order": args.dataset_joint_order,
            "pose_quat_order": args.pose_quat_order,
            "model_type": args.model_type,
            "action_horizon": args.action_horizon,
            "chunk_stride": args.chunk_stride,
            "transform_class_tested": "LehomeCameraCVInputs",
            "config_source": "openpi.training.config.LeRobotLehomeCameraCVMultiCoTrainDataConfig",
            "dik_params_note": "DIK/IK is not needed for quaternion continuity; this check uses the same FK input transform path.",
            "chunk_logic": (
                "observation[t] is canonicalized first; action[t+0] is checked against observation[t]; "
                "action[t+k] is checked against action[t+k-1] within the transformed horizon."
            ),
            "workers": args.workers,
            "failures": failures,
        },
        "summary": {
            "all_observation_start_qw_positive": all_observation_starts_positive,
            "no_chunk_negative_dots": no_chunk_sign_flips,
            "flip_rows": len(flips),
        },
        "stats": merged,
        "episodes": episode_records,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"files processed: {files_processed}/{len(parquet_files)}")
    print(f"episodes processed: {len(episode_records)}")
    print(f"rows processed: {rows_total}")
    print(f"chunks processed: {chunks_total}")
    print(f"all observation chunk starts qw > 0: {all_observation_starts_positive}")
    print(f"no chunk-level negative dots: {no_chunk_sign_flips}")
    for check in CHECKS:
        for arm in ("left", "right"):
            s = merged[check][arm]
            print(
                f"{check} {arm}: "
                f"chunks={s['chunks']}, start_pos={s['start_w_pos']}, start_neg={s['start_w_neg']}, "
                f"neg_dots={s['negative_dots']}/{s['pairs']}, "
                f"strong_flips={s['strong_flips']}, min_dot={s['min_dot']}"
            )
    print(f"json: {args.out_json}")
    print(f"flips csv: {args.out_flips_csv}")
    if failures:
        print(f"failures: {len(failures)}")


if __name__ == "__main__":
    main()
