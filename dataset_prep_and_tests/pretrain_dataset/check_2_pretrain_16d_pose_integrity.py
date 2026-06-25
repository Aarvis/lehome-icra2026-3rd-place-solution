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
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import PRETRAIN_DATASET_ROOT, artifacts_path


DEFAULT_ROOT = PRETRAIN_DATASET_ROOT
DEFAULT_OUT_JSON = artifacts_path("pretrain_dataset", "check_2", "output_check2_pretrain_16d_pose_integrity.json")

SIGNAL_COLUMNS = {"observation": "observation.state", "action": "actions"}
QUAT_SLICES = {"left": slice(3, 7), "right": slice(11, 15)}
CHECKS = ("observation_start", "action0_to_observation", "action_to_previous_action")


def _summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "p1": float(np.percentile(arr, 1)),
        "p5": float(np.percentile(arr, 5)),
        "median": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def _empty_stats() -> dict[str, Any]:
    return {
        "chunks": 0,
        "pairs": 0,
        "negative_dots": 0,
        "strong_flips": 0,
        "start_w_pos": 0,
        "start_w_neg": 0,
        "start_w_zero": 0,
        "min_dot": None,
        "quat_norm_abs_error": [],
    }


def _new_stats() -> dict[str, dict[str, dict[str, Any]]]:
    return {check: {arm: _empty_stats() for arm in QUAT_SLICES} for check in CHECKS}


def _normalize(q: np.ndarray) -> tuple[np.ndarray, float]:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return q.copy(), norm
    return q / norm, norm


def _merge_stat(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key in ("chunks", "pairs", "negative_dots", "strong_flips", "start_w_pos", "start_w_neg", "start_w_zero"):
        dst[key] += int(src[key])
    if src["min_dot"] is not None:
        dst["min_dot"] = src["min_dot"] if dst["min_dot"] is None else min(dst["min_dot"], src["min_dot"])
    dst["quat_norm_abs_error"].extend(src["quat_norm_abs_error"])


def _merge_stats(dst: dict[str, dict[str, dict[str, Any]]], src: dict[str, dict[str, dict[str, Any]]]) -> None:
    for check in CHECKS:
        for arm in QUAT_SLICES:
            _merge_stat(dst[check][arm], src[check][arm])


def _update_dot(stats: dict[str, Any], prev_q: np.ndarray, q: np.ndarray) -> None:
    dot = float(np.dot(prev_q, q))
    stats["pairs"] += 1
    stats["min_dot"] = dot if stats["min_dot"] is None else min(stats["min_dot"], dot)
    if dot < 0.0:
        stats["negative_dots"] += 1
        if dot < -0.5:
            stats["strong_flips"] += 1


def process_file(file_path: Path, root: Path, action_horizon: int, chunk_stride: int) -> dict[str, Any]:
    try:
        table = pq.read_table(file_path, columns=["observation.state", "actions", "episode_index"])
        obs = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        act = np.asarray(table["actions"].to_pylist(), dtype=np.float64)
        episode_indices = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
        if obs.ndim != 2 or obs.shape[1] != 16 or act.ndim != 2 or act.shape[1] != 16:
            raise ValueError(f"Expected obs/actions Hx16, got {obs.shape}/{act.shape}")
        if not np.isfinite(obs).all() or not np.isfinite(act).all():
            raise ValueError("Found non-finite values")

        merged = _new_stats()
        episodes: list[dict[str, Any]] = []
        chunks_total = 0
        for episode_index in np.unique(episode_indices):
            mask = episode_indices == int(episode_index)
            e_obs = obs[mask]
            e_act = act[mask]
            stats = _new_stats()
            chunks = 0
            if e_obs.shape[0] >= action_horizon:
                for chunk_start in range(0, e_obs.shape[0] - action_horizon + 1, chunk_stride):
                    chunks += 1
                    for arm, quat_slice in QUAT_SLICES.items():
                        obs_q, obs_norm = _normalize(e_obs[chunk_start, quat_slice])
                        s = stats["observation_start"][arm]
                        s["chunks"] += 1
                        s["quat_norm_abs_error"].append(abs(obs_norm - 1.0))
                        if obs_q[0] > 0:
                            s["start_w_pos"] += 1
                        elif obs_q[0] < 0:
                            s["start_w_neg"] += 1
                        else:
                            s["start_w_zero"] += 1

                        act0_q, act0_norm = _normalize(e_act[chunk_start, quat_slice])
                        s = stats["action0_to_observation"][arm]
                        s["chunks"] += 1
                        s["quat_norm_abs_error"].append(abs(act0_norm - 1.0))
                        _update_dot(s, obs_q, act0_q)

                        prev_q = act0_q
                        s = stats["action_to_previous_action"][arm]
                        s["chunks"] += 1
                        for step in range(1, action_horizon):
                            q, norm = _normalize(e_act[chunk_start + step, quat_slice])
                            s["quat_norm_abs_error"].append(abs(norm - 1.0))
                            _update_dot(s, prev_q, q)
                            prev_q = q
            _merge_stats(merged, stats)
            chunks_total += chunks
            episodes.append({"episode_index": int(episode_index), "frames": int(e_obs.shape[0]), "chunks": int(chunks)})

        return {
            "ok": True,
            "file": str(file_path.relative_to(root)),
            "rows": int(obs.shape[0]),
            "chunks": int(chunks_total),
            "episodes": episodes,
            "stats": merged,
        }
    except Exception as exc:
        return {"ok": False, "file": str(file_path), "error": repr(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Check pretrain raw 16D pose integrity. No FK/DIK roundtrip is possible because "
            "the dataset already stores camera-CV 16D poses, so this validates dims, finite "
            "values, quaternion norms, and chunk-level quaternion sign continuity."
        )
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--glob", default="data/**/*.parquet")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--action-horizon", type=int, default=5)
    parser.add_argument("--chunk-stride", type=int, default=1)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    root = args.root.resolve()
    parquet_files = sorted(root.glob(args.glob))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {root} with glob {args.glob!r}")
    if args.workers < 1 or args.action_horizon < 1 or args.chunk_stride < 1:
        raise ValueError("--workers, --action-horizon, and --chunk-stride must be >= 1")

    print(f"root: {root}")
    print(f"parquet files: {len(parquet_files)}")
    print("roundtrip: not applicable; no FK/DIK for pretrain 16D")
    print(f"action horizon: {args.action_horizon}")
    print(f"workers: {args.workers}")

    merged = _new_stats()
    failures: list[dict[str, str]] = []
    episodes: list[dict[str, Any]] = []
    rows_total = 0
    chunks_total = 0

    def consume(result: dict[str, Any]) -> None:
        nonlocal rows_total, chunks_total
        if not result.get("ok"):
            failures.append({"file": str(result.get("file", "")), "error": str(result.get("error", ""))})
            return
        rows_total += int(result["rows"])
        chunks_total += int(result["chunks"])
        episodes.extend(result["episodes"])
        _merge_stats(merged, result["stats"])

    if args.workers == 1:
        for file_path in tqdm(parquet_files, desc="Checking parquets", unit="file"):
            consume(process_file(file_path, root, args.action_horizon, args.chunk_stride))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(process_file, file_path, root, args.action_horizon, args.chunk_stride)
                for file_path in parquet_files
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Checking parquets", unit="file"):
                consume(future.result())

    serializable_stats = _new_stats()
    for check in CHECKS:
        for arm in QUAT_SLICES:
            src = merged[check][arm]
            dst = {k: v for k, v in src.items() if k != "quat_norm_abs_error"}
            dst["quat_norm_abs_error"] = _summary(src["quat_norm_abs_error"])
            serializable_stats[check][arm] = dst

    all_obs_start_positive = all(
        merged["observation_start"][arm]["start_w_neg"] == 0 and merged["observation_start"][arm]["start_w_zero"] == 0
        for arm in QUAT_SLICES
    )
    no_chunk_negative_dots = all(
        merged[check][arm]["negative_dots"] == 0
        for check in ("action0_to_observation", "action_to_previous_action")
        for arm in QUAT_SLICES
    )

    report = {
        "metadata": {
            "root": str(root),
            "glob": args.glob,
            "files": len(parquet_files),
            "rows": rows_total,
            "episodes": len(episodes),
            "chunks": chunks_total,
            "action_horizon": args.action_horizon,
            "chunk_stride": args.chunk_stride,
            "fk_dik": "not used; raw 16D pretrain poses",
            "failures": failures,
        },
        "summary": {
            "all_observation_start_qw_positive": all_obs_start_positive,
            "no_chunk_negative_dots": no_chunk_negative_dots,
        },
        "stats": serializable_stats,
        "episodes": episodes,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"rows processed: {rows_total}")
    print(f"episodes processed: {len(episodes)}")
    print(f"chunks processed: {chunks_total}")
    print(f"all observation chunk starts qw > 0: {all_obs_start_positive}")
    print(f"no chunk-level negative dots: {no_chunk_negative_dots}")
    print(f"json: {args.out_json}")
    if failures:
        print(f"failures: {len(failures)}")


if __name__ == "__main__":
    main()
