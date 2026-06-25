#!/usr/bin/env python3
"""
Parallel batch DLS IK self-consistency over many episode JSON files.

This is a parallel version of check_dls_ik_self_consistency_batch.py.
It processes episodes with ProcessPoolExecutor and writes one combined stats JSON.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import wait
from pathlib import Path
from typing import Any

from tqdm import tqdm

from check_dls_ik_self_consistency_batch import DEFAULT_DATASET_JOINT_ORDER
from check_dls_ik_self_consistency_batch import _discover_episode_jsons
from check_dls_ik_self_consistency_batch import _fmt
from check_dls_ik_self_consistency_batch import _load_json
from check_dls_ik_self_consistency_batch import _process_episode
from check_dls_ik_self_consistency_batch import _resolve_path


_G_FK_DATA: dict[str, Any] | None = None
_G_RUN_KWARGS: dict[str, Any] | None = None


def _worker_init(fk_json_path: str, run_kwargs: dict[str, Any]) -> None:
    global _G_FK_DATA, _G_RUN_KWARGS
    _G_FK_DATA = _load_json(Path(fk_json_path))
    _G_RUN_KWARGS = dict(run_kwargs)


def _worker_run(episode_path_str: str) -> dict[str, Any]:
    if _G_FK_DATA is None or _G_RUN_KWARGS is None:
        raise RuntimeError("Worker not initialized.")
    return _process_episode(
        episode_path=Path(episode_path_str),
        fk_data=_G_FK_DATA,
        **_G_RUN_KWARGS,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Parallel self-consistency check over episode JSONs in a folder. "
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
        "--workers",
        type=int,
        default=0,
        help="Number of worker processes. 0 means os.cpu_count().",
    )
    parser.add_argument(
        "--inflight-factor",
        type=int,
        default=4,
        help="Max queued futures factor: workers * inflight_factor.",
    )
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
    return parser


def main() -> None:
    parser = _build_parser()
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
        args.out_json or (project_root / "dik_solver_workflow" / "output" / "ik_self_consistency_batch_stats_parallel.json"),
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

    episodes = _discover_episode_jsons(episodes_dir, args.glob)
    if not episodes:
        raise RuntimeError(f"No episodes matched pattern '{args.glob}' under: {episodes_dir}")

    workers = int(args.workers) if int(args.workers) > 0 else int(os.cpu_count() or 1)
    workers = max(1, workers)
    inflight_factor = max(1, int(args.inflight_factor))
    max_inflight = max(workers, workers * inflight_factor)

    run_kwargs = {
        "state_key": args.state_key,
        "action_key": args.action_key,
        "state_unit": args.state_unit,
        "dataset_joint_order": dataset_joint_order,
        "pose_quat_order": args.pose_quat_order,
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

    records: list[dict[str, Any]] = []
    failed_records: list[dict[str, Any]] = []

    episode_iter = iter(episodes)
    submitted = 0

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker_init,
        initargs=(str(fk_path.resolve()), run_kwargs),
    ) as ex:
        pending: dict[Any, Path] = {}

        # Seed initial queue.
        while len(pending) < min(max_inflight, len(episodes)):
            ep = next(episode_iter, None)
            if ep is None:
                break
            fut = ex.submit(_worker_run, str(ep.resolve()))
            pending[fut] = ep
            submitted += 1

        pbar = tqdm(total=len(episodes), desc="IK self-consistency batch (parallel)", unit="episode")
        try:
            while pending:
                done, _ = wait(set(pending.keys()), return_when=FIRST_COMPLETED)
                for fut in done:
                    ep = pending.pop(fut)
                    try:
                        rec = fut.result()
                        records.append(rec)
                    except Exception as exc:
                        failed_records.append({"episode_json": str(ep.resolve()), "error": str(exc)})
                        if args.fail_fast:
                            for f in pending:
                                f.cancel()
                            raise

                    pbar.update(1)
                    pbar.set_postfix(
                        done=len(records),
                        failed=len(failed_records),
                        workers=workers,
                        submitted=submitted,
                    )

                    # Keep queue full.
                    ep_next = next(episode_iter, None)
                    if ep_next is not None and len(pending) < max_inflight:
                        fut_next = ex.submit(_worker_run, str(ep_next.resolve()))
                        pending[fut_next] = ep_next
                        submitted += 1
        finally:
            pbar.close()

    records.sort(key=lambda x: x.get("episode_json", ""))
    failed_records.sort(key=lambda x: x.get("episode_json", ""))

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
            "parallel": {
                "workers": int(workers),
                "inflight_factor": int(inflight_factor),
                "max_inflight": int(max_inflight),
            },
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

    print(f"[OK] Wrote parallel batch IK self-consistency stats: {out_path}")
    print(
        f"[INFO] episodes_matched={len(episodes)} succeeded={len(records)} failed={len(failed_records)} workers={workers}"
    )


if __name__ == "__main__":
    main()

