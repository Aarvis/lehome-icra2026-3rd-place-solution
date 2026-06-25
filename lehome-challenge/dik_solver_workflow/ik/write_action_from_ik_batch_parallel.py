#!/usr/bin/env python3
"""
Parallel batch writer for action.from_ik over many episode JSON files.

For each matching episode JSON:
  - runs the same logic as write_action_from_ik.run_and_append
  - writes augmented episode JSON with action.from_ik fields
  - collects per-episode IK summary into one batch stats JSON
"""

from __future__ import annotations

import argparse
import io
import json
import os
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import wait
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from tqdm import tqdm

from write_action_from_ik import DEFAULT_DATASET_JOINT_ORDER
from write_action_from_ik import run_and_append


_G_CFG: dict[str, Any] | None = None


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


def _discover_episode_jsons(root: Path, pattern: str) -> list[Path]:
    return sorted([p for p in root.rglob(pattern) if p.is_file()])


def _worker_init(cfg: dict[str, Any]) -> None:
    global _G_CFG
    _G_CFG = dict(cfg)


def _worker_run(episode_path_str: str) -> dict[str, Any]:
    if _G_CFG is None:
        raise RuntimeError("Worker not initialized.")

    cfg = _G_CFG
    episode_path = Path(episode_path_str)
    episodes_dir = Path(cfg["episodes_dir"])
    out_dir = Path(cfg["out_dir"])
    out_name_suffix = str(cfg["out_name_suffix"])

    rel = episode_path.relative_to(episodes_dir)
    out_file = out_dir / rel
    out_file = out_file.with_name(f"{out_file.stem}{out_name_suffix}{out_file.suffix}")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Suppress per-frame logs from run_and_append inside workers.
    with redirect_stdout(io.StringIO()):
        augmented_obj, stats = run_and_append(
            episode_path=episode_path,
            fk_path=Path(cfg["fk_path"]),
            state_key=str(cfg["state_key"]),
            action_key=str(cfg["action_key"]),
            state_unit=str(cfg["state_unit"]),
            dataset_joint_order=list(cfg["dataset_joint_order"]),
            pose_quat_order=str(cfg["pose_quat_order"]),
            damping=float(cfg["damping"]),
            alpha=float(cfg["alpha"]),
            line_search_alphas=[float(v) for v in cfg["line_search_alphas"]],
            fallback_tol_factor=float(cfg["fallback_tol_factor"]),
            pos_weight=float(cfg["pos_weight"]),
            rot_weight=float(cfg["rot_weight"]),
            max_iters=int(cfg["max_iters"]),
            tol_pos_m=float(cfg["tol_pos_m"]),
            tol_rot_deg=float(cfg["tol_rot_deg"]),
            max_step_norm=float(cfg["max_step_norm"]),
            enforce_limits=bool(cfg["enforce_limits"]),
        )

    out_file.write_text(json.dumps(augmented_obj, indent=2), encoding="utf-8")
    return {
        "episode_json": str(episode_path.resolve()),
        "output_json": str(out_file.resolve()),
        "summary": stats.get("summary", {}),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Parallel batch write of action.from_ik for episode JSONs in a folder tree."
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
        help="Per-arm joint order for observation.state/action vectors.",
    )
    parser.add_argument(
        "--pose-quat-order",
        type=str,
        default="wxyz",
        choices=["wxyz", "xyzw"],
        help="Quaternion order used in action.ee_pose_fk.* vectors.",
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
        help="Fallback convergence factor applied to tolerances (>=1.0).",
    )
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--rot-weight", type=float, default=1.0)
    parser.add_argument("--max-iters", type=int, default=80)
    parser.add_argument("--tol-pos-m", type=float, default=1e-4)
    parser.add_argument("--tol-rot-deg", type=float, default=0.2)
    parser.add_argument("--max-step-norm", type=float, default=0.2)
    parser.add_argument("--no-enforce-limits", action="store_true", default=False)
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for augmented JSONs (keeps relative structure).",
    )
    parser.add_argument(
        "--out-name-suffix",
        type=str,
        default="_with_action_from_ik",
        help="Suffix added before .json in output filenames.",
    )
    parser.add_argument(
        "--out-stats-json",
        type=Path,
        default=None,
        help="Optional path for batch stats JSON.",
    )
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

    out_dir = _resolve_path(args.out_dir, project_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.out_stats_json is None:
        out_stats_json = out_dir / "write_action_from_ik_batch_parallel_stats.json"
    else:
        out_stats_json = _resolve_path(args.out_stats_json, project_root)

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

    cfg = {
        "episodes_dir": str(episodes_dir.resolve()),
        "out_dir": str(out_dir.resolve()),
        "out_name_suffix": str(args.out_name_suffix),
        "fk_path": str(fk_path.resolve()),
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
        initargs=(cfg,),
    ) as ex:
        pending: dict[Any, Path] = {}

        while len(pending) < min(max_inflight, len(episodes)):
            ep = next(episode_iter, None)
            if ep is None:
                break
            fut = ex.submit(_worker_run, str(ep.resolve()))
            pending[fut] = ep
            submitted += 1

        pbar = tqdm(total=len(episodes), desc="Write action.from_ik batch (parallel)", unit="episode")
        try:
            while pending:
                done, _ = wait(set(pending.keys()), return_when=FIRST_COMPLETED)
                for fut in done:
                    ep = pending.pop(fut)
                    try:
                        records.append(fut.result())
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
            "dataset_joint_order_per_arm": dataset_joint_order,
            "output_dir": str(out_dir),
            "output_name_suffix": str(args.out_name_suffix),
            "output_fields_written": [
                "action.from_ik.left",
                "action.from_ik.right",
                "action.from_ik",
                "action.from_ik_chain.left",
                "action.from_ik_chain.right",
            ],
            "parallel": {
                "workers": int(workers),
                "inflight_factor": int(inflight_factor),
                "max_inflight": int(max_inflight),
            },
            "ik_method": "DLS Lagrangian",
            "ik_equation": "dq = J^T (J J^T + lambda^2 I)^(-1) dx",
            "ik_params": {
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

    out_stats_json.parent.mkdir(parents=True, exist_ok=True)
    out_stats_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[OK] Wrote batch stats: {out_stats_json}")
    print(
        f"[INFO] episodes_matched={len(episodes)} succeeded={len(records)} "
        f"failed={len(failed_records)} workers={workers}"
    )


if __name__ == "__main__":
    main()
