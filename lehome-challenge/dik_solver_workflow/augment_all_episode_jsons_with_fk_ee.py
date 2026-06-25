#!/usr/bin/env python3
"""
Batch offline FK augmentation for all episode_*.json files under a directory tree.

For each discovered episode JSON, appends:
  - observation.ee_pose_fk_state.left
  - observation.ee_pose_fk_state.right
  - observation.ee_pose_fk_state
  - action.ee_pose_fk.left
  - action.ee_pose_fk.right
  - action.ee_pose_fk

No Isaac Sim runtime is required.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from augment_episode_jsons_with_fk_ee import DEFAULT_DATASET_JOINT_ORDER
from augment_episode_jsons_with_fk_ee import _augment_frames_with_fk_only
from augment_episode_jsons_with_fk_ee import _extract_episode_frames
from augment_episode_jsons_with_fk_ee import _load_json
from augment_episode_jsons_with_fk_ee import _resolve_path
from tqdm import tqdm


def _discover_episode_jsons(input_dir: Path, pattern: str) -> list[Path]:
    return sorted([p for p in input_dir.rglob(pattern) if p.is_file()])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively augment all episode JSON files with FK EE fields. "
            "Searches by glob (default: episode_*.json)."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to lehome-challenge root.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Root directory to recursively search for episode JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root directory where augmented JSON files will be written.",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="episode_*.json",
        help="Filename pattern used for recursive search.",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_with_fk_ee",
        help="Suffix appended to output filename stem.",
    )
    parser.add_argument(
        "--fk-json",
        type=Path,
        default=None,
        help="Path to fk_from_usd_common.json (default: dik_solver_workflow/output/fk_from_usd_common.json).",
    )
    parser.add_argument("--action-key", type=str, default="action")
    parser.add_argument("--state-key", type=str, default="observation.state")
    parser.add_argument(
        "--state-unit",
        type=str,
        default="rad",
        choices=["rad", "deg"],
        help="Unit of observation.state/action values used in FK computation.",
    )
    parser.add_argument(
        "--dataset-joint-order",
        type=str,
        default=",".join(DEFAULT_DATASET_JOINT_ORDER),
        help=(
            "Comma-separated per-arm order for state/action vectors. "
            "Default: shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper"
        ),
    )
    parser.add_argument(
        "--fk-quat-order",
        type=str,
        default="wxyz",
        choices=["xyzw", "wxyz"],
        help="Quaternion order for FK EE outputs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite output JSONs if they already exist.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        default=False,
        help="Stop on first file error.",
    )
    return parser


def _make_output_path(ep_path: Path, input_root: Path, output_root: Path, suffix: str) -> Path:
    rel = ep_path.relative_to(input_root)
    out_name = f"{ep_path.stem}{suffix}.json"
    return (output_root / rel.parent / out_name).resolve()


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    input_root = _resolve_path(args.input_dir, project_root)
    output_root = _resolve_path(args.output_dir, project_root)
    fk_path = _resolve_path(
        args.fk_json or (project_root / "dik_solver_workflow" / "output" / "fk_from_usd_common.json"),
        project_root,
    )

    if not input_root.exists() or not input_root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_root}")
    if not fk_path.exists():
        raise FileNotFoundError(f"FK JSON not found: {fk_path}")

    dataset_joint_order = [s.strip() for s in args.dataset_joint_order.split(",") if s.strip()]
    if len(dataset_joint_order) != 6:
        raise ValueError(
            f"dataset_joint_order must contain 6 names per arm, got {len(dataset_joint_order)}."
        )

    episodes = _discover_episode_jsons(input_root, args.glob)
    if not episodes:
        raise RuntimeError(f"No files matched '{args.glob}' under: {input_root}")

    fk_data = _load_json(fk_path)
    output_root.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0
    failed = 0

    print(f"[Info] input_dir={input_root}")
    print(f"[Info] output_dir={output_root}")
    print(f"[Info] matched_files={len(episodes)} pattern={args.glob}")

    progress = tqdm(episodes, desc="Augment episode JSONs", unit="file")
    for ep_path in progress:
        out_path = _make_output_path(ep_path, input_root, output_root, args.suffix)
        if out_path.exists() and not args.overwrite:
            skipped += 1
            print(f"[Skip] Exists (use --overwrite): {out_path}")
            progress.set_postfix(processed=processed, failed=failed, skipped=skipped)
            continue

        try:
            episode_obj = _load_json(ep_path)
            frames = _extract_episode_frames(episode_obj, src_label=str(ep_path))
            augmented_frames = _augment_frames_with_fk_only(
                frames=frames,
                fk_data=fk_data,
                state_key=args.state_key,
                action_key=args.action_key,
                dataset_joint_order=dataset_joint_order,
                state_unit=args.state_unit,
                fk_quat_order=args.fk_quat_order,
            )

            if isinstance(episode_obj, list):
                out_payload: Any = augmented_frames
            else:
                out_payload = dict(episode_obj)
                out_payload["frames"] = augmented_frames
                out_payload["fk_ee_append_meta"] = {
                    "source_episode_json": str(ep_path.resolve()),
                    "fk_json": str(fk_path.resolve()),
                    "note": (
                        "Batch offline FK-only augmentation from observation.state and action vectors. "
                        "No simulator replay was used."
                    ),
                    "action_key": args.action_key,
                    "state_key": args.state_key,
                    "state_unit": args.state_unit,
                    "fk_quat_order_output": args.fk_quat_order,
                    "added_keys": [
                        "observation.ee_pose_fk_state.left",
                        "observation.ee_pose_fk_state.right",
                        "observation.ee_pose_fk_state",
                        "action.ee_pose_fk.left",
                        "action.ee_pose_fk.right",
                        "action.ee_pose_fk",
                    ],
                    "dataset_joint_order_per_arm": dataset_joint_order,
                }

            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
            processed += 1
            print(f"[OK] {ep_path} -> {out_path}")
            progress.set_postfix(processed=processed, failed=failed, skipped=skipped)
        except Exception as exc:
            failed += 1
            print(f"[Warn] Failed: {ep_path} ({exc})")
            progress.set_postfix(processed=processed, failed=failed, skipped=skipped)
            if args.fail_fast:
                raise

    print("[Done] Batch FK augmentation completed.")
    print(f"[Stats] Successful JSONs: {processed}")
    print(f"[Stats] Failed JSONs: {failed}")
    print(f"[Stats] Skipped JSONs: {skipped}")
    print(f"[Stats] Output dir: {output_root}")


if __name__ == "__main__":
    main()
