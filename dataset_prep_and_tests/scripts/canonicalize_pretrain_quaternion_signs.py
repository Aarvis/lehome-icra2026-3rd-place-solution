#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import PRETRAIN_DATASET_ROOT, artifacts_path


QUAT_SLICES = {
    "left": slice(3, 7),
    "right": slice(11, 15),
}


def _find_action_column(schema_names: set[str], requested: str) -> str:
    if requested != "auto":
        if requested not in schema_names:
            raise ValueError(f"Requested action column {requested!r} not found. Available: {sorted(schema_names)}")
        return requested
    for candidate in ("actions", "action"):
        if candidate in schema_names:
            return candidate
    raise ValueError(f"No action column found. Tried actions/action. Available: {sorted(schema_names)}")


def _to_2d(values: Any, *, file_path: Path, column: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{file_path}: {column!r} is not 2D after loading; got {arr.shape}")
    if arr.shape[1] < 16:
        raise ValueError(f"{file_path}: {column!r} must be at least 16D; got {arr.shape}")
    return arr


def _canonicalize_quat_sequence(
    arr: np.ndarray,
    quat_slice: slice,
    *,
    positive_start_w: bool,
) -> tuple[np.ndarray, int, int, float]:
    out = arr.copy()
    quats = out[:, quat_slice]
    if quats.shape[0] == 0:
        return out, 0, 0, 1.0

    start_flip_count = 0
    if positive_start_w and float(quats[0, 0]) < 0.0:
        quats *= -1.0
        start_flip_count = 1

    if quats.shape[0] < 2:
        out[:, quat_slice] = quats
        return out, start_flip_count, 0, 1.0

    continuity_flip_count = 0
    min_dot_before = 1.0
    prev = quats[0].copy()
    prev_norm = float(np.linalg.norm(prev))
    if prev_norm > 1e-12:
        prev = prev / prev_norm

    for i in range(1, quats.shape[0]):
        cur = quats[i].copy()
        cur_norm = float(np.linalg.norm(cur))
        if cur_norm <= 1e-12 or prev_norm <= 1e-12:
            prev = cur / cur_norm if cur_norm > 1e-12 else cur
            prev_norm = cur_norm
            continue

        cur_unit = cur / cur_norm
        dot = float(np.dot(prev, cur_unit))
        min_dot_before = min(min_dot_before, dot)
        if dot < 0.0:
            quats[i] *= -1.0
            cur_unit *= -1.0
            continuity_flip_count += 1
        prev = cur_unit
        prev_norm = 1.0

    out[:, quat_slice] = quats
    return out, start_flip_count, continuity_flip_count, min_dot_before


def _replace_list_column(table: pa.Table, column_name: str, values: np.ndarray) -> pa.Table:
    column_index = table.schema.get_field_index(column_name)
    if column_index < 0:
        raise ValueError(f"Column not found: {column_name}")
    original_type = table.schema.field(column_index).type
    replacement = pa.array(values.tolist(), type=original_type)
    return table.set_column(column_index, column_name, replacement)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Canonicalize 16D pretrain quaternion signs per parquet episode."
    )
    parser.add_argument("--root", type=Path, default=PRETRAIN_DATASET_ROOT)
    parser.add_argument("--glob", type=str, default="data/**/*.parquet")
    parser.add_argument("--state-column", type=str, default="observation.state")
    parser.add_argument("--action-column", type=str, default="auto")
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument(
        "--positive-start-w",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Flip a whole episode arm/source sequence when the first quaternion has negative w.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=artifacts_path("pretrain_dataset", "canonicalize_pretrain_quaternion_signs_summary.json"),
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")
    files = sorted(root.glob(args.glob))
    if args.max_files > 0:
        files = files[: args.max_files]
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root} with glob {args.glob!r}")

    totals: dict[str, Any] = {
        "root": str(root),
        "glob": args.glob,
        "dry_run": bool(args.dry_run),
        "files": len(files),
        "files_changed": 0,
        "frames": 0,
        "flips": {
            "observation.state": {
                "left": {"start": 0, "continuity": 0},
                "right": {"start": 0, "continuity": 0},
            },
            "actions": {
                "left": {"start": 0, "continuity": 0},
                "right": {"start": 0, "continuity": 0},
            },
        },
        "records": [],
    }

    for file_path in tqdm(files, desc="Canonicalizing parquets", unit="file", dynamic_ncols=True):
        parquet_file = pq.ParquetFile(file_path)
        schema_names = set(parquet_file.schema_arrow.names)
        if args.state_column not in schema_names:
            raise ValueError(f"{file_path}: state column {args.state_column!r} not found")
        action_column = _find_action_column(schema_names, args.action_column)

        table = pq.read_table(file_path)
        states = _to_2d(table[args.state_column].to_pylist(), file_path=file_path, column=args.state_column)
        actions = _to_2d(table[action_column].to_pylist(), file_path=file_path, column=action_column)
        totals["frames"] += int(states.shape[0])

        changed = False
        record = {
            "file": str(file_path.relative_to(root)),
            "frames": int(states.shape[0]),
            "flips": {
                "observation.state": {},
                "actions": {},
            },
        }

        new_states = states
        new_actions = actions
        for arm, quat_slice in QUAT_SLICES.items():
            new_states, start_count, continuity_count, min_dot = _canonicalize_quat_sequence(
                new_states,
                quat_slice,
                positive_start_w=bool(args.positive_start_w),
            )
            record["flips"]["observation.state"][arm] = {
                "start": int(start_count),
                "continuity": int(continuity_count),
                "min_dot_before": float(min_dot),
            }
            totals["flips"]["observation.state"][arm]["start"] += int(start_count)
            totals["flips"]["observation.state"][arm]["continuity"] += int(continuity_count)
            changed = changed or start_count > 0 or continuity_count > 0

            new_actions, start_count, continuity_count, min_dot = _canonicalize_quat_sequence(
                new_actions,
                quat_slice,
                positive_start_w=bool(args.positive_start_w),
            )
            record["flips"]["actions"][arm] = {
                "start": int(start_count),
                "continuity": int(continuity_count),
                "min_dot_before": float(min_dot),
            }
            totals["flips"]["actions"][arm]["start"] += int(start_count)
            totals["flips"]["actions"][arm]["continuity"] += int(continuity_count)
            changed = changed or start_count > 0 or continuity_count > 0

        if changed:
            totals["files_changed"] += 1
            totals["records"].append(record)
            if not args.dry_run:
                table = _replace_list_column(table, args.state_column, new_states)
                table = _replace_list_column(table, action_column, new_actions)
                pq.write_table(table, file_path)

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(totals, indent=2), encoding="utf-8")

    print(f"root: {root}")
    print(f"files: {totals['files']}")
    print(f"frames: {totals['frames']}")
    print(f"dry_run: {totals['dry_run']}")
    print(f"files_changed: {totals['files_changed']}")
    print("flips:")
    for source, arms in totals["flips"].items():
        print(
            f"  {source}: "
            f"left_start={arms['left']['start']}, left_continuity={arms['left']['continuity']}, "
            f"right_start={arms['right']['start']}, right_continuity={arms['right']['continuity']}"
        )
    print(f"summary: {args.summary_json.resolve()}")


if __name__ == "__main__":
    main()
