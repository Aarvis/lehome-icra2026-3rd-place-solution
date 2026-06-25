#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import PRETRAIN_DATASET_ROOT, artifacts_path


DEFAULT_ROOT = PRETRAIN_DATASET_ROOT
DEFAULT_OUT_CSV = artifacts_path("pretrain_dataset", "check_1", "pretrain_16d_global_stats.csv")
DEFAULT_OUT_JSON = artifacts_path("pretrain_dataset", "check_1", "pretrain_16d_global_stats.json")

SIGNAL_COLUMNS = {"observation": "observation.state", "action": "actions"}
PERCENTILES = (1, 10, 50, 90, 99)
DIM_NAMES = (
    "left_x",
    "left_y",
    "left_z",
    "left_qw",
    "left_qx",
    "left_qy",
    "left_qz",
    "left_gripper",
    "right_x",
    "right_y",
    "right_z",
    "right_qw",
    "right_qx",
    "right_qy",
    "right_qz",
    "right_gripper",
)


def process_file(file_path: Path, root: Path) -> dict[str, object]:
    try:
        available = set(pq.ParquetFile(file_path).schema_arrow.names)
        missing = [column for column in SIGNAL_COLUMNS.values() if column not in available]
        if missing:
            raise ValueError(f"Missing columns {missing}; available={sorted(available)}")

        table = pq.read_table(file_path, columns=list(SIGNAL_COLUMNS.values()))
        values: dict[str, np.ndarray] = {}
        for signal, column in SIGNAL_COLUMNS.items():
            arr = np.asarray(table[column].to_pylist(), dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != 16:
                raise ValueError(f"{column} expected Hx16, got {arr.shape}")
            values[signal] = arr

        return {
            "file": str(file_path.relative_to(root)),
            "frames": int(next(iter(values.values())).shape[0]),
            "values": values,
            "error": None,
        }
    except Exception as exc:
        return {
            "file": str(file_path),
            "frames": 0,
            "values": {},
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }


def describe_values(values: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dim in range(values.shape[1]):
        col = values[:, dim].astype(np.float64)
        pct = np.nanpercentile(col, PERCENTILES)
        rows.append(
            {
                "dim": dim,
                "dim_name": DIM_NAMES[dim],
                "min": float(np.nanmin(col)),
                "p1": float(pct[0]),
                "p10": float(pct[1]),
                "p50": float(pct[2]),
                "p90": float(pct[3]),
                "p99": float(pct[4]),
                "max": float(np.nanmax(col)),
                "count": int(col.size),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute global min/p1/p10/p50/p90/p99/max per raw 16D pretrain dimension."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--glob", default="data/**/*.parquet")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    root = args.root.resolve()
    parquet_files = sorted(root.glob(args.glob))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {root} with glob {args.glob!r}")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    print(f"root: {root}")
    print(f"parquet files: {len(parquet_files)}")
    print("transform: none; dataset is already camera-CV 16D")
    print("FK/DIK: not used")
    print(f"workers: {args.workers}")

    values_by_signal: dict[str, list[np.ndarray]] = {"observation": [], "action": []}
    failures: list[dict[str, str]] = []
    frames = 0

    def consume(result: dict[str, object]) -> None:
        nonlocal frames
        if result["error"]:
            failures.append(
                {
                    "file": str(result["file"]),
                    "error": str(result["error"]),
                    "traceback": str(result.get("traceback", "")),
                }
            )
            return
        frames += int(result["frames"])
        for signal, arr in result["values"].items():
            values_by_signal[signal].append(arr)

    if args.workers == 1:
        for file_path in tqdm(parquet_files, desc="Processing parquets", unit="file"):
            consume(process_file(file_path, root))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_file, file_path, root) for file_path in parquet_files]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing parquets", unit="file"):
                consume(future.result())

    rows: list[dict[str, object]] = []
    for signal, chunks in values_by_signal.items():
        if not chunks:
            continue
        merged = np.concatenate(chunks, axis=0)
        for row in describe_values(merged):
            row["signal"] = signal
            rows.append(row)

    if not rows:
        raise RuntimeError(f"No stats computed. Failures: {failures[:5]}")

    df = pd.DataFrame(rows).sort_values(["signal", "dim"])
    df = df[["signal", "dim", "dim_name", "min", "p1", "p10", "p50", "p90", "p99", "max", "count"]]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    args.out_json.write_text(
        json.dumps(
            {
                "root": str(root),
                "files": len(parquet_files),
                "frames": frames,
                "transform": "none; raw 16D",
                "fk_dik": "not used",
                "failures": failures,
                "stats": df.to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(df.to_string(index=False))
    print(f"frames processed: {frames}")
    print(f"csv: {args.out_csv}")
    print(f"json: {args.out_json}")
    if failures:
        print(f"failures: {len(failures)}")


if __name__ == "__main__":
    main()
