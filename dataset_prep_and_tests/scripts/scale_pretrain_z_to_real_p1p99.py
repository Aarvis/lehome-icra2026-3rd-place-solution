from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import PRETRAIN_DATASET_ROOT, artifacts_path


DEFAULT_ROOT = PRETRAIN_DATASET_ROOT
DEFAULT_PRETRAIN_STATS = artifacts_path("pretrain_dataset", "check_1", "pretrain_16d_global_stats.csv")
DEFAULT_REAL_STATS = artifacts_path("real_dataset", "check_1", "real_fk_16d_global_stats.csv")
TARGET_DIMS = (2, 10)
SIGNAL_COLUMNS = {
    "observation": "observation.state",
    "action": "actions",
}


def _pick_stat(row: pd.Series, *names: str) -> float:
    for name in names:
        if name in row:
            return float(row[name])
    raise KeyError(f"None of the requested columns were found: {names}")


def load_scale_params(pretrain_stats: Path, real_stats: Path) -> dict[str, dict[int, tuple[float, float]]]:
    pretrain = pd.read_csv(pretrain_stats)
    real = pd.read_csv(real_stats)
    params: dict[str, dict[int, tuple[float, float]]] = {}
    for signal, column in SIGNAL_COLUMNS.items():
        params[column] = {}
        for dim in TARGET_DIMS:
            src = pretrain[(pretrain["signal"] == signal) & (pretrain["dim"] == dim)].iloc[0]
            dst = real[(real["signal"] == signal) & (real["dim"] == dim)].iloc[0]
            src_p1 = _pick_stat(src, "global_p1", "p1")
            src_p99 = _pick_stat(src, "global_p99", "p99")
            dst_p1 = _pick_stat(dst, "global_p1", "p1")
            dst_p99 = _pick_stat(dst, "global_p99", "p99")
            src_span = float(src_p99 - src_p1)
            if abs(src_span) < 1e-12:
                raise ValueError(f"{signal} dim {dim}: source p1/p99 span is zero")
            scale = float((dst_p99 - dst_p1) / src_span)
            offset = float(dst_p1 - scale * src_p1)
            params[column][dim] = (scale, offset)
    return params


def scale_fixed_size_list_column(
    table: pa.Table,
    column_name: str,
    dim_params: dict[int, tuple[float, float]],
) -> pa.Table:
    if column_name not in table.schema.names:
        raise ValueError(f"Missing column {column_name!r}")

    field = table.schema.field(column_name)
    arr = np.asarray(table[column_name].to_pylist(), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] <= max(dim_params):
        raise ValueError(f"{column_name}: expected 2D 16D array, got {arr.shape}")

    for dim, (scale, offset) in dim_params.items():
        arr[:, dim] = arr[:, dim] * np.float32(scale) + np.float32(offset)

    replacement = pa.array(arr.tolist(), type=field.type)
    return table.set_column(table.schema.get_field_index(column_name), field, replacement)


def process_file(file_path: Path, params: dict[str, dict[int, tuple[float, float]]]) -> dict[str, object]:
    tmp_path = file_path.with_suffix(file_path.suffix + ".tmp")
    try:
        table = pq.read_table(file_path)
        original_metadata = table.schema.metadata
        for column_name, dim_params in params.items():
            table = scale_fixed_size_list_column(table, column_name, dim_params)
        if original_metadata is not None:
            table = table.replace_schema_metadata(original_metadata)

        pq.write_table(table, tmp_path, compression="zstd")
        os.replace(tmp_path, file_path)
        return {"file": str(file_path), "rows": table.num_rows, "error": None}
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        return {"file": str(file_path), "rows": 0, "error": repr(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scale pretrain z180 pose dims 2 and 10 to match real p1/p99 anchors."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--pretrain-stats", type=Path, default=DEFAULT_PRETRAIN_STATS)
    parser.add_argument("--real-stats", type=Path, default=DEFAULT_REAL_STATS)
    parser.add_argument("--glob", default="data/**/*.parquet")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true", help="Run even if the marker file already exists.")
    args = parser.parse_args()

    root = args.root.resolve()
    marker_path = root / "stats" / "pretrain_dims_2_10_scaled_to_real_p1p99.json"
    if marker_path.exists() and not args.force:
        raise RuntimeError(f"Marker already exists, refusing to scale again: {marker_path}")

    params = load_scale_params(args.pretrain_stats.resolve(), args.real_stats.resolve())
    files = sorted(root.glob(args.glob))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root} with glob {args.glob!r}")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    print("scale params:")
    printable_params = {
        column: {str(dim): {"scale": scale, "offset": offset} for dim, (scale, offset) in dim_params.items()}
        for column, dim_params in params.items()
    }
    print(json.dumps(printable_params, indent=2))

    failures: list[dict[str, object]] = []
    total_rows = 0
    if args.workers == 1:
        iterator = (process_file(file_path, params) for file_path in tqdm(files, desc="Files"))
        for result in iterator:
            total_rows += int(result["rows"])
            if result["error"]:
                failures.append(result)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_file, file_path, params) for file_path in files]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Files"):
                result = future.result()
                total_rows += int(result["rows"])
                if result["error"]:
                    failures.append(result)

    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker = {
        "root": str(root),
        "pretrain_stats": str(args.pretrain_stats.resolve()),
        "real_stats": str(args.real_stats.resolve()),
        "target_dims": list(TARGET_DIMS),
        "signal_columns": SIGNAL_COLUMNS,
        "scale_params": printable_params,
        "files": len(files),
        "rows": total_rows,
        "failures": failures,
    }
    marker_path.write_text(json.dumps(marker, indent=2), encoding="utf-8")

    print(f"files processed: {len(files)}")
    print(f"rows processed: {total_rows}")
    print(f"marker: {marker_path}")
    if failures:
        raise RuntimeError(f"{len(failures)} files failed. See marker file: {marker_path}")


if __name__ == "__main__":
    main()
