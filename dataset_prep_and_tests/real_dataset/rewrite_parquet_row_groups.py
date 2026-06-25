#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import os
from pathlib import Path
import sys

import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import REAL_DATASET_WITH_IMAGES_ROOT


DEFAULT_DATASET_ROOT = REAL_DATASET_WITH_IMAGES_ROOT
TEMP_SUFFIXES = (".rewrite_tmp.parquet",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rewrite parquet files with a smaller row-group size. "
            "Files are rewritten in place via temporary files."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Dataset root that contains the parquet files.",
    )
    parser.add_argument(
        "--glob",
        default="data/**/*.parquet",
        help="Glob relative to dataset root for parquet files to rewrite.",
    )
    parser.add_argument(
        "--row-group-size",
        type=int,
        default=128,
        help="Target number of rows per output row group.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 1) - 1),
        help="Number of parquet files to rewrite in parallel.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Optional cap for testing. 0 means all matching files.",
    )
    return parser.parse_args()


def rewrite_one_file(file_path_str: str, row_group_size: int) -> dict[str, object]:
    file_path = Path(file_path_str)
    tmp_path = file_path.with_suffix(".rewrite_tmp.parquet")

    parquet_file = pq.ParquetFile(file_path)
    schema = parquet_file.schema_arrow

    with pq.ParquetWriter(tmp_path, schema=schema) as writer:
        for batch in parquet_file.iter_batches(batch_size=row_group_size):
            writer.write_batch(batch)

    rewritten = pq.ParquetFile(tmp_path)
    result = {
        "file": str(file_path),
        "input_rows": int(parquet_file.metadata.num_rows),
        "input_row_groups": int(parquet_file.metadata.num_row_groups),
        "output_rows": int(rewritten.metadata.num_rows),
        "output_row_groups": int(rewritten.metadata.num_row_groups),
        "input_size": int(file_path.stat().st_size),
        "output_size": int(tmp_path.stat().st_size),
    }

    # Windows won't let us replace files while PyArrow still has open handles.
    del parquet_file
    del rewritten
    gc.collect()
    os.replace(tmp_path, file_path)
    return result


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if args.row_group_size < 1:
        raise ValueError("--row-group-size must be >= 1")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    parquet_files = sorted(
        path
        for path in dataset_root.glob(args.glob)
        if path.is_file() and not any(str(path).endswith(suffix) for suffix in TEMP_SUFFIXES)
    )
    if args.max_files > 0:
        parquet_files = parquet_files[: args.max_files]
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {dataset_root} with glob {args.glob!r}")

    print(f"dataset root: {dataset_root}")
    print(f"matched files: {len(parquet_files)}")
    print(f"row group size: {args.row_group_size}")
    print(f"workers: {args.workers}")

    results: list[dict[str, object]] = []
    if args.workers == 1:
        iterator = tqdm(parquet_files, desc="Rewriting parquets", unit="file")
        for file_path in iterator:
            results.append(rewrite_one_file(str(file_path), args.row_group_size))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(rewrite_one_file, str(file_path), args.row_group_size)
                for file_path in parquet_files
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Rewriting parquets", unit="file"):
                results.append(future.result())

    results.sort(key=lambda item: str(item["file"]))
    total_in = sum(int(item["input_size"]) for item in results)
    total_out = sum(int(item["output_size"]) for item in results)

    print(f"rewritten files: {len(results)}")
    print(f"total input bytes: {total_in}")
    print(f"total output bytes: {total_out}")
    if results:
        first = results[0]
        print(
            "example: "
            f"{first['file']} | row_groups {first['input_row_groups']} -> {first['output_row_groups']} "
            f"| rows {first['input_rows']}"
        )


if __name__ == "__main__":
    main()
