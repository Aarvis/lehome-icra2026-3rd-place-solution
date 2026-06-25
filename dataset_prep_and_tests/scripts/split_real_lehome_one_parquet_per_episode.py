from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import REAL_DATASET_ROOT, REAL_DATASET_SOURCE_ROOT


DEFAULT_SRC_ROOT = REAL_DATASET_SOURCE_ROOT
DEFAULT_OUT_ROOT = REAL_DATASET_ROOT
DEFAULT_SRC_PARQUET = Path(r"data\chunk-000\file-000.parquet")


def copy_sidecar_dirs(src_root: Path, out_root: Path, *, overwrite_meta: bool) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    for name in ("meta", "videos"):
        src = src_root / name
        dst = out_root / name
        if not src.exists():
            continue
        if dst.exists():
            if not overwrite_meta:
                continue
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    for marker in src_root.glob(".*.json"):
        dst = out_root / marker.name
        if marker.is_file() and (overwrite_meta or not dst.exists()):
            shutil.copy2(marker, dst)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split LeHome real merged parquet into one parquet file per episode."
    )
    parser.add_argument("--src-root", type=Path, default=DEFAULT_SRC_ROOT)
    parser.add_argument("--src-parquet", type=Path, default=DEFAULT_SRC_PARQUET)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-chunk", default="chunk-000")
    parser.add_argument("--compression", default="zstd")
    parser.add_argument("--max-episodes", type=int, default=0, help="0 means all episodes.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--copy-meta", action="store_true", default=True)
    parser.add_argument("--no-copy-meta", dest="copy_meta", action="store_false")
    parser.add_argument("--overwrite-meta", action="store_true")
    args = parser.parse_args()

    src_root = args.src_root.resolve()
    src_parquet = args.src_parquet if args.src_parquet.is_absolute() else src_root / args.src_parquet
    src_parquet = src_parquet.resolve()
    out_root = args.out_root.resolve()
    out_data_dir = out_root / "data" / args.out_chunk
    manifest_path = out_root / "split_manifest.json"

    if not src_root.exists():
        raise FileNotFoundError(f"Source root not found: {src_root}")
    if not src_parquet.exists():
        raise FileNotFoundError(f"Source parquet not found: {src_parquet}")
    if out_root.exists() and any((out_root / "data").glob("**/*.parquet")) and not args.overwrite:
        raise RuntimeError(f"Output already contains parquet files. Pass --overwrite to replace: {out_root}")

    if args.overwrite and out_data_dir.exists():
        shutil.rmtree(out_data_dir)
    out_data_dir.mkdir(parents=True, exist_ok=True)

    if args.copy_meta:
        copy_sidecar_dirs(src_root, out_root, overwrite_meta=args.overwrite_meta)

    print(f"source root: {src_root}")
    print(f"source parquet: {src_parquet}")
    print(f"output root: {out_root}")
    print("Reading source parquet...")
    table = pq.read_table(src_parquet)
    if "episode_index" not in table.schema.names:
        raise ValueError("Source parquet does not contain episode_index column.")

    episode_indices = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
    unique_episode_indices = np.unique(episode_indices)
    if args.max_episodes > 0:
        unique_episode_indices = unique_episode_indices[: args.max_episodes]

    schema_metadata = table.schema.metadata
    rows_total = 0
    files = []

    for out_i, episode_index in enumerate(tqdm(unique_episode_indices, desc="Episodes", unit="episode")):
        mask = pa.array(episode_indices == episode_index)
        episode_table = table.filter(mask)
        if schema_metadata is not None:
            episode_table = episode_table.replace_schema_metadata(schema_metadata)

        out_path = out_data_dir / f"episode_{int(episode_index):06d}.parquet"
        if out_path.exists() and not args.overwrite:
            raise RuntimeError(f"Output file already exists. Pass --overwrite to replace: {out_path}")
        pq.write_table(episode_table, out_path, compression=args.compression)
        rows_total += episode_table.num_rows
        files.append(
            {
                "episode_index": int(episode_index),
                "rows": int(episode_table.num_rows),
                "file": str(out_path.relative_to(out_root)),
            }
        )

    manifest = {
        "src_root": str(src_root),
        "src_parquet": str(src_parquet),
        "out_root": str(out_root),
        "out_chunk": args.out_chunk,
        "compression": args.compression,
        "episodes": int(len(files)),
        "rows": int(rows_total),
        "files": files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"episodes written: {len(files)}")
    print(f"rows written: {rows_total}")
    print(f"output data dir: {out_data_dir}")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
