from __future__ import annotations

import argparse
import io
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import SIM_DATASET_ROOT, SIM_DATASET_SOURCE_ROOT


DEFAULT_ROOT = SIM_DATASET_SOURCE_ROOT
DEFAULT_OUT_ROOT = SIM_DATASET_ROOT
IMAGE_COLUMN = "observation.images.top_rgb"


def rotate_image_bytes_180(raw: bytes) -> bytes:
    with Image.open(io.BytesIO(raw)) as image:
        image_format = image.format or "PNG"
        rotated = image.transpose(Image.Transpose.ROTATE_180)
        output = io.BytesIO()
        save_kwargs = {}
        if image_format.upper() in {"JPEG", "JPG"}:
            save_kwargs.update({"quality": 95, "subsampling": 0})
        rotated.save(output, format=image_format, **save_kwargs)
        return output.getvalue()


def flip_top_rgb_column(column: pa.ChunkedArray) -> pa.Array:
    flipped = []
    for item in column.to_pylist():
        if item is None:
            flipped.append(None)
            continue
        raw = item.get("bytes")
        if raw is None:
            raise ValueError(f"Expected embedded image bytes in {IMAGE_COLUMN}")
        flipped.append({"bytes": rotate_image_bytes_180(raw), "path": item.get("path")})
    return pa.array(flipped, type=column.type)


def copy_non_data_files(root: Path, out_root: Path, *, overwrite: bool) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    for item in root.iterdir():
        if item.name in {"data", ".cache"}:
            continue
        target = out_root / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=overwrite)
        else:
            if target.exists() and not overwrite:
                raise FileExistsError(f"{target} exists. Use --overwrite to replace metadata files.")
            shutil.copy2(item, target)


def process_parquet(file_path: Path, root: Path, out_root: Path, overwrite: bool) -> dict[str, object]:
    target = out_root / file_path.relative_to(root)
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists. Use --overwrite to replace it.")
    target.parent.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(file_path)
    if IMAGE_COLUMN not in table.schema.names:
        raise ValueError(f"{file_path}: missing {IMAGE_COLUMN}")

    new_columns = []
    for name in table.schema.names:
        column = table[name]
        if name == IMAGE_COLUMN:
            new_columns.append(flip_top_rgb_column(column))
        else:
            new_columns.append(column)

    new_table = pa.Table.from_arrays(new_columns, names=table.schema.names, metadata=table.schema.metadata)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    pq.write_table(new_table, tmp_path)
    tmp_path.replace(target)
    return {"file": str(file_path), "target": str(target), "rows": table.num_rows}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rotate robot_sim top camera images by 180 degrees and write a same-structure dataset copy."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N parquets for testing.")
    args = parser.parse_args()

    root = args.root.resolve()
    out_root = args.out_root.resolve()
    if root == out_root:
        raise SystemExit("--out-root must be different from --root")
    if out_root.exists() and any(out_root.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out_root} already exists and is not empty. Use --overwrite.")

    parquet_files = sorted((root / "data").rglob("*.parquet"))
    if args.limit is not None:
        parquet_files = parquet_files[: args.limit]
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {root / 'data'}")

    copy_non_data_files(root, out_root, overwrite=args.overwrite)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(process_parquet, file_path, root, out_root, args.overwrite)
            for file_path in parquet_files
        ]
        results = [future.result() for future in tqdm(as_completed(futures), total=len(futures), desc="episodes")]

    print(f"wrote dataset: {out_root}")
    print(f"parquets: {len(results)}")
    print(f"rows: {sum(int(r['rows']) for r in results)}")
    print("state/actions were left unchanged because robot_sim uses raw 12D joint vectors.")


if __name__ == "__main__":
    main()
