from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import PRETRAIN_DATASET_ROOT, PRETRAIN_DATASET_SOURCE_ROOT


DEFAULT_ROOT = PRETRAIN_DATASET_SOURCE_ROOT
IMAGE_COLUMN = "observation.images.top_rgb"
POSE_COLUMNS = ("observation.state", "actions")
POSE_DIM = 16
LEFT_QUAT = slice(3, 7)
RIGHT_QUAT = slice(11, 15)


def quat_multiply_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    w1, x1, y1, z1 = np.moveaxis(left, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(right, -1, 0)
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def flip_pose16_z180(pose: np.ndarray) -> np.ndarray:
    out = np.asarray(pose, dtype=np.float32).copy()
    if out.ndim != 2 or out.shape[1] != POSE_DIM:
        raise ValueError(f"Expected pose array shape (N, 16), got {out.shape}")

    # 180 degrees about camera +Z: x,y -> -x,-y; z and gripper stay unchanged.
    out[:, [0, 1, 8, 9]] *= -1.0

    # wxyz quaternion for 180 degrees about +Z is [0, 0, 0, 1].
    q_flip = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    out[:, LEFT_QUAT] = quat_multiply_wxyz(q_flip, out[:, LEFT_QUAT]).astype(np.float32)
    out[:, RIGHT_QUAT] = quat_multiply_wxyz(q_flip, out[:, RIGHT_QUAT]).astype(np.float32)
    return out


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
            raise ValueError("Expected embedded image bytes in observation.images.top_rgb")
        flipped.append({"bytes": rotate_image_bytes_180(raw), "path": item.get("path")})
    return pa.array(flipped, type=column.type)


def check_parquet_file(file_path: Path) -> dict[str, object]:
    table = pq.read_table(file_path, columns=list(POSE_COLUMNS))
    result: dict[str, object] = {"file": str(file_path), "rows": table.num_rows}

    for column in POSE_COLUMNS:
        arr = np.asarray(table[column].to_pylist(), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != POSE_DIM:
            raise ValueError(f"{file_path}: {column} expected (N,16), got {arr.shape}")

        for hand_name, quat_slice in (("left", LEFT_QUAT), ("right", RIGHT_QUAT)):
            q = arr[:, quat_slice]
            norms = np.linalg.norm(q, axis=1)
            dots = np.sum(q[1:] * q[:-1], axis=1) if q.shape[0] > 1 else np.asarray([1.0])
            result[f"{column}/{hand_name}/norm_min"] = float(np.min(norms))
            result[f"{column}/{hand_name}/norm_max"] = float(np.max(norms))
            result[f"{column}/{hand_name}/norm_abs_err_max"] = float(np.max(np.abs(norms - 1.0)))
            result[f"{column}/{hand_name}/dot_min"] = float(np.min(dots))
            result[f"{column}/{hand_name}/sign_jumps"] = int(np.sum(dots < 0.0))

    return result


def apply_parquet_file(file_path: Path, root: Path, out_root: Path | None, in_place: bool) -> dict[str, object]:
    table = pq.read_table(file_path)
    names = table.schema.names
    required = {IMAGE_COLUMN, *POSE_COLUMNS}
    missing = sorted(required - set(names))
    if missing:
        raise ValueError(f"{file_path}: missing required columns: {missing}")

    new_columns = []
    for name in names:
        column = table[name]
        if name == IMAGE_COLUMN:
            new_columns.append(flip_top_rgb_column(column))
        elif name in POSE_COLUMNS:
            arr = np.asarray(column.to_pylist(), dtype=np.float32)
            new_columns.append(pa.array(flip_pose16_z180(arr).tolist(), type=column.type))
        else:
            new_columns.append(column)

    new_table = pa.Table.from_arrays(new_columns, names=names, metadata=table.schema.metadata)

    if in_place:
        target = file_path
    else:
        if out_root is None:
            raise ValueError("out_root is required unless --in-place is used")
        target = out_root / file_path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = target.with_suffix(target.suffix + ".tmp")
    pq.write_table(new_table, tmp_path)
    tmp_path.replace(target)
    return {"file": str(file_path), "target": str(target), "rows": table.num_rows}


def summarize_checks(results: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {
        "files": len(results),
        "rows": int(sum(int(r["rows"]) for r in results)),
        "issues": [],
    }
    for column in POSE_COLUMNS:
        for hand in ("left", "right"):
            prefix = f"{column}/{hand}"
            summary[f"{prefix}/norm_min"] = min(float(r[f"{prefix}/norm_min"]) for r in results)
            summary[f"{prefix}/norm_max"] = max(float(r[f"{prefix}/norm_max"]) for r in results)
            summary[f"{prefix}/norm_abs_err_max"] = max(
                float(r[f"{prefix}/norm_abs_err_max"]) for r in results
            )
            summary[f"{prefix}/dot_min"] = min(float(r[f"{prefix}/dot_min"]) for r in results)
            summary[f"{prefix}/sign_jumps"] = int(sum(int(r[f"{prefix}/sign_jumps"]) for r in results))
    return summary


def iter_parquet_files(root: Path) -> list[Path]:
    return sorted((root / "data").rglob("*.parquet"))


def run_check(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    files = iter_parquet_files(root)
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root / 'data'}")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(check_parquet_file, file_path) for file_path in files]
        results = [future.result() for future in tqdm(as_completed(futures), total=len(futures), desc="check")]

    summary = summarize_checks(results)
    print(json.dumps(summary, indent=2))


def run_apply(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    out_root = None if args.in_place else args.out_root.resolve()
    if args.in_place and not args.yes:
        raise SystemExit("Refusing in-place rewrite without --yes")
    if not args.in_place and out_root == root:
        raise SystemExit("--out-root must differ from --root unless using --in-place --yes")

    files = iter_parquet_files(root)
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root / 'data'}")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(apply_parquet_file, file_path, root, out_root, args.in_place)
            for file_path in files
        ]
        results = [future.result() for future in tqdm(as_completed(futures), total=len(futures), desc="apply")]

    print(json.dumps({"files": len(results), "rows": sum(r["rows"] for r in results)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rotate pretrain top_rgb images by 180 degrees and apply matching camera-frame pose transform."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check", help="Check quaternion unit norm and sign continuity.")
    check_parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    check_parser.add_argument("--workers", type=int, default=8)
    check_parser.add_argument("--limit", type=int, default=None)
    check_parser.set_defaults(func=run_check)

    apply_parser = subparsers.add_parser("apply", help="Apply image and pose flip.")
    apply_parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    apply_parser.add_argument("--out-root", type=Path, default=PRETRAIN_DATASET_ROOT)
    apply_parser.add_argument("--in-place", action="store_true")
    apply_parser.add_argument("--yes", action="store_true", help="Required with --in-place.")
    apply_parser.add_argument("--workers", type=int, default=8)
    apply_parser.add_argument("--limit", type=int, default=None)
    apply_parser.set_defaults(func=run_apply)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
