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

from common.release_paths import OPENPI_POLICY_DIR, OPENPI_SRC, REAL_DATASET_ROOT, artifacts_path


DEFAULT_ROOT = REAL_DATASET_ROOT
DEFAULT_OPENPI_SRC = OPENPI_SRC
DEFAULT_POLICY_DATA_DIR = OPENPI_POLICY_DIR
DEFAULT_FK_JSON_PATH = DEFAULT_POLICY_DATA_DIR / "real_so101_fk_from_usd_common.json"
DEFAULT_CAMERA_CFG_JSON_PATH = DEFAULT_POLICY_DATA_DIR / "real_top_camera_config_runtime_cv.json"
DEFAULT_DATASET_JOINT_ORDER_CSV = (
    "shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper"
)

SIGNAL_COLUMN_CANDIDATES = {
    "observation": ("observation.state",),
    "action": ("actions", "action"),
}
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


def find_signal_columns(file_path: Path) -> dict[str, str]:
    available = set(pq.ParquetFile(file_path).schema_arrow.names)
    found: dict[str, str] = {}
    for signal, candidates in SIGNAL_COLUMN_CANDIDATES.items():
        for candidate in candidates:
            if candidate in available:
                found[signal] = candidate
                break
        else:
            raise ValueError(
                f"{file_path}: none of {candidates} found. Available columns: {sorted(available)}"
            )
    return found


def list_to_2d_float_array(values, *, file_path: Path, column: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{file_path}: {column} is not 2D after loading; got shape {arr.shape}")
    return arr


def get_camera_cv_transformer(
    *,
    openpi_src: Path,
    fk_json_path: Path,
    camera_config_json_path: Path,
    state_unit: str,
    dataset_joint_order_csv: str,
    pose_quat_order: str,
):
    openpi_src_str = str(openpi_src)
    if openpi_src_str not in sys.path:
        sys.path.insert(0, openpi_src_str)

    from openpi.policies.lehome_camera_cv.fk_camera_transform import get_transformer_cached

    return get_transformer_cached(
        fk_json_path=str(fk_json_path),
        camera_config_json_path=str(camera_config_json_path),
        state_unit=state_unit,
        dataset_joint_order_csv=dataset_joint_order_csv,
        pose_quat_order=pose_quat_order,
    )


def canonicalize_pose16_sequence(pose16_seq: np.ndarray) -> np.ndarray:
    """Keep quaternion signs continuous within one episode.

    This does not force qw positive on every frame. It only removes q/-q sign jumps.
    """
    out = np.asarray(pose16_seq, dtype=np.float64).copy()
    for quat_slice in (slice(3, 7), slice(11, 15)):
        for i in range(1, out.shape[0]):
            if float(np.dot(out[i - 1, quat_slice], out[i, quat_slice])) < 0.0:
                out[i, quat_slice] *= -1.0
    return out


def transform_12d_to_16d(arr: np.ndarray, *, transformer) -> np.ndarray:
    if arr.shape[1] == 16:
        return canonicalize_pose16_sequence(arr)
    if arr.shape[1] != 12:
        raise ValueError(f"Expected 12D or 16D input, got {arr.shape}")
    pose16 = np.stack([transformer.state12_to_camera_pose16(row) for row in arr], axis=0)
    return canonicalize_pose16_sequence(pose16)


def process_file(
    file_path: Path,
    root: Path,
    openpi_src: Path,
    fk_json_path: Path,
    camera_config_json_path: Path,
    state_unit: str,
    dataset_joint_order_csv: str,
    pose_quat_order: str,
) -> dict[str, object]:
    try:
        signal_columns = find_signal_columns(file_path)
        table = pq.read_table(file_path, columns=list(signal_columns.values()))
        transformer = get_camera_cv_transformer(
            openpi_src=openpi_src,
            fk_json_path=fk_json_path,
            camera_config_json_path=camera_config_json_path,
            state_unit=state_unit,
            dataset_joint_order_csv=dataset_joint_order_csv,
            pose_quat_order=pose_quat_order,
        )

        transformed: dict[str, np.ndarray] = {}
        for signal, column in signal_columns.items():
            arr = list_to_2d_float_array(table[column].to_pylist(), file_path=file_path, column=column)
            transformed[signal] = transform_12d_to_16d(arr, transformer=transformer).astype(np.float32)

        return {
            "file": str(file_path.relative_to(root)),
            "frames": int(next(iter(transformed.values())).shape[0]),
            "values": transformed,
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
                "dim_name": DIM_NAMES[dim] if dim < len(DIM_NAMES) else f"dim_{dim}",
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
        description=(
            "Compute global min/p1/p10/p50/p90/p99/max per 16D camera-CV pose dimension "
            "for the real LeHome dataset after FK+camera transform."
        )
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--glob", default="data/**/*.parquet")
    parser.add_argument("--openpi-src", type=Path, default=DEFAULT_OPENPI_SRC)
    parser.add_argument("--fk-json", type=Path, default=DEFAULT_FK_JSON_PATH)
    parser.add_argument("--camera-json", type=Path, default=DEFAULT_CAMERA_CFG_JSON_PATH)
    parser.add_argument("--state-unit", default="rad", choices=("rad", "deg"))
    parser.add_argument("--dataset-joint-order-csv", default=DEFAULT_DATASET_JOINT_ORDER_CSV)
    parser.add_argument("--pose-quat-order", default="wxyz", choices=("wxyz", "xyzw"))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=artifacts_path("real_dataset", "check_1", "real_fk_16d_global_stats.csv"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=artifacts_path("real_dataset", "check_1", "real_fk_16d_global_stats.json"),
    )
    args = parser.parse_args()

    root = args.root.resolve()
    parquet_files = sorted(root.glob(args.glob))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {root} with glob {args.glob!r}")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    print(f"root: {root}")
    print(f"parquet files: {len(parquet_files)}")
    print(f"fk json: {args.fk_json.resolve()}")
    print(f"camera json: {args.camera_json.resolve()}")
    print("transform: 12D joints -> FK -> camera-CV 16D pose")
    print("DIK/IK: not used")
    print(f"workers: {args.workers}")

    values_by_signal: dict[str, list[np.ndarray]] = {"observation": [], "action": []}
    failures: list[dict[str, str]] = []
    frames = 0

    common_args = (
        root,
        args.openpi_src.resolve(),
        args.fk_json.resolve(),
        args.camera_json.resolve(),
        args.state_unit,
        args.dataset_joint_order_csv,
        args.pose_quat_order,
    )

    if args.workers == 1:
        iterator = (
            process_file(file_path, *common_args)
            for file_path in tqdm(parquet_files, desc="Processing parquets")
        )
        for result in iterator:
            if result["error"]:
                failures.append(
                    {
                        "file": str(result["file"]),
                        "error": str(result["error"]),
                        "traceback": str(result.get("traceback", "")),
                    }
                )
                continue
            frames += int(result["frames"])
            for signal, arr in result["values"].items():
                values_by_signal[signal].append(arr)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(process_file, file_path, *common_args)
                for file_path in parquet_files
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing parquets"):
                result = future.result()
                if result["error"]:
                    failures.append(
                        {
                            "file": str(result["file"]),
                            "error": str(result["error"]),
                            "traceback": str(result.get("traceback", "")),
                        }
                    )
                    continue
                frames += int(result["frames"])
                for signal, arr in result["values"].items():
                    values_by_signal[signal].append(arr)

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
    ordered_cols = [
        "signal",
        "dim",
        "dim_name",
        "min",
        "p1",
        "p10",
        "p50",
        "p90",
        "p99",
        "max",
        "count",
    ]
    df = df[ordered_cols]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    args.out_json.write_text(
        json.dumps(
            {
                "root": str(root),
                "fk_json": str(args.fk_json.resolve()),
                "camera_json": str(args.camera_json.resolve()),
                "files": len(parquet_files),
                "frames": frames,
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
