from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import REAL_DATASET_ROOT


DATASET_KEY_RENAMES = {
    "action": "actions",
    "observation.images.left_wrist": "observation.images.left_rgb",
    "observation.images.right_wrist": "observation.images.right_rgb",
    "observation.images.right_front": "observation.images.top_rgb",
}


def _rename_mapping_keys(obj: Any, renames: dict[str, str]) -> Any:
    if isinstance(obj, dict):
        renamed: dict[str, Any] = {}
        for key, value in obj.items():
            new_key = renames.get(key, key)
            if new_key in renamed and new_key != key:
                raise ValueError(f"Key collision while renaming {key!r} -> {new_key!r}")
            renamed[new_key] = _rename_mapping_keys(value, renames)
        return renamed
    if isinstance(obj, list):
        return [_rename_mapping_keys(item, renames) for item in obj]
    return obj


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    tmp_path.replace(path)


def _compression_for_parquet(path: Path) -> str | None:
    parquet_file = pq.ParquetFile(path)
    if parquet_file.metadata is None or parquet_file.metadata.num_row_groups == 0:
        return "zstd"
    column_meta = parquet_file.metadata.row_group(0).column(0)
    compression = column_meta.compression
    if not compression or compression.upper() == "UNCOMPRESSED":
        return None
    return compression.lower()


def _rename_parquet_columns(path: Path, *, apply_changes: bool) -> tuple[bool, list[tuple[str, str]]]:
    table = pq.read_table(path)
    renamed_pairs: list[tuple[str, str]] = []
    new_names: list[str] = []

    for name in table.column_names:
        new_name = DATASET_KEY_RENAMES.get(name, name)
        if new_name != name:
            renamed_pairs.append((name, new_name))
        new_names.append(new_name)

    if not renamed_pairs:
        return False, []

    if len(set(new_names)) != len(new_names):
        raise ValueError(f"Column collision detected while renaming parquet file: {path}")

    if apply_changes:
        compression = _compression_for_parquet(path)
        renamed_table = table.rename_columns(new_names)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        pq.write_table(renamed_table, tmp_path, compression=compression)
        tmp_path.replace(path)

    return True, renamed_pairs


def _rename_video_dirs(videos_root: Path, *, apply_changes: bool) -> list[tuple[Path, Path]]:
    renames: list[tuple[Path, Path]] = []
    for old_key, new_key in DATASET_KEY_RENAMES.items():
        if not old_key.startswith("observation.images."):
            continue
        src = videos_root / old_key
        dst = videos_root / new_key
        if not src.exists():
            continue
        if dst.exists():
            raise FileExistsError(f"Cannot rename {src} -> {dst}: destination already exists.")
        renames.append((src, dst))

    if apply_changes:
        for src, dst in renames:
            src.rename(dst)

    return renames


def _rename_json_file(path: Path, *, apply_changes: bool) -> bool:
    payload = _read_json(path)
    renamed = _rename_mapping_keys(payload, DATASET_KEY_RENAMES)
    if renamed == payload:
        return False
    if apply_changes:
        _write_json_atomic(path, renamed)
    return True


def _validate_dataset_root(dataset_root: Path) -> None:
    required_paths = [
        dataset_root / "data",
        dataset_root / "meta" / "info.json",
        dataset_root / "meta" / "stats.json",
        dataset_root / "videos",
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Dataset root is missing required paths:\n" + "\n".join(missing))


def _print_status(dataset_root: Path) -> None:
    info = _read_json(dataset_root / "meta" / "info.json")
    feature_keys = list(info.get("features", {}).keys())
    print("feature keys:")
    for key in feature_keys:
        print(f"  - {key}")

    sample_parquet = next((dataset_root / "data").rglob("*.parquet"), None)
    if sample_parquet is not None:
        table = pq.read_table(sample_parquet)
        print(f"sample parquet: {sample_parquet}")
        print("sample parquet columns:")
        for name in table.column_names:
            print(f"  - {name}")

    videos_root = dataset_root / "videos"
    print("video directories:")
    for path in sorted(videos_root.iterdir()):
        if path.is_dir():
            print(f"  - {path.name}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rename a real LeRobot dataset into the OpenPI camera-CV field names. "
            "This rewrites parquet columns, updates meta/info.json and meta/stats.json, "
            "and renames the videos/<video_key> directories."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REAL_DATASET_ROOT,
        help="Path to the LeRobot dataset root to rename.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the changes in place. Without this flag the script only prints the planned changes.",
    )
    parser.add_argument(
        "--show-status",
        action="store_true",
        help="Print current feature keys, sample parquet columns, and video directories after planning/applying.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every parquet file and every directory rename instead of only summaries.",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    _validate_dataset_root(dataset_root)

    info_path = dataset_root / "meta" / "info.json"
    stats_path = dataset_root / "meta" / "stats.json"
    videos_root = dataset_root / "videos"
    parquet_paths = sorted((dataset_root / "data").rglob("*.parquet"))

    print(f"{'Applying' if args.apply else 'Planning'} renames in: {dataset_root}")
    print("rename map:")
    for old_key, new_key in DATASET_KEY_RENAMES.items():
        print(f"  - {old_key} -> {new_key}")

    changed_info = _rename_json_file(info_path, apply_changes=args.apply)
    changed_stats = _rename_json_file(stats_path, apply_changes=args.apply)
    print(f"meta/info.json: {'rename needed' if changed_info else 'already OK'}")
    print(f"meta/stats.json: {'rename needed' if changed_stats else 'already OK'}")

    changed_parquet_files = 0
    for parquet_path in parquet_paths:
        changed, renamed_pairs = _rename_parquet_columns(parquet_path, apply_changes=args.apply)
        if changed:
            changed_parquet_files += 1
            if args.verbose:
                pairs_str = ", ".join(f"{src}->{dst}" for src, dst in renamed_pairs)
                print(f"parquet: {parquet_path} [{pairs_str}]")

    if changed_parquet_files == 0:
        print("parquet: already OK")
    else:
        print(f"parquet files touched: {changed_parquet_files}")

    dir_renames = _rename_video_dirs(videos_root, apply_changes=args.apply)
    if dir_renames:
        if args.verbose:
            print("video dir renames:")
            for src, dst in dir_renames:
                print(f"  - {src.name} -> {dst.name}")
        else:
            print(f"video directories to rename: {len(dir_renames)}")
    else:
        print("video directories: already OK")

    if args.show_status:
        _print_status(dataset_root)

    if not args.apply:
        print("Dry run only. Re-run with --apply to modify the dataset in place.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
