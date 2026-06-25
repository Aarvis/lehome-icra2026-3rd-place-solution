#!/usr/bin/env python3
"""
Extract all episodes for all dataset roots found under Datasets/example and save:
1) one CSV/JSON per episode
2) decoded RGB images per episode and camera

This variant avoids OpenCV video decoding entirely and uses:
- ffprobe for metadata
- ffmpeg with software decode for frame extraction

No CLI args are required. Configure constants in this file if needed.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import re
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


THIS_DIR = Path(__file__).resolve().parent
EXAMPLE_ROOT = THIS_DIR / "example"
OUTPUT_ROOT = THIS_DIR / "individual_garment_type_exports_ffmpeg"
OUTPUT_FORMAT = "both"  # csv, json, or both
SKIP_DIR_NAMES = {".cache"}
DATASET_MAX_WORKERS = max(1, min(16, os.cpu_count() or 1))
JPEG_QUALITY = 2

CAMERA_KEYS = {
    "top": "observation.images.top_rgb",
    "right": "observation.images.right_rgb",
    "left": "observation.images.left_rgb",
}

DATA_COLUMNS = [
    "observation.state",
    "action",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
]


def _to_py(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _extract_prompt(tasks_value: Any) -> str:
    if isinstance(tasks_value, (list, tuple)) and len(tasks_value) > 0:
        return str(tasks_value[0])
    if isinstance(tasks_value, np.ndarray) and tasks_value.size > 0:
        return str(tasks_value.tolist()[0])
    return str(tasks_value)


def is_dataset_root(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "data").is_dir()
        and (path / "meta").is_dir()
        and (path / "videos").is_dir()
        and (path / "meta" / "episodes").is_dir()
    )


def should_skip_path(path: Path, root: Path) -> bool:
    try:
        rel = path.relative_to(root)
        parts = rel.parts
    except ValueError:
        parts = path.parts
    return any(part in SKIP_DIR_NAMES for part in parts)


def discover_dataset_roots(example_root: Path) -> list[Path]:
    if not example_root.exists():
        return []

    roots: list[Path] = []
    for candidate in example_root.rglob("*"):
        if should_skip_path(candidate, example_root):
            continue
        if is_dataset_root(candidate):
            roots.append(candidate)

    return sorted(set(roots), key=lambda p: p.as_posix())


def discover_episode_parquets(dataset_root: Path) -> list[dict[str, Path | str]]:
    episodes_root = dataset_root / "meta" / "episodes"
    specs: list[dict[str, Path | str]] = []
    for episodes_parquet in sorted(episodes_root.rglob("*.parquet")):
        rel = episodes_parquet.relative_to(episodes_root)
        pair_id = rel.with_suffix("").as_posix().replace("/", "__")
        specs.append({"pair_id": pair_id, "episodes_parquet": episodes_parquet})
    return specs


def discover_data_parquets(dataset_root: Path) -> list[Path]:
    return sorted((dataset_root / "data").rglob("*.parquet"))


def parse_chunk_file_from_data_path(data_root: Path, parquet_path: Path) -> tuple[int, int] | None:
    rel = parquet_path.relative_to(data_root).as_posix()
    m_chunk = re.search(r"chunk-(\d+)", rel)
    m_file = re.search(r"file-(\d+)\.parquet$", rel)
    if not m_chunk or not m_file:
        return None
    return int(m_chunk.group(1)), int(m_file.group(1))


def build_data_parquet_lookup(dataset_root: Path) -> dict[tuple[int, int], Path]:
    data_root = dataset_root / "data"
    lookup: dict[tuple[int, int], Path] = {}
    for data_parquet in discover_data_parquets(dataset_root):
        key = parse_chunk_file_from_data_path(data_root, data_parquet)
        if key is not None:
            lookup[key] = data_parquet
    return lookup


def dataset_label(dataset_root: Path) -> str:
    rel = dataset_root.relative_to(EXAMPLE_ROOT)
    label = rel.as_posix().replace("/", "__")
    return label if label else dataset_root.name


def garment_type_from_dataset_root(dataset_root: Path) -> str:
    rel = dataset_root.relative_to(EXAMPLE_ROOT)
    if rel.parts:
        return rel.parts[0]
    return dataset_root.name


def resolve_video_path(dataset_root: Path, episode_meta: pd.Series, camera_key: str) -> Path:
    chunk = int(episode_meta[f"videos/{camera_key}/chunk_index"])
    file_idx = int(episode_meta[f"videos/{camera_key}/file_index"])
    return dataset_root / "videos" / camera_key / f"chunk-{chunk:03d}" / f"file-{file_idx:03d}.mp4"


def get_episode_video_bounds(episode_meta: pd.Series, camera_key: str) -> tuple[float, float]:
    start_ts = float(episode_meta[f"videos/{camera_key}/from_timestamp"])
    end_ts = float(episode_meta[f"videos/{camera_key}/to_timestamp"])
    if end_ts < start_ts:
        raise ValueError(f"Invalid video timestamp bounds for {camera_key}: {start_ts} -> {end_ts}")
    return start_ts, end_ts


def probe_video_metadata(video_path: Path) -> tuple[float, int]:
    ffprobe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        probe = subprocess.run(ffprobe_cmd, capture_output=True, text=True, check=True)
        info = json.loads(probe.stdout)
        stream = (info.get("streams") or [{}])[0]
        rate = str(stream.get("avg_frame_rate", "0/1"))
        num, den = rate.split("/")
        num_f = float(num)
        den_f = float(den) if float(den) != 0.0 else 1.0
        fps = num_f / den_f

        nb_frames = stream.get("nb_frames")
        if nb_frames is not None and str(nb_frames).isdigit():
            frame_count = int(nb_frames)
        else:
            duration = float(stream.get("duration", 0.0) or 0.0)
            frame_count = int(round(duration * fps)) if duration > 0.0 and fps > 0.0 else 0
    except Exception as exc:
        raise RuntimeError(f"ffprobe failed for {video_path}: {exc}") from exc

    if fps <= 0.0 or frame_count <= 0:
        raise RuntimeError(f"Invalid video metadata for {video_path}: fps={fps}, frame_count={frame_count}")

    return fps, frame_count


def extract_camera_frames(
    video_path: Path,
    out_dir: Path,
    start_ts: float,
    end_ts: float,
) -> tuple[dict[int, str], int, int]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("frame_*.jpg"):
        stale.unlink()

    fps, frame_count = probe_video_metadata(video_path)
    start_frame = max(0, min(frame_count - 1, int(round(start_ts * fps))))
    end_frame = max(start_frame, min(frame_count - 1, int(round(end_ts * fps))))

    duration = max(0.0, end_ts - start_ts)
    if duration <= 0.0:
        duration = max(1.0 / fps, 1e-3)

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-hwaccel",
        "none",
        "-ss",
        f"{start_ts:.6f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.6f}",
        "-q:v",
        str(JPEG_QUALITY),
        "-vsync",
        "0",
        "-start_number",
        str(start_frame),
        str(out_dir / "frame_%06d.jpg"),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        raise RuntimeError(f"ffmpeg extraction failed for {video_path}: {stderr}") from exc

    frame_path_map: dict[int, str] = {}
    for p in sorted(out_dir.glob("frame_*.jpg")):
        try:
            idx = int(p.stem.split("_")[-1])
        except Exception:
            continue
        frame_path_map[idx] = p.as_posix()

    if not frame_path_map:
        raise RuntimeError(f"No frames extracted from {video_path} [{start_frame}:{end_frame}]")

    extracted_frames = sorted(frame_path_map.keys())
    return frame_path_map, extracted_frames[0], extracted_frames[-1]


def map_row_to_frame_idx(row_pos: int, num_rows: int, first_frame: int, last_frame: int) -> int:
    if num_rows <= 1 or first_frame >= last_frame:
        return first_frame
    alpha = row_pos / float(num_rows - 1)
    return int(round(first_frame + alpha * (last_frame - first_frame)))


def nearest_available_frame(target_frame: int, available_frames: list[int]) -> int:
    if target_frame in available_frames:
        return target_frame
    return min(available_frames, key=lambda x: abs(x - target_frame))


def get_data_bundle(
    data_parquet: Path,
    data_cache: dict[Path, tuple[pd.DataFrame, dict[int, Any]]],
) -> tuple[pd.DataFrame, dict[int, Any], bool]:
    if data_parquet in data_cache:
        df, groups = data_cache[data_parquet]
        return df, groups, False

    df = pd.read_parquet(data_parquet, columns=DATA_COLUMNS)
    groups = df.groupby("episode_index").groups
    data_cache[data_parquet] = (df, groups)
    return df, groups, True


def resolve_primary_data_parquet(
    episode_meta: pd.Series,
    data_lookup: dict[tuple[int, int], Path],
    data_files: list[Path],
) -> Path | None:
    if "data/chunk_index" in episode_meta.index and "data/file_index" in episode_meta.index:
        key = (int(episode_meta["data/chunk_index"]), int(episode_meta["data/file_index"]))
        if key in data_lookup:
            return data_lookup[key]

    if len(data_files) == 1:
        return data_files[0]

    return None


def _rows_by_episode_in_file(
    episode_index: int,
    data_parquet: Path,
    data_cache: dict[Path, tuple[pd.DataFrame, dict[int, Any]]],
) -> tuple[pd.DataFrame | None, bool]:
    df, groups, loaded_now = get_data_bundle(data_parquet, data_cache)
    if episode_index not in groups:
        return None, loaded_now

    rows = df.loc[groups[episode_index]].copy()
    if rows.empty:
        return None, loaded_now

    rows.reset_index(drop=True, inplace=True)
    return rows, loaded_now


def load_episode_rows(
    episode_meta: pd.Series,
    episode_index: int,
    primary_data_parquet: Path | None,
    data_files: list[Path],
    data_cache: dict[Path, tuple[pd.DataFrame, dict[int, Any]]],
) -> tuple[pd.DataFrame, Path, int]:
    new_files_loaded = 0
    tried: set[Path] = set()

    if primary_data_parquet is not None:
        rows, loaded_now = _rows_by_episode_in_file(episode_index, primary_data_parquet, data_cache)
        new_files_loaded += int(loaded_now)
        tried.add(primary_data_parquet)
        if rows is not None:
            return rows, primary_data_parquet, new_files_loaded

    for data_parquet in data_files:
        if data_parquet in tried:
            continue
        rows, loaded_now = _rows_by_episode_in_file(episode_index, data_parquet, data_cache)
        new_files_loaded += int(loaded_now)
        if rows is not None:
            return rows, data_parquet, new_files_loaded

    raise ValueError(f"No rows found for episode_index={episode_index}")


def build_episode_table(
    rows: pd.DataFrame,
    prompt: str,
    camera_frame_maps: dict[str, dict[int, str]],
    camera_frame_ranges: dict[str, tuple[int, int]],
    garment_type: str,
    dataset_name: str,
    dataset_part: str,
    data_source_file: str,
) -> list[dict[str, Any]]:
    num_rows = len(rows)
    available_by_cam = {cam: sorted(frame_map.keys()) for cam, frame_map in camera_frame_maps.items()}

    output: list[dict[str, Any]] = []
    for i, row in rows.iterrows():
        top_target = map_row_to_frame_idx(i, num_rows, *camera_frame_ranges["top"])
        right_target = map_row_to_frame_idx(i, num_rows, *camera_frame_ranges["right"])
        left_target = map_row_to_frame_idx(i, num_rows, *camera_frame_ranges["left"])

        top_frame = nearest_available_frame(top_target, available_by_cam["top"])
        right_frame = nearest_available_frame(right_target, available_by_cam["right"])
        left_frame = nearest_available_frame(left_target, available_by_cam["left"])

        output.append(
            {
                "garment_type": garment_type,
                "dataset_name": dataset_name,
                "dataset_part": dataset_part,
                "data_source_file": data_source_file,
                "prompt": prompt,
                "observation.state": _to_py(row["observation.state"]),
                "action": _to_py(row["action"]),
                "timestamp": _to_py(row["timestamp"]),
                "index": _to_py(row["index"]),
                "episode_index": _to_py(row["episode_index"]),
                "frame_index": _to_py(row["frame_index"]),
                "task_index": _to_py(row["task_index"]),
                "observation.image.top_rgb": camera_frame_maps["top"][top_frame],
                "observation.image.right_rgb": camera_frame_maps["right"][right_frame],
                "observation.image.left_rgb": camera_frame_maps["left"][left_frame],
            }
        )
    return output


def save_episode_outputs(
    records: list[dict[str, Any]],
    csv_dir: Path,
    json_dir: Path,
    episode_index: int,
) -> tuple[Path | None, Path | None]:
    csv_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    csv_path = csv_dir / f"episode_{episode_index:06d}.csv"
    json_path = json_dir / f"episode_{episode_index:06d}.json"

    saved_csv: Path | None = None
    saved_json: Path | None = None

    if OUTPUT_FORMAT in {"json", "both"}:
        json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        saved_json = json_path

    if OUTPUT_FORMAT in {"csv", "both"}:
        df = pd.DataFrame(records)
        df_csv = df.copy()
        df_csv["observation.state"] = df_csv["observation.state"].apply(lambda x: json.dumps(x))
        df_csv["action"] = df_csv["action"].apply(lambda x: json.dumps(x))
        df_csv.to_csv(csv_path, index=False)
        saved_csv = csv_path

    return saved_csv, saved_json


def make_stats(datasets_discovered: int = 0) -> dict[str, Any]:
    return {
        "datasets_discovered": datasets_discovered,
        "datasets_processed": 0,
        "datasets_skipped": 0,
        "episode_parquet_files_discovered": 0,
        "episode_parquet_files_processed": 0,
        "episode_parquet_files_skipped": 0,
        "data_parquet_files_discovered": 0,
        "data_parquet_files_loaded": 0,
        "episodes_total": 0,
        "episodes_processed": 0,
        "episodes_failed": 0,
        "rows_processed": 0,
        "frames_extracted_total": 0,
        "frames_extracted_by_camera": {cam: 0 for cam in CAMERA_KEYS},
        "csv_written": 0,
        "json_written": 0,
    }


def merge_stats(target: dict[str, Any], partial: dict[str, Any]) -> None:
    scalar_keys = [
        "datasets_processed",
        "datasets_skipped",
        "episode_parquet_files_discovered",
        "episode_parquet_files_processed",
        "episode_parquet_files_skipped",
        "data_parquet_files_discovered",
        "data_parquet_files_loaded",
        "episodes_total",
        "episodes_processed",
        "episodes_failed",
        "rows_processed",
        "frames_extracted_total",
        "csv_written",
        "json_written",
    ]
    for key in scalar_keys:
        target[key] += int(partial[key])

    for cam in CAMERA_KEYS:
        target["frames_extracted_by_camera"][cam] += int(partial["frames_extracted_by_camera"][cam])


def compact_progress_label(label: str, max_len: int = 28) -> str:
    if len(label) <= max_len:
        return label
    return f"...{label[-(max_len - 3):]}"


def process_dataset_root(root: Path) -> dict[str, Any]:
    stats = make_stats()
    warnings: list[str] = []

    ds_label = dataset_label(root)
    garment_type = garment_type_from_dataset_root(root)
    pair_specs = discover_episode_parquets(root)
    data_files = discover_data_parquets(root)
    data_lookup = build_data_parquet_lookup(root)

    stats["data_parquet_files_discovered"] += len(data_files)

    if not pair_specs:
        stats["datasets_skipped"] += 1
        warnings.append(f"[Skip] {ds_label}: no episode parquet files found.")
        return {"dataset": ds_label, "stats": stats, "warnings": warnings}

    if not data_files:
        stats["datasets_skipped"] += 1
        warnings.append(f"[Skip] {ds_label}: no data parquet files found.")
        return {"dataset": ds_label, "stats": stats, "warnings": warnings}

    stats["datasets_processed"] += 1
    stats["episode_parquet_files_discovered"] += len(pair_specs)
    data_cache: dict[Path, tuple[pd.DataFrame, dict[int, Any]]] = {}
    ds_short = compact_progress_label(ds_label)

    pair_iter = tqdm(
        pair_specs,
        desc=f"{ds_short} files",
        unit="ep-file",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.5,
    )
    for pair in pair_iter:
        pair_id = str(pair["pair_id"])
        episodes_parquet = Path(pair["episodes_parquet"])

        if not episodes_parquet.exists():
            stats["episode_parquet_files_skipped"] += 1
            warnings.append(f"[Skip] {ds_label}/{pair_id}: missing episodes parquet.")
            continue

        stats["episode_parquet_files_processed"] += 1
        episodes_df = pd.read_parquet(episodes_parquet)

        pair_out_root = OUTPUT_ROOT / ds_label / pair_id
        images_root = pair_out_root / "images"
        csv_root = pair_out_root / "csv"
        json_root = pair_out_root / "json"
        images_root.mkdir(parents=True, exist_ok=True)

        stats["episodes_total"] += len(episodes_df)

        pair_short = compact_progress_label(pair_id, max_len=24)
        episode_iter = tqdm(
            episodes_df.iterrows(),
            total=len(episodes_df),
            desc=f"{ds_short}/{pair_short}",
            unit="episode",
            leave=False,
            dynamic_ncols=True,
            mininterval=0.5,
        )
        for _, episode_meta in episode_iter:
            episode_index = int(episode_meta["episode_index"])
            prompt = _extract_prompt(episode_meta["tasks"])

            try:
                primary_data_parquet = resolve_primary_data_parquet(episode_meta, data_lookup, data_files)
                rows, used_data_parquet, newly_loaded = load_episode_rows(
                    episode_meta=episode_meta,
                    episode_index=episode_index,
                    primary_data_parquet=primary_data_parquet,
                    data_files=data_files,
                    data_cache=data_cache,
                )
                stats["data_parquet_files_loaded"] += newly_loaded

                episode_img_root = images_root / f"episode_{episode_index:06d}"
                camera_frame_maps: dict[str, dict[int, str]] = {}
                camera_frame_ranges: dict[str, tuple[int, int]] = {}

                for short_name, camera_key in CAMERA_KEYS.items():
                    video_path = resolve_video_path(root, episode_meta, camera_key)
                    from_ts, to_ts = get_episode_video_bounds(episode_meta, camera_key)
                    out_dir = episode_img_root / short_name
                    frame_map, first_frame, last_frame = extract_camera_frames(video_path, out_dir, from_ts, to_ts)
                    camera_frame_maps[short_name] = frame_map
                    camera_frame_ranges[short_name] = (first_frame, last_frame)

                    stats["frames_extracted_total"] += len(frame_map)
                    stats["frames_extracted_by_camera"][short_name] += len(frame_map)

                records = build_episode_table(
                    rows=rows,
                    prompt=prompt,
                    camera_frame_maps=camera_frame_maps,
                    camera_frame_ranges=camera_frame_ranges,
                    garment_type=garment_type,
                    dataset_name=ds_label,
                    dataset_part=pair_id,
                    data_source_file=used_data_parquet.name,
                )
                saved_csv, saved_json = save_episode_outputs(records, csv_root, json_root, episode_index)

                stats["episodes_processed"] += 1
                stats["rows_processed"] += len(records)
                if saved_csv is not None:
                    stats["csv_written"] += 1
                if saved_json is not None:
                    stats["json_written"] += 1
                episode_iter.set_postfix(ep=episode_index, rows=len(records))
            except Exception as exc:
                stats["episodes_failed"] += 1
                warnings.append(f"[Warn] {ds_label}/{pair_id} episode_index={episode_index} failed: {exc}")

    return {"dataset": ds_label, "stats": stats, "warnings": warnings}


def main() -> None:
    global EXAMPLE_ROOT

    if EXAMPLE_ROOT.exists():
        source_root = EXAMPLE_ROOT
    else:
        source_root = THIS_DIR / "all_garment_individual"

    if not source_root.exists():
        raise FileNotFoundError(f"Source root does not exist: {source_root}")

    EXAMPLE_ROOT = source_root

    dataset_roots = discover_dataset_roots(EXAMPLE_ROOT)
    if not dataset_roots:
        raise RuntimeError(f"No dataset roots found under: {EXAMPLE_ROOT}")

    stats = make_stats(datasets_discovered=len(dataset_roots))

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"[Info] Source root: {EXAMPLE_ROOT}")
    print(f"[Info] Output root: {OUTPUT_ROOT}")
    print(f"[Info] Output format: {OUTPUT_FORMAT}")
    print(f"[Info] Dataset roots discovered: {len(dataset_roots)}")
    print(f"[Info] Dataset worker processes: {min(DATASET_MAX_WORKERS, len(dataset_roots))}")

    max_workers = min(DATASET_MAX_WORKERS, len(dataset_roots))
    if max_workers <= 1:
        for root in tqdm(dataset_roots, desc="Datasets", unit="dataset"):
            try:
                result = process_dataset_root(root)
            except Exception as exc:
                print(f"[Warn] {dataset_label(root)} failed at dataset level: {exc}")
                continue
            merge_stats(stats, result["stats"])
            for message in result["warnings"]:
                print(message)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_root = {executor.submit(process_dataset_root, root): root for root in dataset_roots}
            for future in tqdm(as_completed(future_to_root), total=len(future_to_root), desc="Datasets", unit="dataset"):
                root = future_to_root[future]
                try:
                    result = future.result()
                except Exception as exc:
                    print(f"[Warn] {dataset_label(root)} failed at dataset level: {exc}")
                    continue
                merge_stats(stats, result["stats"])
                for message in result["warnings"]:
                    print(message)

    print("\n[Done] Extraction completed.")
    print("[Stats]")
    print(f"  Dataset roots discovered:   {stats['datasets_discovered']}")
    print(f"  Dataset roots processed:    {stats['datasets_processed']}")
    print(f"  Dataset roots skipped:      {stats['datasets_skipped']}")
    print(f"  Episode parquet discovered: {stats['episode_parquet_files_discovered']}")
    print(f"  Episode parquet processed:  {stats['episode_parquet_files_processed']}")
    print(f"  Episode parquet skipped:    {stats['episode_parquet_files_skipped']}")
    print(f"  Data parquet discovered:    {stats['data_parquet_files_discovered']}")
    print(f"  Data parquet loaded:        {stats['data_parquet_files_loaded']}")
    print(f"  Episodes discovered:        {stats['episodes_total']}")
    print(f"  Episodes processed:         {stats['episodes_processed']}")
    print(f"  Episodes failed:            {stats['episodes_failed']}")
    print(f"  Total individual rows:      {stats['rows_processed']}")
    print(f"  CSV files written:          {stats['csv_written']}")
    print(f"  JSON files written:         {stats['json_written']}")
    print(f"  Total frames extracted:     {stats['frames_extracted_total']}")
    print(
        "  Frames by camera:           "
        f"top={stats['frames_extracted_by_camera']['top']}, "
        f"right={stats['frames_extracted_by_camera']['right']}, "
        f"left={stats['frames_extracted_by_camera']['left']}"
    )
    print(f"  Output root:                {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
