#!/usr/bin/env python3
"""
Extract top-camera frames for pretrain JSON episodes and write updated JSONs.

Expected input layout:
  <input_root>/
    jsons/
      **/episode_*.json
    videos/
      <data_source_file stem>.mp4

For each JSON row, this script:
  1. reads `data_source_file`
  2. opens `<input_root>/videos/<stem(data_source_file)>.mp4`
  3. extracts the frame referenced by `frame_index` (or `index` as fallback)
  4. saves the JPEG under the output directory
  5. writes the absolute saved path into `observation.image.top_rgb`

The updated JSONs are written under:
  <output_root>/jsons/<same relative path as under input_root/jsons>

Extracted images are written under:
  <output_root>/images/<same relative path as under input_root/jsons>/<episode_stem>/
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from tqdm import tqdm
import tyro


def _load_rows(json_path: Path) -> list[dict[str, Any]]:
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected non-empty list in {json_path}")
    return rows


def _find_jsons(json_root: Path, json_glob: str) -> list[Path]:
    return sorted(p for p in json_root.glob(json_glob) if p.is_file())


def _to_abs_posix(path: Path) -> str:
    return path.resolve().as_posix()


def _get_row_frame_index(row: dict[str, Any]) -> int:
    if "frame_index" in row and row["frame_index"] is not None:
        return int(row["frame_index"])
    if "index" in row and row["index"] is not None:
        return int(row["index"])
    raise KeyError("Row is missing both 'frame_index' and fallback 'index'")


def _get_video_path(input_root: Path, data_source_file: str) -> Path:
    video_stem = Path(data_source_file).stem
    return input_root / "videos" / f"{video_stem}.mp4"


def _extract_requested_frames(video_path: Path, requested_frames: list[int], output_dir: Path) -> tuple[dict[int, str], int]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not requested_frames:
        return {}

    unique_frames = sorted(set(int(f) for f in requested_frames))

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use ffmpeg's default frame extraction behavior (without -vsync 0) so the
    # produced frame numbering matches the frame counts used by the source JSONs.
    output_pattern = output_dir / "frame_%06d.jpg"
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(video_path), str(output_pattern)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed for {video_path} with code {result.returncode}: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )

    extracted_frames = sorted(output_dir.glob("frame_*.jpg"))
    total_frames = len(extracted_frames)
    if total_frames == 0:
        raise RuntimeError(f"No frames were extracted from {video_path}")

    frame_map = {
        frame_idx: _to_abs_posix(extracted_frames[frame_idx])
        for frame_idx in unique_frames
        if 0 <= frame_idx < total_frames
    }
    return frame_map, total_frames


def _process_json(
    input_root: Path, json_root: Path, json_path: Path, output_root: Path
) -> tuple[bool, int, int, Path | None, str | None, str | None]:
    try:
        rows = _load_rows(json_path)
        data_source_file = str(rows[0]["data_source_file"])
        video_path = _get_video_path(input_root, data_source_file)

        requested_frames = [_get_row_frame_index(row) for row in rows]

        relative_json_path = json_path.relative_to(json_root)
        episode_stem = json_path.stem
        image_dir = output_root / "images" / relative_json_path.parent / episode_stem
        frame_map, total_frames = _extract_requested_frames(video_path, requested_frames, image_dir)

        updated_rows: list[dict[str, Any]] = []
        skipped_rows = 0
        for row in rows:
            updated = dict(row)
            frame_idx = _get_row_frame_index(row)
            if frame_idx not in frame_map:
                skipped_rows += 1
                continue
            updated["observation.image.top_rgb"] = frame_map[frame_idx]
            updated_rows.append(updated)

        output_json_path = output_root / "jsons" / relative_json_path
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(updated_rows, indent=2), encoding="utf-8")
        return True, len(updated_rows), skipped_rows, output_json_path, str(video_path), None
    except Exception as exc:
        video_path_str = None
        try:
            if "rows" in locals() and rows:
                data_source_file = str(rows[0]["data_source_file"])
                video_path_str = str(_get_video_path(input_root, data_source_file))
        except Exception:
            video_path_str = None
        return False, 0, 0, None, video_path_str, f"{type(exc).__name__}: {exc}"


def main(
    *,
    input_root: str,
    output_root: str,
    json_glob: str = "**/episode_*.json",
    workers: int = max(1, min(16, os.cpu_count() or 1)),
) -> None:
    input_root_path = Path(input_root).resolve()
    json_root = input_root_path / "jsons"
    output_root_path = Path(output_root).resolve()
    output_root_path.mkdir(parents=True, exist_ok=True)

    if not input_root_path.exists():
        raise FileNotFoundError(f"Input root not found: {input_root_path}")
    if not json_root.exists():
        raise FileNotFoundError(f"JSON root not found: {json_root}")
    if not (input_root_path / "videos").exists():
        raise FileNotFoundError(f"Video root not found: {input_root_path / 'videos'}")

    json_paths = _find_jsons(json_root, json_glob)
    if not json_paths:
        raise FileNotFoundError(f"No JSON files found under {json_root} with glob '{json_glob}'")

    total_rows = 0
    total_skipped_rows = 0
    error_records: list[tuple[Path, str | None, str]] = []
    workers = max(int(workers), 1)
    if workers == 1:
        for json_path in tqdm(json_paths, desc="Processing pretrain JSONs", unit="json"):
            ok, row_count, skipped_rows, output_json_path, video_path, error = _process_json(
                input_root_path, json_root, json_path, output_root_path
            )
            if ok:
                total_rows += row_count
                total_skipped_rows += skipped_rows
                tqdm.write(f"[OK] {json_path} -> {output_json_path} ({row_count} rows, skipped={skipped_rows})")
            else:
                assert error is not None
                error_records.append((json_path, video_path, error))
                tqdm.write(f"[ERR] {json_path} ({video_path}): {error}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_process_json, input_root_path, json_root, json_path, output_root_path): json_path
                for json_path in json_paths
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing pretrain JSONs", unit="json"):
                json_path = futures[future]
                ok, row_count, skipped_rows, output_json_path, video_path, error = future.result()
                if ok:
                    total_rows += row_count
                    total_skipped_rows += skipped_rows
                    tqdm.write(f"[OK] {json_path} -> {output_json_path} ({row_count} rows, skipped={skipped_rows})")
                else:
                    assert error is not None
                    error_records.append((json_path, video_path, error))
                    tqdm.write(f"[ERR] {json_path} ({video_path}): {error}")

    error_log_path = output_root_path / "error.log"
    if error_records:
        unique_video_errors: dict[str, tuple[Path, str]] = {}
        for json_path, video_path, error in error_records:
            key = video_path or f"<unknown>::{json_path}"
            if key not in unique_video_errors:
                unique_video_errors[key] = (json_path, error)

        lines = []
        for video_path, (json_path, error) in sorted(unique_video_errors.items()):
            lines.append(f"video: {video_path}")
            lines.append(f"json: {json_path}")
            lines.append(f"error: {error}")
            lines.append("")
        error_log_path.write_text("\n".join(lines), encoding="utf-8")
    else:
        error_log_path.write_text("", encoding="utf-8")

    print(f"\nProcessed {len(json_paths)} JSON files")
    print(f"Total rows updated: {total_rows}")
    print(f"Total rows skipped: {total_skipped_rows}")
    print(f"Output root: {output_root_path}")
    print(f"Errors: {len(error_records)}")
    print(f"Error log: {error_log_path}")


if __name__ == "__main__":
    tyro.cli(main)
