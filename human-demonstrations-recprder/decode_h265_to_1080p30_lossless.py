from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm

DEFAULT_CODEC = "input"
DEFAULT_CRF = 18
DEFAULT_PRESET = "slow"
DEFAULT_ENGINE = "auto"
DEFAULT_CONTAINER = "mkv"
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
VIDEO_EXTENSIONS = {
    ".3gp",
    ".asf",
    ".avi",
    ".flv",
    ".m2ts",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".mts",
    ".mxf",
    ".ts",
    ".webm",
    ".wmv",
}
GPU_ENCODER_CANDIDATES = {
    "h264": ["h264_nvenc", "h264_qsv", "h264_amf"],
    "h265": ["hevc_nvenc", "hevc_qsv", "hevc_amf"],
}
GPU_BACKEND_ENCODER_ALIASES = {
    "h264": {
        "nvenc": "h264_nvenc",
        "qsv": "h264_qsv",
        "amf": "h264_amf",
    },
    "h265": {
        "nvenc": "hevc_nvenc",
        "qsv": "hevc_qsv",
        "amf": "hevc_amf",
    },
}
SOURCE_CODEC_ALIASES = {
    "h264": "h264",
    "avc1": "h264",
    "hevc": "h265",
    "h265": "h265",
    "hev1": "h265",
}
GPU_ENCODER_CHOICES = [
    "auto",
    "nvenc",
    "qsv",
    "amf",
    "h264_nvenc",
    "h264_qsv",
    "h264_amf",
    "hevc_nvenc",
    "hevc_qsv",
    "hevc_amf",
]
CPU_PRESETS = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"]
QSV_PRESETS = ["veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"]
AMF_QUALITY_BY_PRESET = {
    "ultrafast": "speed",
    "superfast": "speed",
    "veryfast": "speed",
    "faster": "speed",
    "fast": "balanced",
    "medium": "balanced",
    "slow": "quality",
    "slower": "quality",
    "veryslow": "quality",
}
NVENC_PRESET_BY_PRESET = {
    "ultrafast": "p1",
    "superfast": "p2",
    "veryfast": "p3",
    "faster": "p4",
    "fast": "p5",
    "medium": "p5",
    "slow": "p6",
    "slower": "p7",
    "veryslow": "p7",
}


@dataclass(frozen=True)
class ExecutionPlan:
    engine: str
    encoder_names: dict[str, str]
    jobs: int
    worker_threads: int
    reason: str


@dataclass(frozen=True)
class SourceMediaInfo:
    duration_seconds: float | None
    width: int | None
    height: int | None
    fps: float | None
    codec: str | None


@dataclass(frozen=True)
class JobSpec:
    index: int
    total: int
    source_path: Path
    output_path: Path
    source_info: SourceMediaInfo
    output_codec: str


@dataclass(frozen=True)
class JobResult:
    job: JobSpec
    success: bool
    skipped: bool
    error: str | None = None


def write_message(message: str, *, error: bool = False) -> None:
    tqdm.write(message, file=sys.stderr if error else sys.stdout)


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise FileNotFoundError(f"{name} was not found on PATH.")
    return path


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def parse_float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_positive_int(value: object) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def parse_frame_rate(value: object) -> float | None:
    if not value:
        return None

    if isinstance(value, (int, float)):
        parsed = float(value)
        return parsed if parsed > 0 else None

    raw = str(value).strip()
    if not raw or raw in {"0", "0/0"}:
        return None

    if "/" in raw:
        numerator_text, denominator_text = raw.split("/", 1)
        numerator = parse_float(numerator_text)
        denominator = parse_float(denominator_text)
        if numerator is None or denominator in {None, 0.0}:
            return None
        return numerator / denominator

    parsed = parse_float(raw)
    return parsed if parsed and parsed > 0 else None


def normalize_source_codec(value: object) -> str | None:
    if not value:
        return None
    return SOURCE_CODEC_ALIASES.get(str(value).strip().lower())


def probe_media_info(ffprobe_path: str, input_path: Path) -> SourceMediaInfo:
    command = [
        ffprobe_path,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(input_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout or "{}")

    duration_seconds = parse_float(payload.get("format", {}).get("duration"))
    video_stream = next((stream for stream in payload.get("streams", []) if stream.get("codec_type") == "video"), None)

    if duration_seconds is None:
        for stream in payload.get("streams", []):
            duration_seconds = parse_float(stream.get("duration"))
            if duration_seconds is not None:
                break

    width = parse_positive_int(video_stream.get("width")) if video_stream else None
    height = parse_positive_int(video_stream.get("height")) if video_stream else None
    fps = None
    codec = None
    if video_stream:
        fps = parse_frame_rate(video_stream.get("avg_frame_rate"))
        if fps is None:
            fps = parse_frame_rate(video_stream.get("r_frame_rate"))
        codec = normalize_source_codec(video_stream.get("codec_name"))

    return SourceMediaInfo(
        duration_seconds=duration_seconds,
        width=width,
        height=height,
        fps=fps,
        codec=codec,
    )


def discover_video_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]

    candidates = [
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    candidates.sort()
    return candidates


def default_output_dir(
    input_path: Path,
    preserve_source_properties: bool = False,
    preserve_fps: bool = False,
) -> Path:
    if preserve_source_properties:
        suffix = "converted_source_lossless"
    elif preserve_fps:
        suffix = "converted_1080p_sourcefps_lossless"
    else:
        suffix = "converted_1080p30_lossless"
    if input_path.is_file():
        return input_path.parent / suffix
    return input_path.parent / f"{input_path.name}_{suffix}"


def output_suffix_for_source(source_path: Path, container: str) -> str:
    if container == "input" and source_path.suffix:
        return source_path.suffix
    return ".mkv"


def format_fps_tag(fps: float | None) -> str:
    if fps is None or fps <= 0:
        return "sourcefps"

    nearest_integer = round(fps)
    if abs(fps - nearest_integer) < 0.01:
        return str(int(nearest_integer))
    return f"{fps:.3f}".rstrip("0").rstrip(".")


def build_resolution_tag(width: int, height: int, fps: float | None = 30.0) -> str:
    return f"{width}x{height}p{format_fps_tag(fps)}"


def build_output_path(
    source_path: Path,
    input_root: Path,
    output_dir: Path,
    output_codec: str,
    container: str,
    width: int,
    height: int,
    source_info: SourceMediaInfo,
    preserve_source_properties: bool,
    preserve_fps: bool,
    preserve_directory: bool,
    preserve_filename: bool,
) -> Path:
    if input_root.is_file() or not preserve_directory:
        relative_parent = Path()
    else:
        relative_parent = source_path.relative_to(input_root).parent

    effective_container = "input" if preserve_source_properties else container
    effective_width = source_info.width if preserve_source_properties and source_info.width else width
    effective_height = source_info.height if preserve_source_properties and source_info.height else height
    effective_fps = source_info.fps if (preserve_source_properties or preserve_fps) else 30.0
    if preserve_filename:
        filename = f"{source_path.stem}{output_suffix_for_source(source_path, effective_container)}"
    else:
        filename = (
            f"{source_path.stem}_{build_resolution_tag(effective_width, effective_height, effective_fps)}_{output_codec}_visually_lossless"
            f"{output_suffix_for_source(source_path, effective_container)}"
        )
    return output_dir / relative_parent / filename


def resolve_output_codec(requested_codec: str, source_info: SourceMediaInfo, source_path: Path) -> str:
    if requested_codec != "input":
        return requested_codec

    if source_info.codec is None:
        raise ValueError(
            f"Could not determine the source codec for {source_path}. "
            "Use --codec h264 or --codec h265 explicitly."
        )
    return source_info.codec


def resolve_requested_gpu_encoder(codec: str, requested_gpu_encoder: str) -> str | None:
    if requested_gpu_encoder == "auto":
        return None

    alias_map = GPU_BACKEND_ENCODER_ALIASES[codec]
    if requested_gpu_encoder in alias_map:
        return alias_map[requested_gpu_encoder]

    if requested_gpu_encoder not in GPU_ENCODER_CANDIDATES[codec]:
        valid_choices = ", ".join([*alias_map.keys(), *GPU_ENCODER_CANDIDATES[codec]])
        raise ValueError(
            f"--gpu-encoder {requested_gpu_encoder} is not valid for {codec.upper()}. "
            f"Choose one of: {valid_choices}."
        )

    return requested_gpu_encoder


def list_available_encoders(ffmpeg_path: str) -> set[str]:
    result = run_command([ffmpeg_path, "-hide_banner", "-encoders"])
    if result.returncode != 0:
        return set()

    encoders: set[str] = set()
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("Encoders:") or stripped.startswith("------"):
            continue
        parts = stripped.split()
        if len(parts) >= 2:
            encoders.add(parts[1])
    return encoders


def map_qsv_preset(preset: str) -> str:
    if preset in QSV_PRESETS:
        return preset
    if preset in {"ultrafast", "superfast"}:
        return "veryfast"
    return "veryslow"


def build_cpu_codec_args(codec: str, crf: int, preset: str) -> list[str]:
    if codec == "h264":
        return [
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "high",
            "-level:v",
            "4.1",
        ]

    return [
        "-c:v",
        "libx265",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p10le",
        "-x265-params",
        "aq-mode=3:aq-strength=0.85:deblock=-1,-1",
    ]


def build_gpu_codec_args(codec: str, crf: int, preset: str, encoder_name: str) -> list[str]:
    quality_value = max(0, min(51, crf))

    if encoder_name.endswith("_nvenc"):
        pixel_format = "yuv420p" if codec == "h264" else "p010le"
        profile = "high" if codec == "h264" else "main10"
        return [
            "-c:v",
            encoder_name,
            "-preset",
            NVENC_PRESET_BY_PRESET[preset],
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            str(quality_value),
            "-b:v",
            "0",
            "-spatial_aq",
            "1",
            "-aq-strength",
            "8",
            "-pix_fmt",
            pixel_format,
            "-profile:v",
            profile,
        ]

    if encoder_name.endswith("_qsv"):
        pixel_format = "nv12" if codec == "h264" else "p010le"
        profile = "main" if codec == "h264" else "main10"
        return [
            "-c:v",
            encoder_name,
            "-preset",
            map_qsv_preset(preset),
            "-global_quality",
            str(max(1, quality_value)),
            "-look_ahead_depth",
            "20",
            "-pix_fmt",
            pixel_format,
            "-profile:v",
            profile,
        ]

    if encoder_name.endswith("_amf"):
        pixel_format = "yuv420p" if codec == "h264" else "p010le"
        profile = "main" if codec == "h264" else "main10"
        return [
            "-c:v",
            encoder_name,
            "-usage",
            "high_quality",
            "-quality",
            AMF_QUALITY_BY_PRESET[preset],
            "-rc",
            "qvbr",
            "-qvbr_quality_level",
            str(max(1, quality_value)),
            "-pix_fmt",
            pixel_format,
            "-profile:v",
            profile,
        ]

    raise ValueError(f"Unsupported GPU encoder: {encoder_name}")


def build_video_codec_args(codec: str, crf: int, preset: str, engine: str, encoder_name: str | None) -> list[str]:
    if engine == "cpu":
        return build_cpu_codec_args(codec, crf, preset)
    if not encoder_name:
        raise ValueError("GPU execution requires a concrete encoder.")
    return build_gpu_codec_args(codec, crf, preset, encoder_name)


def build_ffmpeg_command(
    ffmpeg_path: str,
    input_path: Path,
    output_path: Path,
    overwrite: bool,
    codec: str,
    crf: int,
    preset: str,
    engine: str,
    encoder_name: str | None,
    worker_threads: int,
    capture_progress: bool,
    width: int,
    height: int,
    preserve_source_properties: bool,
    preserve_fps: bool,
) -> list[str]:
    command = [
        ffmpeg_path,
        "-y" if overwrite else "-n",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        str(max(1, worker_threads)),
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-map",
        "0:s?",
        "-map",
        "0:d?",
        "-map_metadata",
        "0",
        "-map_chapters",
        "0",
    ]
    if not preserve_source_properties:
        filter_steps = [
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos",
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black",
            "setsar=1",
        ]
        if not preserve_fps:
            filter_steps.insert(2, "fps=30")
        filter_chain = ",".join(filter_steps)
        command.extend(["-vf", filter_chain])

    command.extend(
        [
            *build_video_codec_args(codec, crf, preset, engine, encoder_name),
            "-c:a",
            "copy",
            "-c:s",
            "copy",
            "-c:d",
            "copy",
            "-max_muxing_queue_size",
            "4096",
        ]
    )
    if capture_progress:
        command.extend(["-progress", "pipe:1", "-nostats"])
    command.append(str(output_path))
    return command


def make_progress_bar(job: JobSpec, duration_seconds: float | None) -> tqdm:
    return tqdm(
        total=duration_seconds if duration_seconds and duration_seconds > 0 else None,
        desc=f"[{job.index}/{job.total}] {job.source_path.name}",
        unit="s",
        dynamic_ncols=True,
        leave=False,
    )


def transcode_with_progress(
    ffmpeg_path: str,
    job: JobSpec,
    overwrite: bool,
    crf: int,
    preset: str,
    plan: ExecutionPlan,
    width: int,
    height: int,
    preserve_source_properties: bool,
    preserve_fps: bool,
) -> None:
    progress_bar = make_progress_bar(job, job.source_info.duration_seconds)
    command = build_ffmpeg_command(
        ffmpeg_path=ffmpeg_path,
        input_path=job.source_path,
        output_path=job.output_path,
        overwrite=overwrite,
        codec=job.output_codec,
        crf=crf,
        preset=preset,
        engine=plan.engine,
        encoder_name=plan.encoder_names.get(job.output_codec),
        worker_threads=plan.worker_threads,
        capture_progress=True,
        width=width,
        height=height,
        preserve_source_properties=preserve_source_properties,
        preserve_fps=preserve_fps,
    )

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    output_lines: list[str] = []
    last_seconds = 0.0
    assert process.stdout is not None

    try:
        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue

            output_lines.append(line)
            if len(output_lines) > 200:
                output_lines.pop(0)

            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            if key == "out_time_ms":
                try:
                    last_seconds = max(0.0, int(value) / 1_000_000.0)
                except ValueError:
                    continue
                if progress_bar.total is not None:
                    progress_bar.n = min(last_seconds, progress_bar.total)
                else:
                    progress_bar.n = last_seconds
                progress_bar.refresh()
            elif key == "progress" and value == "end":
                if progress_bar.total is not None:
                    progress_bar.n = progress_bar.total
                else:
                    progress_bar.n = last_seconds
                progress_bar.refresh()
    finally:
        return_code = process.wait()
        progress_bar.close()

    if return_code != 0:
        job.output_path.unlink(missing_ok=True)
        error_text = "\n".join(output_lines).strip()
        raise RuntimeError(error_text or f"ffmpeg exited with code {return_code}.")


def extract_command_error(result: subprocess.CompletedProcess[str]) -> str:
    combined = "\n".join(part for part in [result.stdout.strip(), result.stderr.strip()] if part)
    if not combined:
        return f"ffmpeg exited with code {result.returncode}."
    lines = combined.splitlines()
    return "\n".join(lines[-10:])


def run_transcode_job(
    ffmpeg_path: str,
    job: JobSpec,
    overwrite: bool,
    crf: int,
    preset: str,
    plan: ExecutionPlan,
    width: int,
    height: int,
    preserve_source_properties: bool,
    preserve_fps: bool,
) -> JobResult:
    job.output_path.parent.mkdir(parents=True, exist_ok=True)
    command = build_ffmpeg_command(
        ffmpeg_path=ffmpeg_path,
        input_path=job.source_path,
        output_path=job.output_path,
        overwrite=overwrite,
        codec=job.output_codec,
        crf=crf,
        preset=preset,
        engine=plan.engine,
        encoder_name=plan.encoder_names.get(job.output_codec),
        worker_threads=plan.worker_threads,
        capture_progress=False,
        width=width,
        height=height,
        preserve_source_properties=preserve_source_properties,
        preserve_fps=preserve_fps,
    )
    result = run_command(command)
    if result.returncode != 0:
        job.output_path.unlink(missing_ok=True)
        return JobResult(job=job, success=False, skipped=False, error=extract_command_error(result))
    return JobResult(job=job, success=True, skipped=False)


def supports_hardware_encoding(
    ffmpeg_path: str,
    codec: str,
    encoder_name: str,
    crf: int,
    preset: str,
) -> bool:
    try:
        codec_args = build_gpu_codec_args(codec, crf, preset, encoder_name)
    except ValueError:
        return False

    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=128x128:r=30:d=0.2",
        "-frames:v",
        "1",
        *codec_args,
        "-f",
        "null",
        "-",
    ]
    return run_command(command).returncode == 0


def auto_gpu_encoder(
    ffmpeg_path: str,
    codec: str,
    crf: int,
    preset: str,
    available_encoders: set[str],
    requested_gpu_encoder: str | None = None,
) -> str | None:
    candidate_encoders = [requested_gpu_encoder] if requested_gpu_encoder else GPU_ENCODER_CANDIDATES[codec]
    for encoder_name in candidate_encoders:
        if encoder_name not in available_encoders:
            continue
        if supports_hardware_encoding(ffmpeg_path, codec, encoder_name, crf, preset):
            return encoder_name
    return None


def default_cpu_jobs(file_count: int, cpu_count: int) -> int:
    return max(1, min(file_count, max(1, cpu_count // 8)))


def default_gpu_jobs(file_count: int, cpu_count: int) -> int:
    return max(1, min(file_count, 3 if cpu_count >= 24 else 2))


def resolve_execution_plan(
    ffmpeg_path: str,
    sources: list[Path],
    source_infos: dict[Path, SourceMediaInfo],
    requested_codec: str,
    crf: int,
    preset: str,
    requested_engine: str,
    requested_gpu_encoder: str,
    requested_jobs: int | None,
) -> ExecutionPlan:
    cpu_count = os.cpu_count() or 4
    available_encoders = list_available_encoders(ffmpeg_path)
    target_codecs = {resolve_output_codec(requested_codec, source_infos[source], source) for source in sources}
    if requested_codec == "input" and requested_gpu_encoder not in {"auto", "nvenc", "qsv", "amf"}:
        raise ValueError(
            "When --codec input is used, --gpu-encoder must be auto or a backend alias "
            "(nvenc, qsv, amf)."
        )

    explicit_gpu_encoders = {
        codec: resolve_requested_gpu_encoder(codec, requested_gpu_encoder)
        for codec in target_codecs
    }
    gpu_encoders = {
        codec: auto_gpu_encoder(
            ffmpeg_path,
            codec,
            crf,
            preset,
            available_encoders,
            requested_gpu_encoder=explicit_gpu_encoders[codec],
        )
        for codec in target_codecs
    }

    if len(sources) == 1 and requested_engine == "auto" and requested_gpu_encoder == "auto":
        jobs = requested_jobs or 1
        return ExecutionPlan(
            engine="cpu",
            encoder_names={},
            jobs=max(1, jobs),
            worker_threads=max(1, cpu_count // max(1, jobs)),
            reason="Single-file input defaults to CPU for maximum compatibility.",
        )

    if requested_engine == "gpu":
        missing_codecs = [codec for codec, encoder in gpu_encoders.items() if not encoder]
        if missing_codecs:
            if requested_gpu_encoder != "auto":
                raise ValueError(
                    "GPU mode was requested, but the requested GPU backend/encoder was not available "
                    f"for: {', '.join(sorted(codec.upper() for codec in missing_codecs))}."
                )
            raise ValueError(
                "GPU mode was requested, but no compatible runtime-usable hardware encoder was found "
                f"for: {', '.join(sorted(codec.upper() for codec in missing_codecs))}."
            )
        jobs = requested_jobs or default_gpu_jobs(len(sources), cpu_count)
        jobs = max(1, min(len(sources), jobs))
        encoder_summary = ", ".join(
            f"{codec.upper()} -> {gpu_encoders[codec]}" for codec in sorted(gpu_encoders)
        )
        return ExecutionPlan(
            engine="gpu",
            encoder_names={codec: encoder for codec, encoder in gpu_encoders.items() if encoder},
            jobs=jobs,
            worker_threads=max(1, min(4, cpu_count // jobs)),
            reason=f"Using hardware encoders {encoder_summary}.",
        )

    if requested_engine == "auto" and all(gpu_encoders.values()):
        jobs = requested_jobs or default_gpu_jobs(len(sources), cpu_count)
        jobs = max(1, min(len(sources), jobs))
        encoder_summary = ", ".join(
            f"{codec.upper()} -> {gpu_encoders[codec]}" for codec in sorted(gpu_encoders)
        )
        return ExecutionPlan(
            engine="gpu",
            encoder_names={codec: encoder for codec, encoder in gpu_encoders.items() if encoder},
            jobs=jobs,
            worker_threads=max(1, min(4, cpu_count // jobs)),
            reason=f"Auto-selected hardware encoders {encoder_summary} for batched conversion.",
        )

    if requested_gpu_encoder != "auto":
        raise ValueError(
            "Requested GPU backend/encoder was not available or failed runtime validation for all "
            "required output codecs."
        )

    jobs = requested_jobs or default_cpu_jobs(len(sources), cpu_count)
    jobs = max(1, min(len(sources), jobs))
    return ExecutionPlan(
        engine="cpu",
        encoder_names={},
        jobs=jobs,
        worker_threads=max(1, cpu_count // jobs),
        reason="Using parallel CPU workers.",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert one video file or all videos under a directory tree to resized output in a "
            "separate folder, leaving the input files untouched. Directory inputs are processed in "
            "parallel and can auto-select a hardware encoder when one is available."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input video file or input directory to scan recursively.",
    )
    parser.add_argument(
        "--codec",
        default=DEFAULT_CODEC,
        choices=["input", "h265", "h264"],
        help="Output video codec. Default: input (preserve each source video's codec).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Exact output file path for single-file input only.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Destination root directory. Defaults to a sibling output folder.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output files that already exist.",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=DEFAULT_CRF,
        help=f"CRF or quality target. Lower means higher quality and larger files. Default: {DEFAULT_CRF}",
    )
    parser.add_argument(
        "--preset",
        default=DEFAULT_PRESET,
        choices=CPU_PRESETS,
        help=(
            "Encoder preset. Slower usually gives better compression at the same quality. "
            f"Default: {DEFAULT_PRESET}"
        ),
    )
    parser.add_argument(
        "--engine",
        default=DEFAULT_ENGINE,
        choices=["auto", "cpu", "gpu"],
        help="Execution engine. auto prefers a usable GPU encoder for batch runs and falls back to CPU.",
    )
    parser.add_argument(
        "--gpu-encoder",
        default="auto",
        choices=GPU_ENCODER_CHOICES,
        help=(
            "Preferred GPU backend when --engine is gpu or auto. "
            "Use nvenc/qsv/amf to force a vendor backend, or a concrete ffmpeg encoder name such as "
            "hevc_nvenc. Default: auto"
        ),
    )
    parser.add_argument(
        "--container",
        default=DEFAULT_CONTAINER,
        choices=["mkv", "input"],
        help="Output container: mkv writes .mkv, input keeps the original file extension. Default: mkv",
    )
    parser.add_argument(
        "--match-input-format",
        action="store_const",
        const="input",
        dest="container",
        help="Shortcut for --container input.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH,
        help=f"Output width in pixels. Default: {DEFAULT_WIDTH}",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
        help=f"Output height in pixels. Default: {DEFAULT_HEIGHT}",
    )
    parser.add_argument(
        "--preserve-resolution",
        action="store_true",
        help=(
            "Preserve each source file's original resolution, FPS, and container. "
            "This bypasses the 1080p30 scale/pad/fps filters."
        ),
    )
    parser.add_argument(
        "--preserve-fps",
        action="store_true",
        help="Keep each source file's original FPS while still applying any requested resize.",
    )
    parser.add_argument(
        "--preserve-directory",
        action="store_true",
        help="Preserve the input directory structure under the output directory.",
    )
    parser.add_argument(
        "--preserve-filename",
        action="store_true",
        help="Keep the original source filename for each output file.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        help=(
            "Maximum number of ffmpeg processes to run in parallel. In CPU mode, each job also gets "
            "a share of CPU threads. In GPU mode, this is the number of simultaneous GPU encode sessions."
        ),
    )
    return parser.parse_args()


def validate_args(input_path: Path, args: argparse.Namespace) -> None:
    if not input_path.exists():
        raise ValueError(f"Input path does not exist: {input_path}")

    if args.output and input_path.is_dir():
        raise ValueError("--output can only be used when the input path is a single file.")

    if args.output and args.output_dir:
        raise ValueError("Use either --output or --output-dir, not both.")

    if args.jobs is not None and args.jobs < 1:
        raise ValueError("--jobs must be at least 1.")

    if args.width < 1 or args.height < 1:
        raise ValueError("--width and --height must both be at least 1.")

    if args.engine == "cpu" and args.gpu_encoder != "auto":
        raise ValueError("--gpu-encoder can only be used with --engine gpu or --engine auto.")

    if args.codec == "input":
        if args.gpu_encoder not in {"auto", "nvenc", "qsv", "amf"}:
            raise ValueError(
                "When --codec input is used, --gpu-encoder must be auto or a backend alias "
                "(nvenc, qsv, amf)."
            )
    else:
        resolve_requested_gpu_encoder(args.codec, args.gpu_encoder)


def resolve_output_locations(input_path: Path, args: argparse.Namespace) -> tuple[Path | None, Path]:
    explicit_output = args.output.expanduser().resolve() if args.output else None
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else default_output_dir(
            input_path,
            preserve_source_properties=args.preserve_resolution,
            preserve_fps=args.preserve_fps,
        ).resolve()
    )

    if input_path.is_dir() and output_dir == input_path:
        raise ValueError("Output directory cannot be the same as the input directory.")

    if input_path.is_dir():
        try:
            output_dir.relative_to(input_path)
        except ValueError:
            pass
        else:
            raise ValueError("Output directory cannot be inside the input directory for recursive conversion.")

    if explicit_output and explicit_output == input_path:
        raise ValueError("Output path must be different from the input file.")

    if (
        args.preserve_resolution
        and explicit_output
        and input_path.is_file()
        and explicit_output.suffix.lower() != input_path.suffix.lower()
    ):
        raise ValueError("--preserve-resolution requires --output to keep the same file extension as the input.")

    return explicit_output, output_dir


def build_jobs(
    sources: list[Path],
    input_path: Path,
    output_dir: Path,
    explicit_output: Path | None,
    requested_codec: str,
    container: str,
    width: int,
    height: int,
    overwrite: bool,
    source_infos: dict[Path, SourceMediaInfo],
    preserve_source_properties: bool,
    preserve_fps: bool,
    preserve_directory: bool,
    preserve_filename: bool,
) -> tuple[list[JobSpec], int]:
    jobs: list[JobSpec] = []
    skipped = 0
    seen_outputs: dict[Path, Path] = {}

    preparation_bar = tqdm(total=len(sources), desc="Prepare jobs", unit="file", dynamic_ncols=True, leave=False)
    try:
        for index, source_path in enumerate(sources, start=1):
            source_info = source_infos[source_path]
            if preserve_source_properties and (source_info.width is None or source_info.height is None):
                raise ValueError(f"Could not determine source resolution for: {source_path}")

            output_codec = resolve_output_codec(requested_codec, source_info, source_path)
            output_path = explicit_output or build_output_path(
                source_path,
                input_path,
                output_dir,
                output_codec,
                container,
                width,
                height,
                source_info,
                preserve_source_properties,
                preserve_fps,
                preserve_directory,
                preserve_filename,
            )
            if output_path in seen_outputs:
                raise ValueError(
                    f"Output filename collision detected between {seen_outputs[output_path]} and {source_path}. "
                    "Use --preserve-directory, disable --preserve-filename, or choose a different output directory."
                )
            seen_outputs[output_path] = source_path
            if output_path.exists() and not overwrite:
                skipped += 1
                write_message(f"[{index}/{len(sources)}] Skipping existing file: {output_path}")
                preparation_bar.update(1)
                continue
            jobs.append(
                JobSpec(
                    index=index,
                    total=len(sources),
                    source_path=source_path,
                    output_path=output_path,
                    source_info=source_info,
                    output_codec=output_codec,
                )
            )
            preparation_bar.update(1)
    finally:
        preparation_bar.close()

    return jobs, skipped


def run_jobs_serial(
    ffmpeg_path: str,
    jobs: list[JobSpec],
    overwrite: bool,
    crf: int,
    preset: str,
    plan: ExecutionPlan,
    width: int,
    height: int,
    preserve_source_properties: bool,
    preserve_fps: bool,
) -> tuple[int, int]:
    converted = 0
    failed = 0
    batch_bar = tqdm(total=len(jobs), desc="Files", unit="file", dynamic_ncols=True)

    try:
        for job in jobs:
            job.output_path.parent.mkdir(parents=True, exist_ok=True)
            write_message(f"[{job.index}/{job.total}] Converting: {job.source_path}")
            write_message(f"[{job.index}/{job.total}] Output    : {job.output_path}")
            try:
                transcode_with_progress(
                    ffmpeg_path=ffmpeg_path,
                    job=job,
                    overwrite=overwrite,
                    crf=crf,
                    preset=preset,
                    plan=plan,
                    width=width,
                    height=height,
                    preserve_source_properties=preserve_source_properties,
                    preserve_fps=preserve_fps,
                )
            except Exception as error:
                failed += 1
                write_message(f"[{job.index}/{job.total}] Failed: {error}", error=True)
                batch_bar.update(1)
                batch_bar.set_postfix_str(f"ok={converted} failed={failed}")
                continue

            converted += 1
            batch_bar.update(1)
            batch_bar.set_postfix_str(f"ok={converted} failed={failed}")
            write_message(f"[{job.index}/{job.total}] Finished.")
    finally:
        batch_bar.close()

    return converted, failed


def run_jobs_parallel(
    ffmpeg_path: str,
    jobs: list[JobSpec],
    overwrite: bool,
    crf: int,
    preset: str,
    plan: ExecutionPlan,
    width: int,
    height: int,
    preserve_source_properties: bool,
    preserve_fps: bool,
) -> tuple[int, int]:
    converted = 0
    failed = 0
    batch_bar = tqdm(total=len(jobs), desc="Files", unit="file", dynamic_ncols=True)

    for job in jobs:
        write_message(f"[{job.index}/{job.total}] Queued     : {job.source_path}")
        write_message(f"[{job.index}/{job.total}] Output     : {job.output_path}")

    try:
        with ThreadPoolExecutor(max_workers=plan.jobs) as executor:
            futures = {
                executor.submit(
                    run_transcode_job,
                    ffmpeg_path,
                    job,
                    overwrite,
                    crf,
                    preset,
                    plan,
                    width,
                    height,
                    preserve_source_properties,
                    preserve_fps,
                ): job
                for job in jobs
            }

            for future in as_completed(futures):
                result = future.result()
                batch_bar.update(1)
                if result.success:
                    converted += 1
                    batch_bar.set_postfix_str(f"ok={converted} failed={failed} last={result.job.source_path.name}")
                    write_message(f"[{result.job.index}/{result.job.total}] Finished: {result.job.output_path}")
                else:
                    failed += 1
                    batch_bar.set_postfix_str(f"ok={converted} failed={failed} last={result.job.source_path.name}")
                    write_message(f"[{result.job.index}/{result.job.total}] Failed: {result.error}", error=True)
    finally:
        batch_bar.close()

    return converted, failed


def main() -> int:
    args = parse_args()

    try:
        ffmpeg_path = require_binary("ffmpeg")
        ffprobe_path = require_binary("ffprobe")
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1

    input_path = args.input.expanduser().resolve()

    try:
        validate_args(input_path, args)
        explicit_output, output_dir = resolve_output_locations(input_path, args)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    sources = discover_video_files(input_path)
    if not sources:
        print(f"No supported video files found under: {input_path}", file=sys.stderr)
        return 1

    write_message("Probing source metadata...")
    try:
        source_infos: dict[Path, SourceMediaInfo] = {}
        probe_bar = tqdm(total=len(sources), desc="Probe metadata", unit="file", dynamic_ncols=True, leave=False)
        try:
            for source in sources:
                source_infos[source] = probe_media_info(ffprobe_path, source)
                probe_bar.update(1)
        finally:
            probe_bar.close()
    except subprocess.CalledProcessError as error:
        print(error.stderr or error.stdout or str(error), file=sys.stderr)
        return 1

    try:
        plan = resolve_execution_plan(
            ffmpeg_path=ffmpeg_path,
            sources=sources,
            source_infos=source_infos,
            requested_codec=args.codec,
            crf=args.crf,
            preset=args.preset,
            requested_engine=args.engine,
            requested_gpu_encoder=args.gpu_encoder,
            requested_jobs=args.jobs,
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    try:
        jobs, skipped = build_jobs(
            sources=sources,
            input_path=input_path,
            output_dir=output_dir,
            explicit_output=explicit_output,
            requested_codec=args.codec,
            container=args.container,
            width=args.width,
            height=args.height,
            overwrite=args.overwrite,
            source_infos=source_infos,
            preserve_source_properties=args.preserve_resolution,
            preserve_fps=args.preserve_fps,
            preserve_directory=args.preserve_directory,
            preserve_filename=args.preserve_filename,
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    write_message(f"Input        : {input_path}")
    write_message(f"Output root  : {output_dir}")
    write_message(
        "Codec        : preserve input codec"
        if args.codec == "input"
        else f"Codec        : {args.codec.upper()}"
    )
    if args.preserve_resolution:
        write_message("Container    : input (forced by --preserve-resolution)")
        write_message(f"Target       : preserve source resolution/FPS/container, quality {args.crf}, preset {args.preset}")
    else:
        write_message(f"Container    : {args.container}")
        fps_text = "source FPS" if args.preserve_fps else "30fps"
        write_message(f"Target       : {args.width}x{args.height}, {fps_text}, quality {args.crf}, preset {args.preset}")
    write_message(f"Keep folders : {'yes' if args.preserve_directory else 'no'}")
    write_message(f"Keep names   : {'yes' if args.preserve_filename else 'no'}")
    write_message(f"Files found  : {len(sources)}")
    write_message(f"Files queued : {len(jobs)}")
    write_message(f"Files skipped: {skipped}")
    engine_detail = ", ".join(
        f"{codec.upper()} -> {encoder}" for codec, encoder in sorted(plan.encoder_names.items())
    )
    write_message(f"Engine       : {plan.engine}{f' ({engine_detail})' if engine_detail else ''}")
    write_message(f"Parallel jobs: {plan.jobs}")
    write_message(f"Threads/job  : {plan.worker_threads}")
    write_message("Jobs meaning : concurrent ffmpeg processes, not per-process threads")
    write_message(f"Strategy     : {plan.reason}")

    if not jobs:
        write_message("Nothing to do.")
        return 0

    if len(jobs) == 1 or plan.jobs == 1:
        converted, failed = run_jobs_serial(
            ffmpeg_path=ffmpeg_path,
            jobs=jobs,
            overwrite=args.overwrite,
            crf=args.crf,
            preset=args.preset,
            plan=plan,
            width=args.width,
            height=args.height,
            preserve_source_properties=args.preserve_resolution,
            preserve_fps=args.preserve_fps,
        )
    else:
        converted, failed = run_jobs_parallel(
            ffmpeg_path=ffmpeg_path,
            jobs=jobs,
            overwrite=args.overwrite,
            crf=args.crf,
            preset=args.preset,
            plan=plan,
            width=args.width,
            height=args.height,
            preserve_source_properties=args.preserve_resolution,
            preserve_fps=args.preserve_fps,
        )

    write_message(
        f"Completed. Converted: {converted}, skipped: {skipped}, failed: {failed}.",
        error=failed > 0,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
