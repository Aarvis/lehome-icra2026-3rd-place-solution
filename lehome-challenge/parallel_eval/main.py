import argparse
import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from isaaclab.app import AppLauncher

from .common import (
    RateLimiter,
    WorkerResult,
    compute_garment_success_snapshot,
    dump_json,
    load_eval_garments,
    load_json,
    resolve_policy_paths,
    sanitize_name,
    stabilize_garment_after_reset,
    summarize_metrics,
)
from .resume import (
    ResumeGarmentState,
    advance_garment_reset_rng,
    contiguous_valid_prefix,
    load_parent_worker_states,
    load_resume_parent_config,
)


if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)


_SINGLE_GPU_RENDER_KIT_ARGS = [
    "--/renderer/multiGpu/enabled=false",
    "--/renderer/multiGpu/autoEnable=false",
    "--/renderer/multiGpu/maxGpuCount=1",
]

_RECORD_CAMERA_KEY_ALIASES: dict[str, list[str]] = {
    "observation.image.top_rgb_video": ["observation.images.top_rgb", "observation.image.top_rgb"],
    "observation.image.right_rgb_video": ["observation.images.right_rgb", "observation.image.right_rgb"],
    "observation.image.left_rgb_video": ["observation.images.left_rgb", "observation.image.left_rgb"],
}

_PPO_REQUIRED_CHUNK_KEYS = (
    "A_final",
    "base_action",
    "delta_action",
    "delta_mean",
    "delta_std",
    "old_log_prob",
    "old_value",
    "entropy",
    "correction_scale",
    "value_coef",
    "entropy_coef",
    "delta_coef",
    "policy_latent",
)

_PPO_OPTIONAL_CHUNK_KEYS = (
    "scaled_delta_action",
    "delta_l2",
)


@dataclass(frozen=True)
class WorkerSpec:
    worker_id: int
    garment_name: str
    resume_start_episode: int = 0
    resume_parent_metrics_path: str = ""
    seed: int | None = None


def _parse_worker_seeds(worker_seeds_csv: str | None) -> list[int] | None:
    if worker_seeds_csv is None:
        return None
    seeds: list[int] = []
    for raw_token in str(worker_seeds_csv).split(","):
        token = raw_token.strip()
        if not token:
            continue
        try:
            seeds.append(int(token))
        except ValueError as exc:
            raise ValueError(f"Invalid worker seed {token!r}; expected comma-separated integers.") from exc
    if not seeds:
        raise ValueError("--worker_seeds was provided but contained no valid seeds.")
    return seeds


def _normalize_recording_flags(args: argparse.Namespace) -> None:
    if not bool(getattr(args, "record_for_ppo_rollout", False)):
        return
    args.record_episodes = True
    args.record_all_episodes = True
    args.record_inbuilt_step_rewards = True
    args.record_policy_latent = True


def _jsonable_policy_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return float(value.reshape(()))
        return value.astype(np.float32, copy=False).tolist() if np.issubdtype(value.dtype, np.floating) else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable_policy_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable_policy_value(v) for k, v in value.items()}
    return value


def _add_ppo_rollout_fields(chunk_record: dict[str, Any], chunk_info: dict[str, Any]) -> None:
    missing = [key for key in _PPO_REQUIRED_CHUNK_KEYS if key not in chunk_info]
    if missing:
        raise RuntimeError(
            "--record_for_ppo_rollout requires PPO metadata from the policy response. "
            f"Missing keys: {missing}. Available keys: {sorted(chunk_info.keys())}"
        )

    for key in (*_PPO_REQUIRED_CHUNK_KEYS, *_PPO_OPTIONAL_CHUNK_KEYS):
        if key in chunk_info:
            chunk_record[f"ppo.{key}"] = _jsonable_policy_value(chunk_info[key])
    # Convenience aliases used by PPO dataset loaders.
    chunk_record["ppo.executed_action"] = _jsonable_policy_value(chunk_info["actions"])
    chunk_record["ppo.final_action"] = _jsonable_policy_value(chunk_info["A_final"])


def _to_success_bool(success_value: Any) -> bool:
    if isinstance(success_value, torch.Tensor):
        if success_value.numel() == 0:
            return False
        return bool(success_value.reshape(-1)[0].item())
    if isinstance(success_value, np.ndarray):
        if success_value.size == 0:
            return False
        return bool(success_value.reshape(-1)[0])
    return bool(success_value)


def _to_reward_float(reward_value: Any) -> float:
    if isinstance(reward_value, torch.Tensor):
        if reward_value.numel() == 0:
            return 0.0
        return float(reward_value.reshape(-1)[0].item())
    if isinstance(reward_value, np.ndarray):
        if reward_value.size == 0:
            return 0.0
        return float(reward_value.reshape(-1)[0])
    return float(reward_value)


def _merge_kit_args(
    existing_kit_args: str | None,
    force_single_gpu_render: bool,
) -> str:
    tokens = [token for token in str(existing_kit_args or "").split() if token]
    if force_single_gpu_render:
        for token in _SINGLE_GPU_RENDER_KIT_ARGS:
            if token not in tokens:
                tokens.append(token)
    return " ".join(tokens)


def _convert_ee_pose_to_joints(
    ee_pose_action: torch.Tensor,
    current_joints: torch.Tensor,
    solver: Any,
    is_bimanual: bool,
    state_unit: str = "rad",
    device: str = "cpu",
) -> torch.Tensor:
    from lehome.utils import compute_joints_from_ee_pose

    ee_pose_np = ee_pose_action.detach().cpu().numpy()
    current_joints_np = current_joints.detach().cpu().numpy()

    if is_bimanual:
        left_joints = compute_joints_from_ee_pose(
            solver, current_joints_np[:6], ee_pose_np[:8], state_unit, orientation_weight=0.01
        )
        right_joints = compute_joints_from_ee_pose(
            solver,
            current_joints_np[6:12],
            ee_pose_np[8:16],
            state_unit,
            orientation_weight=0.01,
        )
        if left_joints is None:
            left_joints = current_joints_np[:6]
        if right_joints is None:
            right_joints = current_joints_np[6:12]
        joint_angles = np.concatenate([left_joints, right_joints], axis=0)
    else:
        joint_angles = compute_joints_from_ee_pose(
            solver, current_joints_np, ee_pose_np, state_unit, orientation_weight=0.01
        )
        if joint_angles is None:
            joint_angles = current_joints_np

    return torch.from_numpy(joint_angles).float().to(device)


def _extract_rgb_frame(observation: dict[str, Any], aliases: list[str]) -> np.ndarray:
    """Extract an RGB frame from observation, handling common shape variants."""
    value: Any | None = None
    for key in aliases:
        if key in observation:
            value = observation[key]
            break
    if value is None:
        raise KeyError(f"Missing observation image key aliases: {aliases}")

    frame = np.asarray(value)
    while frame.ndim > 3 and frame.shape[0] == 1:
        frame = frame[0]
    if frame.ndim == 3 and frame.shape[0] == 3 and frame.shape[-1] != 3:
        frame = np.transpose(frame, (1, 2, 0))
    if frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError(f"Unexpected image shape for aliases {aliases}: {frame.shape}")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame


def _save_rgb_png(cv2_mod: Any, image_rgb: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2_mod.cvtColor(image_rgb, cv2_mod.COLOR_RGB2BGR)
    ok = cv2_mod.imwrite(str(path), image_bgr)
    if not ok:
        raise RuntimeError(f"Failed to write frame: {path}")


def _stitch_png_sequence_to_mp4(cv2_mod: Any, frame_paths: list[Path], out_path: Path, fps: int) -> None:
    if not frame_paths:
        raise ValueError(f"No frames to encode for {out_path}")
    first = cv2_mod.imread(str(frame_paths[0]), cv2_mod.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Failed to read first frame: {frame_paths[0]}")
    height, width = first.shape[:2]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2_mod.VideoWriter(
        str(out_path),
        cv2_mod.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (int(width), int(height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {out_path}")

    try:
        for frame_path in frame_paths:
            frame_bgr = cv2_mod.imread(str(frame_path), cv2_mod.IMREAD_COLOR)
            if frame_bgr is None:
                raise RuntimeError(f"Failed to read frame for video: {frame_path}")
            if frame_bgr.shape[0] != height or frame_bgr.shape[1] != width:
                frame_bgr = cv2_mod.resize(frame_bgr, (int(width), int(height)))
            writer.write(frame_bgr)
    finally:
        writer.release()


def _camera_raw_dir_name(camera_field: str) -> str:
    """Map exported video field name to a stable per-camera raw frame folder."""
    name = str(camera_field)
    if name.startswith("observation.image."):
        name = name[len("observation.image.") :]
    if name.endswith("_video"):
        name = name[: -len("_video")]
    return name or "camera"


def _condition_sort_key(condition_key: str) -> tuple[int, str]:
    tail = str(condition_key).rsplit("_", 1)[-1]
    if tail.isdigit():
        return int(tail), str(condition_key)
    return sys.maxsize, str(condition_key)


def _iter_ordered_success_conditions(success_result: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    details = success_result.get("details", {})
    if not isinstance(details, dict):
        return []
    return sorted(details.items(), key=lambda item: _condition_sort_key(item[0]))


def _flatten_success_snapshot(success_result: dict[str, Any], prefix: str = "success_eval.") -> dict[str, Any]:
    row: dict[str, Any] = {
        f"{prefix}final_cond": bool(success_result.get("success", False)),
    }
    for idx, (_, condition_info) in enumerate(_iter_ordered_success_conditions(success_result), start=1):
        row[f"{prefix}cond{idx}"] = bool(condition_info.get("passed", False))
    return row


def _build_success_conditions_meta(success_result: dict[str, Any]) -> dict[str, Any]:
    thresholds = success_result.get("thresholds", [])
    check_point_indices = success_result.get("check_point_indices", [])
    conditions: list[dict[str, Any]] = []
    for idx, (source_key, condition_info) in enumerate(_iter_ordered_success_conditions(success_result), start=1):
        condition_key = f"cond{idx}"
        conditions.append(
            {
                "key": condition_key,
                "source_key": str(source_key),
                "description": str(condition_info.get("description", "")),
                "threshold": float(condition_info.get("threshold", 0.0)),
                "operator": str(condition_info.get("operator", "")),
                "points": [int(point) for point in condition_info.get("points", [])],
            }
        )
    return {
        "garment_type": str(success_result.get("garment_type", "unknown")),
        "num_conditions": len(conditions),
        "thresholds": [float(threshold) for threshold in thresholds],
        "check_point_indices": [int(index) for index in check_point_indices],
        "condition_keys": [condition["key"] for condition in conditions],
        "conditions": conditions,
    }


def _compact_success_snapshot(success_result: dict[str, Any]) -> dict[str, Any]:
    snapshot = {
        "final_cond": bool(success_result.get("success", False)),
    }
    for idx, (_, condition_info) in enumerate(_iter_ordered_success_conditions(success_result), start=1):
        snapshot[f"cond{idx}"] = bool(condition_info.get("passed", False))
    return snapshot


def _init_episode_time_analytics() -> dict[str, Any]:
    return {
        "episode_total_ms": 0.0,
        "reset_ms": 0.0,
        "stabilize_ms": 0.0,
        "initial_observation_ms": 0.0,
        "rate_limiter_sleep_ms": 0.0,
        "policy_select_action_ms": 0.0,
        "policy_cached_action_ms": 0.0,
        "policy_new_chunk_ms": 0.0,
        "consume_chunk_info_ms": 0.0,
        "recording_ms": 0.0,
        "env_step_ms": 0.0,
        "observation_fetch_ms": 0.0,
        "num_policy_calls": 0,
        "num_cached_actions": 0,
        "num_chunks": 0,
        "num_env_steps": 0,
        "chunks": [],
    }


def _start_chunk_time_analytics(
    *,
    chunk_index: int,
    episode_index: int,
    frame_index: int,
    chunk_info: dict[str, Any],
    policy_select_action_ms: float,
) -> dict[str, Any]:
    chunk_time = {
        "chunk_index": int(chunk_index),
        "episode_index": int(episode_index),
        "start_frame_index": int(frame_index),
        "end_frame_index": None,
        "chunk_horizon": int(np.asarray(chunk_info.get("actions")).shape[0]),
        "steps_executed": 0,
        "policy_select_action_ms": float(policy_select_action_ms),
        "cached_action_ms": 0.0,
        "recording_ms": 0.0,
        "env_step_ms": 0.0,
        "observation_fetch_ms": 0.0,
        "chunk_wall_ms": 0.0,
        "finalized_reason": "",
        "_started_at": time.perf_counter(),
    }
    timing_payload = chunk_info.get("time_analytics")
    if isinstance(timing_payload, dict):
        chunk_time["policy_time_analytics"] = timing_payload
    return chunk_time


def _finalize_chunk_time_analytics(
    *,
    chunk_time: dict[str, Any] | None,
    frame_index: int,
    reason: str,
) -> dict[str, Any] | None:
    if chunk_time is None:
        return None
    started_at = float(chunk_time.pop("_started_at", time.perf_counter()))
    chunk_time["end_frame_index"] = int(frame_index)
    chunk_time["finalized_reason"] = str(reason)
    chunk_time["chunk_wall_ms"] = float((time.perf_counter() - started_at) * 1000.0)
    return chunk_time


def _emit_chunk_time_analytics(worker_id: int, garment_name: str, chunk_time: dict[str, Any]) -> None:
    print(
        json.dumps(
            {
                "event": "chunk_timing",
                "worker_id": int(worker_id),
                "garment_name": str(garment_name),
                **chunk_time,
            }
        )
    )


def _emit_episode_time_analytics(
    worker_id: int,
    garment_name: str,
    episode_index: int,
    timing: dict[str, Any],
) -> None:
    print(
        json.dumps(
            {
                "event": "episode_timing",
                "worker_id": int(worker_id),
                "garment_name": str(garment_name),
                "episode_index": int(episode_index),
                **timing,
            }
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone parallel evaluator. Master spawns one worker per garment "
            "and merges metrics at the end."
        )
    )

    parser.add_argument("--mode", type=str, default="master", choices=["master", "worker"])

    # Core eval args
    parser.add_argument("--task", type=str, default="LeHome-BiSO101-Direct-Garment-v2")
    parser.add_argument("--max_steps", type=int, default=600)
    parser.add_argument("--num_episodes", type=int, default=5)
    parser.add_argument(
        "--resume_run_dir",
        type=str,
        default=None,
        help=(
            "Resume from a previous parallel_eval run directory. In resume mode, "
            "--num_episodes is the final per-garment target, not an additional count. "
            "Only a contiguous prefix of valid parent metrics is retained."
        ),
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=None,
        help=(
            "Maximum number of concurrent worker processes. "
            "If not set, all garments are launched concurrently."
        ),
    )
    parser.add_argument(
        "--worker_timeout_sec",
        type=int,
        default=None,
        help=(
            "Per-worker hard timeout in seconds. If exceeded, worker is terminated "
            "and counted as failed. If omitted, a conservative timeout is auto-derived."
        ),
    )
    parser.add_argument(
        "--ramp_up_episode_gate",
        type=int,
        default=1,
        help=(
            "Safe ramp-up gate. A new worker is launched only after the previously "
            "launched worker has started at least this many episodes. Use 0 to disable."
        ),
    )
    parser.add_argument("--step_hz", type=int, default=30)
    parser.add_argument(
        "--garment_type",
        type=str,
        default="top_long",
        choices=["top_long", "top_short", "pant_long", "pant_short", "custom"],
    )
    parser.add_argument(
        "--garments_csv",
        type=str,
        default=None,
        help=(
            "Optional comma-separated garment names override. When set, this list is used "
            "instead of loading garments from --garment_type."
        ),
    )
    parser.add_argument(
        "--allow_duplicate_garments",
        action="store_true",
        help=(
            "Preserve repeated garment names from --garments_csv or the evaluation list. "
            "Each repeated entry launches a separate worker with a distinct worker_id."
        ),
    )
    parser.add_argument("--garment_version", type=str, default="Release")
    parser.add_argument(
        "--garment_cfg_base_path",
        type=str,
        default="Assets/objects/Challenge_Garment",
    )
    parser.add_argument(
        "--particle_cfg_path",
        type=str,
        default="source/lehome/lehome/tasks/bedroom/config_file/particle_garment_cfg.yaml",
    )
    parser.add_argument(
        "--task_description",
        type=str,
        default="fold the garment on the table",
    )
    parser.add_argument("--use_random_seed", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--worker_seeds",
        type=str,
        default=None,
        help=(
            "Optional comma-separated fixed seeds indexed by worker_id, e.g. '42,36,100'. "
            "Seeds are assigned round-robin by worker_id and cannot be combined with --use_random_seed."
        ),
    )
    parser.add_argument("--stabilize_steps", type=int, default=20)
    parser.add_argument(
        "--sim_device",
        type=str,
        default="cpu",
        help=(
            "Environment simulation device. parallel_eval enforces cpu simulation for stability, "
            "while worker app rendering is pinned by --device cuda:N."
        ),
    )

    # Policy args
    parser.add_argument("--policy_type", type=str, default="openpi_ws")
    parser.add_argument("--policy_path", type=str, default="ws://127.0.0.1:8000")
    parser.add_argument(
        "--policy_paths",
        type=str,
        default=None,
        help=(
            "Optional comma-separated policy endpoints/paths for one-per-worker assignment. "
            "If omitted, --policy_path is reused for all workers."
        ),
    )
    parser.add_argument(
        "--policy_base_ws_url",
        type=str,
        default=None,
        help=(
            "Base websocket URL without port, e.g. ws://policy-server-host or ws://127.0.0.1. "
            "When set with --policy_start_port, endpoints are generated as "
            "<base>:<start_port + i * policy_port_step>. Use --policy_server_count "
            "to limit the generated endpoint pool and reuse it round-robin across workers."
        ),
    )
    parser.add_argument(
        "--policy_start_port",
        type=int,
        default=None,
        help="Starting websocket port used with --policy_base_ws_url.",
    )
    parser.add_argument(
        "--policy_port_step",
        type=int,
        default=1,
        help="Port increment between worker endpoints when using --policy_base_ws_url.",
    )
    parser.add_argument(
        "--policy_server_count",
        type=int,
        default=None,
        help=(
            "Number of websocket server endpoints to generate when using "
            "--policy_base_ws_url and --policy_start_port. If omitted, defaults "
            "to max_workers. Workers are always assigned endpoints round-robin."
        ),
    )
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument(
        "--gpu_ids",
        type=str,
        default=None,
        help=(
            "Optional comma-separated physical GPU ids eligible for workers, e.g. '0,1,3'. "
            "By default all detected GPUs are used."
        ),
    )
    parser.add_argument(
        "--force_single_gpu_render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Force per-worker Kit renderer settings to single-GPU mode "
            "(disable renderer.multiGpu.*) to reduce MGPU barrier timeouts."
        ),
    )
    parser.add_argument("--use_ee_pose", action="store_true", default=False)
    parser.add_argument("--ee_urdf_path", type=str, default="Assets/robots/so101_new_calib.urdf")

    # Output args
    parser.add_argument("--output_root", type=str, default="outputs/parallel_eval")
    parser.add_argument(
        "--record_episodes",
        action="store_true",
        default=False,
        help=(
            "Optional recording mode. Save per-frame JSON rows for each successful episode. "
            "Use --record_video to additionally save stitched top/right/left camera videos."
        ),
    )
    parser.add_argument(
        "--record_video",
        action="store_true",
        default=False,
        help=(
            "When recording episodes, save top/right/left camera PNG frames and stitch MP4 videos."
        ),
    )
    parser.add_argument(
        "--record_all_episodes",
        action="store_true",
        default=False,
        help="Record failed episodes too. By default only successful episodes are recorded.",
    )
    parser.add_argument(
        "--record_fps",
        type=int,
        default=30,
        help="Video FPS used when stitching per-frame images into MP4 videos with --record_video.",
    )
    parser.add_argument(
        "--record_output_root",
        type=str,
        default=None,
        help=(
            "Optional output directory for episode recordings. "
            "Defaults to <run_dir>/recorded_episodes."
        ),
    )
    parser.add_argument(
        "--record_garmet_type",
        type=str,
        default="four_types_merged",
        help="Value used for the exported JSON field 'garmet_type'.",
    )
    parser.add_argument(
        "--record_export_garment_name",
        type=str,
        default="chunk-000__file-000",
        help="Value used for the exported JSON field 'garment_name'.",
    )
    parser.add_argument(
        "--record_keep_frame_images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Keep per-frame camera PNGs on disk after stitching videos when --record_video is enabled. "
            "Disable with --no-record_keep_frame_images."
        ),
    )
    parser.add_argument(
        "--record_inbuilt_step_rewards",
        action="store_true",
        default=False,
        help=(
            "When recording, recompute the environment's inbuilt reward every step and "
            "save it into each recorded frame row."
        ),
    )
    parser.add_argument(
        "--record_policy_latent",
        action="store_true",
        default=False,
        help=(
            "When recording with an OpenPI websocket server that returns policy_latent, "
            "save an additional chunk-level episode JSON alongside the per-frame episode JSON."
        ),
    )
    parser.add_argument(
        "--record_for_ppo_rollout",
        action="store_true",
        default=False,
        help=(
            "Record PPO rollout chunks. Implies --record_episodes, --record_all_episodes, "
            "--record_inbuilt_step_rewards, and --record_policy_latent, and requires the "
            "policy response to include PPO actor/value metadata."
        ),
    )
    parser.add_argument(
        "--time-analytics",
        action="store_true",
        default=False,
        help=(
            "Record per-episode and per-policy-chunk timing breakdowns for policy inference, "
            "simulation, recording, and observation fetch."
        ),
    )

    # Worker-internal args (set by master)
    parser.add_argument("--garment_name", type=str, default=None)
    parser.add_argument("--worker_id", type=int, default=-1)
    parser.add_argument("--worker_metrics_path", type=str, default=None)
    parser.add_argument("--worker_progress_path", type=str, default=None)
    parser.add_argument("--worker_policy_path", type=str, default=None)
    parser.add_argument("--worker_record_dir", type=str, default=None)
    parser.add_argument("--resume_start_episode", type=int, default=0)
    parser.add_argument("--resume_parent_metrics_path", type=str, default=None)
    parser.add_argument("--resume_parent_run_dir", type=str, default=None)

    AppLauncher.add_app_launcher_args(parser)
    return parser


def _build_policy(args: argparse.Namespace):
    from scripts.eval_policy import PolicyRegistry

    if not PolicyRegistry.is_registered(args.policy_type):
        available = ", ".join(PolicyRegistry.list_policies())
        raise ValueError(
            f"Policy type '{args.policy_type}' not found in registry. Available: {available}"
        )

    requested_device = str(getattr(args, "device", "cpu"))
    policy_device = (
        requested_device
        if requested_device.startswith("cuda")
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    policy_kwargs: dict[str, Any] = {
        "device": policy_device,
        "task_description": args.task_description,
        "time_analytics": bool(getattr(args, "time_analytics", False)),
    }

    policy_path = args.worker_policy_path or args.policy_path
    if args.policy_type == "lerobot":
        if not policy_path:
            raise ValueError("--policy_path is required for lerobot policy type.")
        if not args.dataset_root:
            raise ValueError("--dataset_root is required for lerobot policy type.")
        policy_kwargs = {
            "policy_path": policy_path,
            "dataset_root": args.dataset_root,
            "task_description": args.task_description,
            "device": policy_device,
            "time_analytics": bool(getattr(args, "time_analytics", False)),
        }
    else:
        if policy_path:
            policy_kwargs["model_path"] = policy_path

    return PolicyRegistry.create(args.policy_type, **policy_kwargs)


def _advance_garment_reset_rng(env: Any, skipped_episodes: int) -> None:
    """Advance the deterministic garment RNG past prior episode resets."""
    if skipped_episodes <= 0:
        return
    rng = getattr(env, "garment_rng", None)
    if rng is None or not hasattr(rng, "uniform"):
        raise RuntimeError(
            "Cannot resume deterministic cloth configurations: environment garment_rng "
            "is unavailable."
        )

    advance_garment_reset_rng(rng, skipped_episodes)


def run_worker(args: argparse.Namespace) -> int:
    if not args.garment_name:
        raise ValueError("Worker mode requires --garment_name.")
    if not args.worker_metrics_path:
        raise ValueError("Worker mode requires --worker_metrics_path.")
    if not getattr(args, "headless", False):
        raise ValueError("parallel_eval supports --headless only.")
    if str(args.sim_device).lower() != "cpu":
        print(
            f"[parallel_eval] Worker forcing sim_device to cpu "
            f"(received '{args.sim_device}')."
        )
    args.sim_device = "cpu"

    if getattr(args, "headless", False):
        os.environ["LEHOME_DISABLE_KEYBOARD"] = "1"

    app_launcher = AppLauncher(vars(args))
    simulation_app = app_launcher.app
    progress_path = Path(args.worker_progress_path) if args.worker_progress_path else None
    metrics_path = Path(args.worker_metrics_path)
    resume_start_episode = max(0, int(getattr(args, "resume_start_episode", 0)))
    parent_metrics: list[dict[str, Any]] = []
    if args.resume_parent_metrics_path:
        parent_payload = load_json(Path(args.resume_parent_metrics_path))
        parent_metrics = contiguous_valid_prefix(
            list(parent_payload.get("metrics", [])),
            target_episodes=args.num_episodes,
        )
        if len(parent_metrics) != resume_start_episode:
            raise ValueError(
                "Resume parent prefix changed between master and worker launch: "
                f"expected {resume_start_episode}, found {len(parent_metrics)}."
            )

    worker_payload: dict[str, Any] = {
        "worker_id": args.worker_id,
        "garment_name": args.garment_name,
        "policy_path": args.worker_policy_path or args.policy_path,
        "use_random_seed": bool(args.use_random_seed),
        "seed": int(args.seed),
        "time_analytics": bool(getattr(args, "time_analytics", False)),
        "record_for_ppo_rollout": bool(getattr(args, "record_for_ppo_rollout", False)),
        "status": "running",
        "metrics": list(parent_metrics),
        "continuation_metrics": [],
        "episodes_started": 0,
        "resume_start_episode": resume_start_episode,
        "resume_parent_run_dir": args.resume_parent_run_dir,
        "resume_parent_metrics_path": args.resume_parent_metrics_path,
        "target_num_episodes": int(args.num_episodes),
        "recorded_episode_jsons": [],
        "recorded_chunk_episode_jsons": [],
        "error": None,
        "started_at": time.time(),
        "finished_at": None,
    }

    def _write_progress(
        state: str,
        episodes_done: int,
        episodes_started: int,
        last_episode: int,
        error: str | None,
    ) -> None:
        if progress_path is None:
            return
        dump_json(
            progress_path,
            {
                "worker_id": args.worker_id,
                "garment_name": args.garment_name,
                "state": state,
                "episodes_done": int(episodes_done),
                "episodes_started": int(episodes_started),
                "last_episode": int(last_episode),
                "error": error,
                "updated_at": time.time(),
            },
        )

    _write_progress(
        state="starting",
        episodes_done=len(parent_metrics),
        episodes_started=0,
        last_episode=(resume_start_episode - 1),
        error=None,
    )

    def _checkpoint_worker_payload(
        *,
        metrics: list[dict[str, Any]],
        continuation_metrics: list[dict[str, Any]],
        status: str,
        error: str | None = None,
    ) -> None:
        worker_payload["metrics"] = list(metrics)
        worker_payload["continuation_metrics"] = list(continuation_metrics)
        worker_payload["status"] = status
        worker_payload["error"] = error
        worker_payload["episodes_started"] = int(episodes_started)
        worker_payload["recorded_episode_jsons"] = list(recorded_episode_jsons)
        worker_payload["recorded_chunk_episode_jsons"] = list(recorded_chunk_episode_jsons)
        worker_payload["updated_at"] = time.time()
        dump_json(metrics_path, worker_payload)

    recording_enabled = bool(getattr(args, "record_episodes", False))
    record_video_enabled = bool(recording_enabled and getattr(args, "record_video", False))
    record_for_ppo_rollout = bool(getattr(args, "record_for_ppo_rollout", False))
    if bool(getattr(args, "record_inbuilt_step_rewards", False)) and not recording_enabled:
        raise ValueError("--record_inbuilt_step_rewards requires --record_episodes.")
    if bool(getattr(args, "record_policy_latent", False)) and not recording_enabled:
        raise ValueError("--record_policy_latent requires --record_episodes.")
    if record_for_ppo_rollout and args.policy_type not in {"openpi", "openpi_ws"}:
        raise ValueError("--record_for_ppo_rollout currently requires --policy_type openpi or openpi_ws.")
    recorded_episode_jsons: list[str] = []
    recorded_chunk_episode_jsons: list[str] = []
    record_step_rewards = bool(
        getattr(args, "record_inbuilt_step_rewards", False)
        or getattr(args, "record_policy_latent", False)
        or record_for_ppo_rollout
    )
    record_output_root: Path | None = None
    cv2_mod: Any | None = None
    if recording_enabled:
        if record_video_enabled and int(getattr(args, "record_fps", 30)) <= 0:
            raise ValueError("--record_fps must be > 0 when --record_episodes is enabled.")
        if record_video_enabled:
            try:
                import cv2  # type: ignore
            except Exception as e:
                raise RuntimeError(
                    "--record_video requires OpenCV (cv2). Install opencv-python in this env."
                ) from e
            cv2_mod = cv2
        if args.worker_record_dir:
            record_output_root = Path(args.worker_record_dir)
        else:
            fallback_safe = sanitize_name(args.garment_name)
            record_output_root = (
                Path(args.output_root)
                / "recorded_episodes"
                / f"worker_{int(args.worker_id):03d}_{fallback_safe}"
            )
        record_output_root.mkdir(parents=True, exist_ok=True)

    def _episode_record_dir(ep: int, episode_success: bool | None = None) -> Path:
        assert record_output_root is not None
        episode_leaf = f"episode_{int(ep):04d}"
        if bool(getattr(args, "record_all_episodes", False)) and episode_success is not None:
            outcome_dir = "success" if bool(episode_success) else "failure"
            return record_output_root / outcome_dir / episode_leaf
        return record_output_root / episode_leaf

    def _finalize_episode_recording(
        ep: int,
        episode_success: bool,
        frame_records: list[dict[str, Any]],
        chunk_records: list[dict[str, Any]],
        frame_paths: dict[str, list[Path]],
        raw_frames_root: Path | None,
        success_conditions_meta: dict[str, Any] | None,
        final_success_snapshot: dict[str, Any] | None,
        source_error: str | None = None,
    ) -> None:
        if not recording_enabled or record_output_root is None:
            return
        should_export = bool(episode_success) or bool(getattr(args, "record_all_episodes", False))
        if not should_export:
            if raw_frames_root is not None and raw_frames_root.exists():
                shutil.rmtree(raw_frames_root, ignore_errors=True)
            return
        if not frame_records:
            if raw_frames_root is not None and raw_frames_root.exists():
                shutil.rmtree(raw_frames_root, ignore_errors=True)
            return

        episode_dir = _episode_record_dir(ep, episode_success=episode_success)
        top_video_s = ""
        right_video_s = ""
        left_video_s = ""
        if record_video_enabled:
            videos_dir = episode_dir / "videos"
            videos_dir.mkdir(parents=True, exist_ok=True)

            top_video = videos_dir / "top_rgb.mp4"
            right_video = videos_dir / "right_rgb.mp4"
            left_video = videos_dir / "left_rgb.mp4"
            try:
                assert cv2_mod is not None
                _stitch_png_sequence_to_mp4(
                    cv2_mod=cv2_mod,
                    frame_paths=frame_paths["observation.image.top_rgb_video"],
                    out_path=top_video,
                    fps=int(args.record_fps),
                )
                _stitch_png_sequence_to_mp4(
                    cv2_mod=cv2_mod,
                    frame_paths=frame_paths["observation.image.right_rgb_video"],
                    out_path=right_video,
                    fps=int(args.record_fps),
                )
                _stitch_png_sequence_to_mp4(
                    cv2_mod=cv2_mod,
                    frame_paths=frame_paths["observation.image.left_rgb_video"],
                    out_path=left_video,
                    fps=int(args.record_fps),
                )
            except Exception as encode_error:
                print(
                    f"[parallel_eval][worker {args.worker_id}] Episode {ep} record encode failed: "
                    f"{encode_error}"
                )
                return

            top_video_s = str(top_video)
            right_video_s = str(right_video)
            left_video_s = str(left_video)
            for rows in (frame_records, chunk_records):
                for row in rows:
                    row["observation.image.top_rgb_video"] = top_video_s
                    row["observation.image.right_rgb_video"] = right_video_s
                    row["observation.image.left_rgb_video"] = left_video_s

        if raw_frames_root is not None and raw_frames_root.exists():
            if bool(getattr(args, "record_keep_frame_images", True)):
                final_raw_frames_root = episode_dir / "raw_frames"
                if final_raw_frames_root.exists():
                    shutil.rmtree(final_raw_frames_root, ignore_errors=True)
                final_raw_frames_root.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(raw_frames_root), str(final_raw_frames_root))
                for camera_field, paths in frame_paths.items():
                    frame_paths[camera_field] = [
                        final_raw_frames_root / path.relative_to(raw_frames_root) for path in paths
                    ]
                for rows in (frame_records, chunk_records):
                    for row in rows:
                        for frame_field in (
                            "observation.image.top_rgb_frame",
                            "observation.image.right_rgb_frame",
                            "observation.image.left_rgb_frame",
                        ):
                            frame_path_s = row.get(frame_field, "")
                            if frame_path_s:
                                row[frame_field] = str(
                                    final_raw_frames_root
                                    / Path(frame_path_s).relative_to(raw_frames_root)
                                )
            else:
                shutil.rmtree(raw_frames_root, ignore_errors=True)

        episode_json_path = episode_dir / f"episode_{int(ep):04d}.json"
        episode_payload = {
            "worker_id": int(args.worker_id),
            "source_garment_name": args.garment_name,
            "garmet_type": str(args.record_garmet_type),
            "garment_name": str(args.record_export_garment_name),
            "prompt": str(args.task_description),
            "episode_index": int(ep),
            "success": bool(episode_success),
            "source_error": source_error,
            "num_frames": len(frame_records),
            "record_for_ppo_rollout": bool(record_for_ppo_rollout),
            "observation.image.top_rgb_video": top_video_s,
            "observation.image.right_rgb_video": right_video_s,
            "observation.image.left_rgb_video": left_video_s,
            "frames": frame_records,
        }
        if success_conditions_meta is not None:
            episode_payload["success_conditions_meta"] = success_conditions_meta
        if final_success_snapshot is not None:
            episode_payload["final_success_snapshot"] = final_success_snapshot
        dump_json(episode_json_path, episode_payload)
        recorded_episode_jsons.append(str(episode_json_path))

        if bool(getattr(args, "record_policy_latent", False)) and chunk_records:
            chunk_json_path = episode_dir / f"episode_{int(ep):04d}_chunks.json"
            chunk_payload = {
                "worker_id": int(args.worker_id),
                "source_garment_name": args.garment_name,
                "garmet_type": str(args.record_garmet_type),
                "garment_name": str(args.record_export_garment_name),
                "prompt": str(args.task_description),
                "episode_index": int(ep),
                "success": bool(episode_success),
                "source_error": source_error,
                "num_frames": len(chunk_records),
                "num_chunks": len(chunk_records),
                "action_horizon": int(chunk_records[0].get("action_horizon", 0) or 0),
                "record_for_ppo_rollout": bool(record_for_ppo_rollout),
                "observation.image.top_rgb_video": top_video_s,
                "observation.image.right_rgb_video": right_video_s,
                "observation.image.left_rgb_video": left_video_s,
                "frames": chunk_records,
            }
            if success_conditions_meta is not None:
                chunk_payload["success_conditions_meta"] = success_conditions_meta
            if final_success_snapshot is not None:
                chunk_payload["final_success_snapshot"] = final_success_snapshot
            if record_for_ppo_rollout:
                chunk_payload["ppo_required_keys"] = list(_PPO_REQUIRED_CHUNK_KEYS)
                chunk_payload["ppo_optional_keys"] = list(_PPO_OPTIONAL_CHUNK_KEYS)
                chunk_payload["ppo_action_source"] = "actions"
            dump_json(chunk_json_path, chunk_payload)
            recorded_chunk_episode_jsons.append(str(chunk_json_path))

    env = None
    policy = None
    episodes_started = 0
    metrics: list[dict[str, Any]] = list(parent_metrics)
    continuation_metrics: list[dict[str, Any]] = []
    try:
        import gymnasium as gym
        from isaaclab_tasks.utils import parse_env_cfg

        import lehome.tasks.bedroom  # noqa: F401

        policy = _build_policy(args)

        ee_solver = None
        if args.use_ee_pose:
            from lehome.utils import RobotKinematics

            ee_solver = RobotKinematics(
                str(args.ee_urdf_path),
                target_frame_name="gripper_frame_link",
                joint_names=[
                    "shoulder_pan",
                    "shoulder_lift",
                    "elbow_flex",
                    "wrist_flex",
                    "wrist_roll",
                ],
            )

        env_cfg = parse_env_cfg(args.task, device=args.sim_device)
        env_cfg.sim.use_fabric = False
        env_cfg.garment_name = args.garment_name
        env_cfg.garment_version = args.garment_version
        env_cfg.garment_cfg_base_path = args.garment_cfg_base_path
        env_cfg.particle_cfg_path = args.particle_cfg_path
        if args.use_random_seed:
            env_cfg.use_random_seed = True
        else:
            env_cfg.use_random_seed = False
            env_cfg.seed = args.seed
            if hasattr(env_cfg, "random_seed"):
                env_cfg.random_seed = args.seed
            if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "seed"):
                env_cfg.sim.seed = args.seed
        if args.use_random_seed:
            print(f"[parallel_eval][worker {args.worker_id}] Seed mode: random.")
        else:
            print(f"[parallel_eval][worker {args.worker_id}] Seed: {int(args.seed)}.")

        env = gym.make(args.task, cfg=env_cfg).unwrapped
        env.initialize_obs()
        setattr(env, "compute_reward_every_step", record_step_rewards)
        env_device = str(getattr(env, "device", "cpu"))
        if resume_start_episode > 0:
            _advance_garment_reset_rng(env, resume_start_episode)
            print(
                f"[parallel_eval][worker {args.worker_id}] Resuming {args.garment_name} "
                f"at episode {resume_start_episode}/{args.num_episodes} with seed {args.seed}."
            )

        def _compute_success_snapshot() -> dict[str, Any] | None:
            try:
                return compute_garment_success_snapshot(env)
            except Exception:
                return None

        rate_limiter = RateLimiter(args.step_hz)
        is_bimanual = "Bi" in args.task or "bi" in args.task.lower()

        record_policy_latent = bool(getattr(args, "record_policy_latent", False))
        time_analytics_enabled = bool(getattr(args, "time_analytics", False))

        _checkpoint_worker_payload(
            metrics=metrics,
            continuation_metrics=continuation_metrics,
            status="running",
        )

        for ep in range(resume_start_episode, args.num_episodes):
            episode_started_at = time.perf_counter()
            episode_return = 0.0
            episode_length = 0
            success_flag = False
            extra_steps = 0
            success_grace_end_frame: int | None = None
            success = False
            episode_started = False
            episode_error_message: str | None = None
            episode_record_rows: list[dict[str, Any]] = []
            episode_chunk_record_rows: list[dict[str, Any]] = []
            episode_record_raw_root: Path | None = None
            episode_success_conditions_meta: dict[str, Any] | None = None
            episode_final_success_snapshot: dict[str, Any] | None = None
            episode_record_frame_paths: dict[str, list[Path]] = {
                "observation.image.top_rgb_video": [],
                "observation.image.right_rgb_video": [],
                "observation.image.left_rgb_video": [],
            }
            frame_index = 0
            active_chunk_record: dict[str, Any] | None = None
            active_chunk_horizon = 0
            active_chunk_steps_taken = 0
            previous_chunk_post_horizon_reward = 0.0
            episode_time_analytics = _init_episode_time_analytics() if time_analytics_enabled else None
            active_chunk_time: dict[str, Any] | None = None
            if recording_enabled and record_video_enabled and record_output_root is not None:
                episode_record_raw_root = (
                    record_output_root / "_pending" / f"episode_{int(ep):04d}" / "raw_frames"
                )
                for camera_key in episode_record_frame_paths:
                    camera_dir = episode_record_raw_root / _camera_raw_dir_name(camera_key)
                    camera_dir.mkdir(parents=True, exist_ok=True)

            try:
                reset_started_at = time.perf_counter()
                env.reset()
                if episode_time_analytics is not None:
                    episode_time_analytics["reset_ms"] += (time.perf_counter() - reset_started_at) * 1000.0
                policy.reset()
                stabilize_started_at = time.perf_counter()
                stabilize_garment_after_reset(env, args.task, num_steps=args.stabilize_steps)
                if episode_time_analytics is not None:
                    episode_time_analytics["stabilize_ms"] += (
                        time.perf_counter() - stabilize_started_at
                    ) * 1000.0
                initial_obs_started_at = time.perf_counter()
                observation_dict = env._get_observations()
                if episode_time_analytics is not None:
                    episode_time_analytics["initial_observation_ms"] += (
                        time.perf_counter() - initial_obs_started_at
                    ) * 1000.0

                while True:
                    if not record_policy_latent and frame_index >= args.max_steps:
                        break
                    if record_policy_latent and active_chunk_record is None:
                        if (
                            success_flag
                            and success_grace_end_frame is not None
                            and frame_index >= success_grace_end_frame
                        ):
                            break
                        if not success_flag and frame_index >= args.max_steps:
                            break

                    if not episode_started:
                        episode_started = True
                        episodes_started = max(
                            episodes_started,
                            ep - resume_start_episode + 1,
                        )
                        _write_progress(
                            state="running",
                            episodes_done=len(metrics),
                            episodes_started=episodes_started,
                            last_episode=ep,
                            error=None,
                        )

                    sleep_started_at = time.perf_counter()
                    rate_limiter.sleep(env)
                    if episode_time_analytics is not None:
                        episode_time_analytics["rate_limiter_sleep_ms"] += (
                            time.perf_counter() - sleep_started_at
                        ) * 1000.0

                    select_started_at = time.perf_counter()
                    action_np = policy.select_action(observation_dict)
                    select_action_ms = (time.perf_counter() - select_started_at) * 1000.0
                    if episode_time_analytics is not None:
                        episode_time_analytics["policy_select_action_ms"] += select_action_ms
                        episode_time_analytics["num_policy_calls"] += 1

                    consume_started_at = time.perf_counter()
                    new_chunk_info = policy.consume_last_chunk_info() if hasattr(policy, "consume_last_chunk_info") else None
                    consume_chunk_info_ms = (time.perf_counter() - consume_started_at) * 1000.0
                    if episode_time_analytics is not None:
                        episode_time_analytics["consume_chunk_info_ms"] += consume_chunk_info_ms
                        if new_chunk_info is None:
                            episode_time_analytics["policy_cached_action_ms"] += select_action_ms
                            episode_time_analytics["num_cached_actions"] += 1
                            if active_chunk_time is not None:
                                active_chunk_time["cached_action_ms"] += select_action_ms
                        else:
                            episode_time_analytics["policy_new_chunk_ms"] += select_action_ms
                            episode_time_analytics["num_chunks"] += 1
                            active_chunk_time = _start_chunk_time_analytics(
                                chunk_index=int(np.asarray(new_chunk_info.get("chunk_index", 0)).reshape(-1)[0]),
                                episode_index=ep,
                                frame_index=frame_index,
                                chunk_info=new_chunk_info,
                                policy_select_action_ms=select_action_ms,
                            )
                    if record_policy_latent:
                        if active_chunk_record is None and new_chunk_info is None:
                            raise RuntimeError(
                                "--record_policy_latent requires chunk-aware policy metadata, but no chunk info was "
                                "returned for a new action chunk. Start the OpenPI server with --send-policy-latent."
                            )
                        if active_chunk_record is not None and new_chunk_info is not None:
                            raise RuntimeError("Received a new action chunk before the previous chunk was finalized.")

                    action = torch.from_numpy(np.asarray(action_np)).float().to(env_device)
                    if action.ndim == 1:
                        action = action.unsqueeze(0)

                    if args.use_ee_pose and ee_solver is not None:
                        current_joints = (
                            torch.from_numpy(observation_dict["observation.state"])
                            .float()
                            .to(env_device)
                        )
                        action = _convert_ee_pose_to_joints(
                            ee_pose_action=action.squeeze(0),
                            current_joints=current_joints,
                            solver=ee_solver,
                            is_bimanual=is_bimanual,
                            state_unit="rad",
                            device=env_device,
                        ).unsqueeze(0)

                    if recording_enabled:
                        recording_started_at = time.perf_counter()
                        try:
                            state_np = np.asarray(
                                observation_dict["observation.state"], dtype=np.float32
                            ).reshape(-1)
                            action_np_row = (
                                action.squeeze(0).detach().cpu().numpy().astype(np.float32).reshape(-1)
                            )
                            frame_record: dict[str, Any] = {
                                "garmet_type": str(args.record_garmet_type),
                                "garment_name": str(args.record_export_garment_name),
                                "prompt": str(args.task_description),
                                "observation.state": state_np.tolist(),
                                "action": action_np_row.tolist(),
                                "timestamp": float(frame_index / max(int(args.record_fps), 1)),
                                "index": int(frame_index),
                                "episode_index": int(ep),
                                "frame_index": int(frame_index),
                                "task_index": 0,
                                "observation.image.top_rgb_video": "",
                                "observation.image.right_rgb_video": "",
                                "observation.image.left_rgb_video": "",
                                "observation.image.top_rgb_frame": "",
                                "observation.image.right_rgb_frame": "",
                                "observation.image.left_rgb_frame": "",
                            }
                            if record_step_rewards:
                                frame_record["reward.inbuilt_step_reward"] = None
                            success_snapshot = _compute_success_snapshot()
                            if success_snapshot is not None:
                                if episode_success_conditions_meta is None:
                                    episode_success_conditions_meta = _build_success_conditions_meta(
                                        success_snapshot
                                    )
                                episode_final_success_snapshot = _compact_success_snapshot(success_snapshot)
                                frame_record.update(_flatten_success_snapshot(success_snapshot))
                            if record_video_enabled:
                                assert episode_record_raw_root is not None
                                assert cv2_mod is not None
                                for camera_field, aliases in _RECORD_CAMERA_KEY_ALIASES.items():
                                    image_rgb = _extract_rgb_frame(observation_dict, aliases)
                                    camera_dir = episode_record_raw_root / _camera_raw_dir_name(camera_field)
                                    frame_path = camera_dir / f"{frame_index:06d}.png"
                                    _save_rgb_png(cv2_mod=cv2_mod, image_rgb=image_rgb, path=frame_path)
                                    episode_record_frame_paths[camera_field].append(frame_path)
                                    if camera_field == "observation.image.top_rgb_video":
                                        frame_record["observation.image.top_rgb_frame"] = str(frame_path)
                                    elif camera_field == "observation.image.right_rgb_video":
                                        frame_record["observation.image.right_rgb_frame"] = str(frame_path)
                                    elif camera_field == "observation.image.left_rgb_video":
                                        frame_record["observation.image.left_rgb_frame"] = str(frame_path)
                            episode_record_rows.append(frame_record)

                            if record_policy_latent and new_chunk_info is not None:
                                chunk_actions = np.asarray(new_chunk_info.get("actions"), dtype=np.float32)
                                if chunk_actions.ndim == 1:
                                    chunk_actions = chunk_actions.reshape(1, -1)
                                if chunk_actions.ndim != 2 or chunk_actions.shape[0] == 0:
                                    raise ValueError(f"Unexpected chunk action shape: {chunk_actions.shape}")
                                if "policy_latent" not in new_chunk_info:
                                    raise RuntimeError(
                                        "--record_policy_latent was enabled, but the policy server response did not "
                                        "include 'policy_latent'. Start the OpenPI server with --send-policy-latent."
                                    )
                                policy_latent = np.asarray(new_chunk_info["policy_latent"], dtype=np.float32)
                                chunk_record: dict[str, Any] = {
                                    "garmet_type": str(args.record_garmet_type),
                                    "garment_name": str(args.record_export_garment_name),
                                    "prompt": str(args.task_description),
                                    "observation.state": state_np.tolist(),
                                    "action": chunk_actions[0].astype(np.float32).reshape(-1).tolist(),
                                    "timestamp": float(frame_index / max(int(args.record_fps), 1)),
                                    "index": int(len(episode_chunk_record_rows)),
                                    "episode_index": int(ep),
                                    "frame_index": int(frame_index),
                                    "task_index": 0,
                                    "action_horizon": int(chunk_actions.shape[0]),
                                    "observation.image.top_rgb_video": "",
                                    "observation.image.right_rgb_video": "",
                                    "observation.image.left_rgb_video": "",
                                    "observation.image.top_rgb_frame": str(frame_record["observation.image.top_rgb_frame"]),
                                    "observation.image.right_rgb_frame": str(frame_record["observation.image.right_rgb_frame"]),
                                    "observation.image.left_rgb_frame": str(frame_record["observation.image.left_rgb_frame"]),
                                    "reward.pre_action0_applied_state": float(previous_chunk_post_horizon_reward),
                                    "reward.post_action0_applied_state": None,
                                    "reward.post_action_horizon_applied_state": None,
                                    "reward.inbuilt_goal_chunk_step_reward": None,
                                    "post_action_horizon.frame_index": None,
                                    "post_action_horizon.source_index": None,
                                    "policy_latent": policy_latent.tolist(),
                                }
                                if success_snapshot is not None:
                                    chunk_record.update(_flatten_success_snapshot(success_snapshot))
                                if record_for_ppo_rollout:
                                    _add_ppo_rollout_fields(chunk_record, new_chunk_info)
                                for offset, chunk_action in enumerate(chunk_actions):
                                    chunk_record[f"action_horizon.action_{offset}"] = (
                                        chunk_action.astype(np.float32).reshape(-1).tolist()
                                    )
                                episode_chunk_record_rows.append(chunk_record)
                                active_chunk_record = chunk_record
                                active_chunk_horizon = int(chunk_actions.shape[0])
                                active_chunk_steps_taken = 0
                        except Exception as record_error:
                            print(
                                f"[parallel_eval][worker {args.worker_id}] "
                                f"Recording disabled for episode {ep}: {record_error}"
                            )
                            if record_policy_latent:
                                raise
                            if episode_record_raw_root is not None and episode_record_raw_root.exists():
                                shutil.rmtree(episode_record_raw_root, ignore_errors=True)
                            episode_record_raw_root = None
                            episode_record_rows = []
                            episode_chunk_record_rows = []
                            active_chunk_record = None
                            active_chunk_horizon = 0
                            active_chunk_steps_taken = 0
                            episode_record_frame_paths = {
                                "observation.image.top_rgb_video": [],
                                "observation.image.right_rgb_video": [],
                                "observation.image.left_rgb_video": [],
                            }
                        finally:
                            recording_ms = (time.perf_counter() - recording_started_at) * 1000.0
                            if episode_time_analytics is not None:
                                episode_time_analytics["recording_ms"] += recording_ms
                            if active_chunk_time is not None:
                                active_chunk_time["recording_ms"] += recording_ms

                    env_step_started_at = time.perf_counter()
                    env.step(action)
                    env_step_ms = (time.perf_counter() - env_step_started_at) * 1000.0
                    if episode_time_analytics is not None:
                        episode_time_analytics["env_step_ms"] += env_step_ms
                        episode_time_analytics["num_env_steps"] += 1
                    if active_chunk_time is not None:
                        active_chunk_time["env_step_ms"] += env_step_ms

                    success_now = _to_success_bool(env._get_success())
                    if success_now:
                        success = True
                        if not success_flag:
                            success_flag = True
                            base_grace_steps = max(int(round(float(args.step_hz) * 2.0)), 1)
                            if not record_policy_latent:
                                extra_steps = base_grace_steps
                            else:
                                # Keep at least one second of post-success rollout, but still
                                # only stop on a completed chunk boundary.
                                success_grace_end_frame = int(
                                    frame_index + 1 + max(int(round(float(args.step_hz) * 1.0)), 1)
                                )

                    reward = _to_reward_float(env._get_rewards())
                    if record_step_rewards and episode_record_rows:
                        episode_record_rows[-1]["reward.inbuilt_step_reward"] = float(reward)
                    episode_return += reward
                    if record_policy_latent or not success_flag:
                        episode_length += 1
                    observation_fetch_started_at = time.perf_counter()
                    observation_dict = env._get_observations()
                    observation_fetch_ms = (time.perf_counter() - observation_fetch_started_at) * 1000.0
                    if episode_time_analytics is not None:
                        episode_time_analytics["observation_fetch_ms"] += observation_fetch_ms
                    if active_chunk_time is not None:
                        active_chunk_time["observation_fetch_ms"] += observation_fetch_ms
                    frame_index += 1

                    if active_chunk_time is not None:
                        active_chunk_time["steps_executed"] += 1

                    if record_policy_latent and active_chunk_record is not None:
                        if active_chunk_steps_taken == 0:
                            active_chunk_record["reward.post_action0_applied_state"] = float(reward)
                        active_chunk_steps_taken += 1
                        if active_chunk_steps_taken >= active_chunk_horizon:
                            active_chunk_record["post_action_horizon.frame_index"] = int(frame_index)
                            active_chunk_record["post_action_horizon.source_index"] = int(frame_index)
                            active_chunk_record["reward.post_action_horizon_applied_state"] = float(reward)
                            previous_chunk_post_horizon_reward = float(reward)
                            pre_reward = active_chunk_record.get("reward.pre_action0_applied_state")
                            if pre_reward is not None:
                                active_chunk_record["reward.inbuilt_goal_chunk_step_reward"] = float(reward) - float(pre_reward)
                            post_horizon_snapshot = _compute_success_snapshot()
                            if post_horizon_snapshot is not None:
                                if episode_success_conditions_meta is None:
                                    episode_success_conditions_meta = _build_success_conditions_meta(post_horizon_snapshot)
                                episode_final_success_snapshot = _compact_success_snapshot(post_horizon_snapshot)
                                active_chunk_record.update(
                                    _flatten_success_snapshot(
                                        post_horizon_snapshot,
                                        prefix="post_action_horizon.success_eval.",
                                    )
                                )
                            active_chunk_horizon = 0
                            active_chunk_steps_taken = 0
                            if (
                                success_flag
                                and success_grace_end_frame is not None
                                and frame_index >= success_grace_end_frame
                            ):
                                break
                            if not success_flag and frame_index >= args.max_steps:
                                break

                    if active_chunk_time is not None:
                        chunk_horizon = int(active_chunk_time.get("chunk_horizon", 0))
                        if chunk_horizon > 0 and int(active_chunk_time.get("steps_executed", 0)) >= chunk_horizon:
                            finalized_chunk_time = _finalize_chunk_time_analytics(
                                chunk_time=active_chunk_time,
                                frame_index=frame_index,
                                reason="chunk_complete",
                            )
                            active_chunk_time = None
                            if finalized_chunk_time is not None and episode_time_analytics is not None:
                                if active_chunk_record is not None:
                                    active_chunk_record["time_analytics"] = finalized_chunk_time
                                episode_time_analytics["chunks"].append(finalized_chunk_time)
                                _emit_chunk_time_analytics(
                                    worker_id=args.worker_id,
                                    garment_name=args.garment_name,
                                    chunk_time=finalized_chunk_time,
                                )
                            active_chunk_record = None

                    if success_flag and not record_policy_latent:
                        extra_steps -= 1
                        if extra_steps <= 0:
                            break
            except Exception as episode_error:
                episode_error_message = str(episode_error)
                if active_chunk_time is not None and episode_time_analytics is not None:
                    finalized_chunk_time = _finalize_chunk_time_analytics(
                        chunk_time=active_chunk_time,
                        frame_index=frame_index,
                        reason="episode_error",
                    )
                    active_chunk_time = None
                    if finalized_chunk_time is not None:
                        if active_chunk_record is not None:
                            active_chunk_record["time_analytics"] = finalized_chunk_time
                        episode_time_analytics["chunks"].append(finalized_chunk_time)
                        _emit_chunk_time_analytics(
                            worker_id=args.worker_id,
                            garment_name=args.garment_name,
                            chunk_time=finalized_chunk_time,
                        )
                if episode_time_analytics is not None:
                    episode_time_analytics["episode_total_ms"] = (
                        time.perf_counter() - episode_started_at
                    ) * 1000.0
                if recording_enabled:
                    final_success_snapshot = _compute_success_snapshot()
                    if final_success_snapshot is not None:
                        if episode_success_conditions_meta is None:
                            episode_success_conditions_meta = _build_success_conditions_meta(
                                final_success_snapshot
                            )
                        episode_final_success_snapshot = _compact_success_snapshot(final_success_snapshot)
                metric = {
                    "episode": ep,
                    "return": float(episode_return),
                    "length": int(episode_length),
                    "success": bool(success),
                    "error": episode_error_message,
                }
                if episode_time_analytics is not None:
                    metric["time_analytics"] = episode_time_analytics
                    _emit_episode_time_analytics(
                        worker_id=args.worker_id,
                        garment_name=args.garment_name,
                        episode_index=ep,
                        timing=episode_time_analytics,
                    )
                metrics.append(metric)
                continuation_metrics.append(metric)
                _checkpoint_worker_payload(
                    metrics=metrics,
                    continuation_metrics=continuation_metrics,
                    status="running",
                )
                _write_progress(
                    state="running",
                    episodes_done=len(metrics),
                    episodes_started=episodes_started,
                    last_episode=ep,
                    error=None,
                )
                _finalize_episode_recording(
                    ep=ep,
                    episode_success=False,
                    frame_records=episode_record_rows,
                    chunk_records=episode_chunk_record_rows,
                    frame_paths=episode_record_frame_paths,
                    raw_frames_root=episode_record_raw_root,
                    success_conditions_meta=episode_success_conditions_meta,
                    final_success_snapshot=episode_final_success_snapshot,
                    source_error=episode_error_message,
                )
                continue

            if recording_enabled:
                final_success_snapshot = _compute_success_snapshot()
                if final_success_snapshot is not None:
                    if episode_success_conditions_meta is None:
                        episode_success_conditions_meta = _build_success_conditions_meta(final_success_snapshot)
                    episode_final_success_snapshot = _compact_success_snapshot(final_success_snapshot)
            if active_chunk_time is not None and episode_time_analytics is not None:
                finalized_chunk_time = _finalize_chunk_time_analytics(
                    chunk_time=active_chunk_time,
                    frame_index=frame_index,
                    reason="episode_end",
                )
                active_chunk_time = None
                if finalized_chunk_time is not None:
                    if active_chunk_record is not None:
                        active_chunk_record["time_analytics"] = finalized_chunk_time
                    episode_time_analytics["chunks"].append(finalized_chunk_time)
                    _emit_chunk_time_analytics(
                        worker_id=args.worker_id,
                        garment_name=args.garment_name,
                        chunk_time=finalized_chunk_time,
                    )
            metric = {
                "episode": ep,
                "return": float(episode_return),
                "length": int(episode_length),
                "success": bool(success),
                "error": None,
            }
            if episode_time_analytics is not None:
                episode_time_analytics["episode_total_ms"] = (
                    time.perf_counter() - episode_started_at
                ) * 1000.0
                metric["time_analytics"] = episode_time_analytics
                _emit_episode_time_analytics(
                    worker_id=args.worker_id,
                    garment_name=args.garment_name,
                    episode_index=ep,
                    timing=episode_time_analytics,
                )
            metrics.append(metric)
            continuation_metrics.append(metric)
            _checkpoint_worker_payload(
                metrics=metrics,
                continuation_metrics=continuation_metrics,
                status="running",
            )
            _write_progress(
                state="running",
                episodes_done=len(metrics),
                episodes_started=episodes_started,
                last_episode=ep,
                error=None,
            )
            _finalize_episode_recording(
                ep=ep,
                episode_success=bool(success),
                frame_records=episode_record_rows,
                chunk_records=episode_chunk_record_rows,
                frame_paths=episode_record_frame_paths,
                raw_frames_root=episode_record_raw_root,
                success_conditions_meta=episode_success_conditions_meta,
                final_success_snapshot=episode_final_success_snapshot,
                source_error=episode_error_message,
            )

        _checkpoint_worker_payload(
            metrics=metrics,
            continuation_metrics=continuation_metrics,
            status="ok",
        )
    except Exception as e:
        _checkpoint_worker_payload(
            metrics=metrics,
            continuation_metrics=continuation_metrics,
            status="failed",
            error=str(e),
        )
        _write_progress(
            state="failed",
            episodes_done=len(metrics),
            episodes_started=int(episodes_started),
            last_episode=(metrics[-1]["episode"] if metrics else -1),
            error=str(e),
        )
    finally:
        if policy is not None:
            policy_close = getattr(policy, "close", None)
            if callable(policy_close):
                try:
                    policy_close()
                except Exception:
                    pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass

    worker_payload["finished_at"] = time.time()
    dump_json(metrics_path, worker_payload)
    _write_progress(
        state="finished" if worker_payload["status"] == "ok" else "failed",
        episodes_done=len(worker_payload.get("metrics", [])),
        episodes_started=int(worker_payload.get("episodes_started", 0)),
        last_episode=(
            int(worker_payload["metrics"][-1]["episode"])
            if worker_payload.get("metrics")
            else -1
        ),
        error=worker_payload.get("error"),
    )
    # Keep this last: some Isaac/Kit shutdown paths can terminate interpreter early.
    try:
        simulation_app.close()
    except Exception:
        pass
    return 0 if worker_payload["status"] == "ok" else 1


def _ensure_repo_pythonpath(env: dict[str, str], repo_root: Path) -> None:
    """Make subprocess imports robust when launched from varying shells."""
    required = [str(repo_root), str(repo_root / "source" / "lehome")]
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    merged: list[str] = []
    for p in required + existing:
        if p and p not in merged:
            merged.append(p)
    env["PYTHONPATH"] = os.pathsep.join(merged)


def _materialize_completed_resume_worker(
    *,
    run_dir: Path,
    spec: WorkerSpec,
    state: ResumeGarmentState,
    policy_path: str,
    target_episodes: int,
) -> WorkerResult:
    """Write a completed parent result into the new run without launching Isaac."""
    workers_dir = run_dir / "workers"
    workers_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_name(spec.garment_name)
    metrics_path = workers_dir / f"worker_{spec.worker_id:03d}_{safe_name}.json"
    progress_path = workers_dir / f"worker_{spec.worker_id:03d}_{safe_name}.progress.json"
    parent_metrics_path = Path(spec.resume_parent_metrics_path)
    parent_payload = load_json(parent_metrics_path)
    payload = {
        **parent_payload,
        "worker_id": spec.worker_id,
        "garment_name": spec.garment_name,
        "policy_path": policy_path,
        "seed": spec.seed,
        "status": "ok",
        "metrics": list(state.prefix_metrics),
        "continuation_metrics": [],
        "resume_start_episode": state.start_episode,
        "resume_parent_run_dir": str(state.parent_run_dir),
        "resume_parent_metrics_path": str(parent_metrics_path),
        "target_num_episodes": int(target_episodes),
        "error": None,
        "finished_at": time.time(),
    }
    dump_json(metrics_path, payload)
    dump_json(
        progress_path,
        {
            "worker_id": spec.worker_id,
            "garment_name": spec.garment_name,
            "state": "finished",
            "episodes_done": len(state.prefix_metrics),
            "episodes_started": 0,
            "last_episode": len(state.prefix_metrics) - 1,
            "error": None,
            "updated_at": time.time(),
        },
    )
    return WorkerResult(
        worker_id=spec.worker_id,
        garment_name=spec.garment_name,
        policy_path=policy_path,
        return_code=0,
        metrics_path=str(metrics_path),
        log_path="",
        progress_path=str(progress_path),
        gpu_id=-1,
        seed=spec.seed,
        timed_out=False,
        runtime_sec=0.0,
    )


def _spawn_worker_commands(
    args: argparse.Namespace,
    run_dir: Path,
    worker_specs: list[WorkerSpec],
    policy_paths: list[str],
    max_workers: int,
    worker_timeout_sec: int,
    gpu_ids: list[int],
    initial_results: list[WorkerResult] | None = None,
) -> list[WorkerResult]:
    workers_dir = run_dir / "workers"
    workers_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]
    pending_jobs = list(worker_specs)
    active: list[tuple[subprocess.Popen[Any], WorkerResult, Any, float, Path, int]] = []
    finished: list[WorkerResult] = list(initial_results or [])
    ramp_gate = max(0, int(args.ramp_up_episode_gate))
    last_launched_worker_id: int | None = None
    available_gpu_ids = list(gpu_ids)
    record_output_root = (
        Path(args.record_output_root)
        if getattr(args, "record_output_root", None)
        else (run_dir / "recorded_episodes")
    )
    if getattr(args, "record_episodes", False):
        record_output_root.mkdir(parents=True, exist_ok=True)

    def _terminate_process(proc: subprocess.Popen[Any], grace_sec: float = 5.0) -> None:
        if proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                proc.terminate()
            else:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.terminate()
        except Exception:
            pass

        deadline = time.time() + grace_sec
        while proc.poll() is None and time.time() < deadline:
            time.sleep(0.1)

        if proc.poll() is None:
            try:
                if os.name == "nt":
                    proc.kill()
                else:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
            except Exception:
                pass

    def _start_job(spec: WorkerSpec) -> None:
        worker_id = spec.worker_id
        garment = spec.garment_name
        safe_name = sanitize_name(garment)
        metrics_path = workers_dir / f"worker_{worker_id:03d}_{safe_name}.json"
        log_path = workers_dir / f"worker_{worker_id:03d}_{safe_name}.log"
        progress_path = workers_dir / f"worker_{worker_id:03d}_{safe_name}.progress.json"
        worker_record_dir = record_output_root / f"worker_{worker_id:03d}_{safe_name}"
        assigned_policy = policy_paths[worker_id % len(policy_paths)]
        assigned_gpu_id = -1
        assigned_seed = None if args.use_random_seed else int(spec.seed if spec.seed is not None else args.seed)
        worker_device = "cpu"
        popen_env = os.environ.copy()
        _ensure_repo_pythonpath(popen_env, repo_root)
        if gpu_ids:
            if not available_gpu_ids:
                raise RuntimeError("No available GPU id for worker launch.")
            assigned_gpu_id = available_gpu_ids.pop(0)
            # Pin worker via AppLauncher device id (avoids CUDA_VISIBLE_DEVICES instability).
            worker_device = f"cuda:{assigned_gpu_id}"

        cmd = [
            sys.executable,
            "-m",
            "parallel_eval",
            "--mode",
            "worker",
            "--headless",
            "--task",
            args.task,
            "--device",
            worker_device,
            "--sim_device",
            args.sim_device,
            "--max_steps",
            str(args.max_steps),
            "--num_episodes",
            str(args.num_episodes),
            "--step_hz",
            str(args.step_hz),
            "--garment_cfg_base_path",
            args.garment_cfg_base_path,
            "--particle_cfg_path",
            args.particle_cfg_path,
            "--task_description",
            args.task_description,
            "--garment_name",
            garment,
            "--garment_version",
            args.garment_version,
            "--policy_type",
            args.policy_type,
            "--policy_path",
            assigned_policy,
            "--worker_policy_path",
            assigned_policy,
            "--worker_id",
            str(worker_id),
            "--worker_metrics_path",
            str(metrics_path),
            "--worker_progress_path",
            str(progress_path),
            "--stabilize_steps",
            str(args.stabilize_steps),
        ]
        worker_kit_args = _merge_kit_args(
            existing_kit_args=getattr(args, "kit_args", ""),
            force_single_gpu_render=bool(getattr(args, "force_single_gpu_render", True)),
        )
        if worker_kit_args:
            cmd.extend(["--kit_args", worker_kit_args])
        if args.use_random_seed:
            cmd.append("--use_random_seed")
        else:
            cmd.extend(["--seed", str(assigned_seed)])
        if spec.resume_parent_metrics_path:
            cmd.extend(
                [
                    "--resume_start_episode",
                    str(spec.resume_start_episode),
                    "--resume_parent_metrics_path",
                    spec.resume_parent_metrics_path,
                    "--resume_parent_run_dir",
                    str(args.resume_run_dir),
                ]
            )
        if bool(getattr(args, "time_analytics", False)):
            cmd.append("--time-analytics")
        if getattr(args, "enable_cameras", False):
            cmd.append("--enable_cameras")
        if args.use_ee_pose:
            cmd.extend(["--use_ee_pose", "--ee_urdf_path", args.ee_urdf_path])
        if args.policy_type == "lerobot" and args.dataset_root:
            cmd.extend(["--dataset_root", args.dataset_root])
        if getattr(args, "record_episodes", False):
            cmd.extend(
                [
                    "--record_episodes",
                    "--record_fps",
                    str(args.record_fps),
                    "--record_garmet_type",
                    str(args.record_garmet_type),
                    "--record_export_garment_name",
                    str(args.record_export_garment_name),
                    "--worker_record_dir",
                    str(worker_record_dir),
                ]
            )
            if getattr(args, "record_video", False):
                cmd.append("--record_video")
            if getattr(args, "record_inbuilt_step_rewards", False):
                cmd.append("--record_inbuilt_step_rewards")
            if getattr(args, "record_policy_latent", False):
                cmd.append("--record_policy_latent")
            if getattr(args, "record_for_ppo_rollout", False):
                cmd.append("--record_for_ppo_rollout")
            if getattr(args, "record_all_episodes", False):
                cmd.append("--record_all_episodes")
            if not bool(getattr(args, "record_keep_frame_images", True)):
                cmd.append("--no-record_keep_frame_images")

        log_file = open(log_path, "w", encoding="utf-8")
        popen_kwargs: dict[str, Any] = {
            "cwd": str(repo_root),
            "stdout": log_file,
            "stderr": subprocess.STDOUT,
            "env": popen_env,
        }
        if os.name == "nt":
            # Isolate worker signals on Windows.
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            # Make worker the leader of a new process group for clean timeout termination.
            popen_kwargs["preexec_fn"] = os.setsid

        proc = subprocess.Popen(cmd, **popen_kwargs)
        active.append(
            (
                proc,
                WorkerResult(
                    worker_id=worker_id,
                    garment_name=garment,
                    policy_path=assigned_policy,
                    return_code=-999,
                    metrics_path=str(metrics_path),
                    log_path=str(log_path),
                    progress_path=str(progress_path),
                    gpu_id=assigned_gpu_id,
                    seed=assigned_seed,
                ),
                log_file,
                time.time(),
                progress_path,
                assigned_gpu_id,
            )
        )

    def _episodes_started_from_progress(progress_path: Path) -> int:
        try:
            payload = load_json(progress_path)
            return int(payload.get("episodes_started", 0))
        except Exception:
            return 0

    def _ramp_gate_satisfied(worker_id: int) -> bool:
        if ramp_gate <= 0:
            return True
        for proc, result, _, _, progress_path, _ in active:
            if result.worker_id != worker_id:
                continue
            # If the gating worker already exited, do not block startup.
            if proc.poll() is not None:
                return True
            return _episodes_started_from_progress(progress_path) >= ramp_gate
        # Not active anymore -> do not block.
        return True

    def _has_early_start_worker() -> bool:
        if ramp_gate <= 0:
            return False
        early_gate = min(ramp_gate, 1)
        for proc, _, _, _, progress_path, _ in active:
            if proc.poll() is not None:
                continue
            if _episodes_started_from_progress(progress_path) < early_gate:
                return True
        return False

    interrupted = False
    try:
        while pending_jobs or active:
            while pending_jobs and len(active) < max_workers:
                if gpu_ids and not available_gpu_ids:
                    break
                if _has_early_start_worker():
                    break
                if last_launched_worker_id is not None and not _ramp_gate_satisfied(
                    last_launched_worker_id
                ):
                    break
                spec = pending_jobs.pop(0)
                _start_job(spec)
                last_launched_worker_id = spec.worker_id

            if not active:
                continue

            time.sleep(0.25)
            still_active: list[tuple[subprocess.Popen[Any], WorkerResult, Any, float, Path, int]] = []
            for proc, result, log_file, started_at, progress_path, assigned_gpu_id in active:
                rc = proc.poll()
                timed_out = False
                elapsed = time.time() - started_at
                if rc is None and worker_timeout_sec > 0 and elapsed > worker_timeout_sec:
                    timed_out = True
                    _terminate_process(proc)
                    rc = proc.poll()

                if rc is None:
                    still_active.append(
                        (proc, result, log_file, started_at, progress_path, assigned_gpu_id)
                    )
                    continue

                try:
                    log_file.close()
                except Exception:
                    pass
                if assigned_gpu_id >= 0:
                    available_gpu_ids.append(assigned_gpu_id)
                    available_gpu_ids.sort()

                finished.append(
                    WorkerResult(
                        worker_id=result.worker_id,
                        garment_name=result.garment_name,
                        policy_path=result.policy_path,
                        return_code=rc,
                        metrics_path=result.metrics_path,
                        log_path=result.log_path,
                        progress_path=result.progress_path,
                        gpu_id=result.gpu_id,
                        seed=result.seed,
                        timed_out=timed_out,
                        runtime_sec=elapsed,
                    )
                )
            active = still_active
    except KeyboardInterrupt:
        interrupted = True
        for proc, result, log_file, started_at, _, assigned_gpu_id in active:
            _terminate_process(proc, grace_sec=2.0)
            rc = proc.poll()
            elapsed = time.time() - started_at
            try:
                log_file.close()
            except Exception:
                pass
            if assigned_gpu_id >= 0:
                available_gpu_ids.append(assigned_gpu_id)
                available_gpu_ids.sort()
            finished.append(
                WorkerResult(
                    worker_id=result.worker_id,
                    garment_name=result.garment_name,
                    policy_path=result.policy_path,
                    return_code=rc if rc is not None else -2,
                    metrics_path=result.metrics_path,
                    log_path=result.log_path,
                    progress_path=result.progress_path,
                    gpu_id=result.gpu_id,
                    seed=result.seed,
                    timed_out=False,
                    runtime_sec=elapsed,
                )
            )
        active = []

    if interrupted:
        print("[parallel_eval] Interrupted by user. Writing partial summary.")

    return sorted(finished, key=lambda x: x.worker_id)


def _merge_worker_outputs(
    args: argparse.Namespace, run_dir: Path, worker_results: list[WorkerResult]
) -> dict[str, Any]:
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    garment_summaries: list[dict[str, Any]] = []
    all_episodes: list[dict[str, Any]] = []
    failed_workers: list[dict[str, Any]] = []

    for wr in worker_results:
        metrics_file = Path(wr.metrics_path)
        if not metrics_file.exists():
            failed_workers.append(
                {
                    "worker_id": wr.worker_id,
                    "gpu_id": wr.gpu_id,
                    "garment_name": wr.garment_name,
                    "reason": "metrics file not found",
                    "return_code": wr.return_code,
                    "timed_out": wr.timed_out,
                    "runtime_sec": wr.runtime_sec,
                    "log_path": wr.log_path,
                    "progress_path": wr.progress_path,
                }
            )
            continue

        payload = load_json(metrics_file)
        worker_metrics = payload.get("metrics", [])
        if args.resume_run_dir:
            result_metrics = contiguous_valid_prefix(
                list(worker_metrics),
                target_episodes=args.num_episodes,
            )
        else:
            result_metrics = list(worker_metrics)
        garment_summary = summarize_metrics(result_metrics)
        garment_summary["garment_name"] = payload.get("garment_name", wr.garment_name)
        garment_summary["worker_id"] = wr.worker_id
        garment_summary["gpu_id"] = wr.gpu_id
        garment_summary["status"] = payload.get("status", "unknown")
        garment_summary["policy_path"] = wr.policy_path
        garment_summary["target_episodes"] = int(args.num_episodes)
        garment_summary["target_complete"] = len(result_metrics) == int(args.num_episodes)
        garment_summary["resume_start_episode"] = int(
            payload.get("resume_start_episode", 0)
        )
        garment_summaries.append(garment_summary)

        for m in result_metrics:
            merged = dict(m)
            merged["garment_name"] = garment_summary["garment_name"]
            merged["worker_id"] = wr.worker_id
            all_episodes.append(merged)

        result_payload = {
            "garment_name": garment_summary["garment_name"],
            "worker_id": wr.worker_id,
            "status": payload.get("status", "unknown"),
            "target_episodes": int(args.num_episodes),
            "target_complete": garment_summary["target_complete"],
            "resume_parent_run_dir": payload.get("resume_parent_run_dir"),
            "resume_parent_metrics_path": payload.get("resume_parent_metrics_path"),
            "resume_start_episode": garment_summary["resume_start_episode"],
            "parent_episode_count": garment_summary["resume_start_episode"],
            "continuation_episode_count": len(payload.get("continuation_metrics", [])),
            "metrics": result_metrics,
            "attempt_metrics": worker_metrics,
            "summary": garment_summary,
        }
        dump_json(
            results_dir / f"{sanitize_name(garment_summary['garment_name'])}.json",
            result_payload,
        )

        worker_failed = payload.get("status") != "ok" or wr.return_code != 0
        target_incomplete = bool(args.resume_run_dir) and not garment_summary["target_complete"]
        if worker_failed or target_incomplete:
            failed_workers.append(
                {
                    "worker_id": wr.worker_id,
                    "gpu_id": wr.gpu_id,
                    "garment_name": wr.garment_name,
                    "reason": (
                        payload.get("error")
                        or (
                            f"resume target incomplete: {len(result_metrics)}/{args.num_episodes} "
                            "contiguous valid episodes"
                            if target_incomplete
                            else "worker reported failure"
                        )
                    ),
                    "return_code": wr.return_code,
                    "timed_out": wr.timed_out,
                    "runtime_sec": wr.runtime_sec,
                    "log_path": wr.log_path,
                    "progress_path": wr.progress_path,
                }
            )

    overall_summary = summarize_metrics(all_episodes)
    pinned_workers = int(sum(1 for wr in worker_results if wr.gpu_id >= 0))
    summary = {
        "mode": "parallel_garment_workers",
        "headless_only": True,
        "task": args.task,
        "device": args.device,
        "sim_device": args.sim_device,
        "gpu_pinning": pinned_workers > 0,
        "pinned_workers": pinned_workers,
        "force_single_gpu_render": bool(args.force_single_gpu_render),
        "detected_gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_ids_arg": args.gpu_ids,
        "garment_type": args.garment_type,
        "garments_csv": args.garments_csv,
        "allow_duplicate_garments": bool(args.allow_duplicate_garments),
        "garment_version": args.garment_version,
        "record_episodes": bool(getattr(args, "record_episodes", False)),
        "record_video": bool(getattr(args, "record_video", False)),
        "record_all_episodes": bool(getattr(args, "record_all_episodes", False)),
        "record_inbuilt_step_rewards": bool(getattr(args, "record_inbuilt_step_rewards", False)),
        "record_policy_latent": bool(getattr(args, "record_policy_latent", False)),
        "record_for_ppo_rollout": bool(getattr(args, "record_for_ppo_rollout", False)),
        "time_analytics": bool(getattr(args, "time_analytics", False)),
        "record_fps": int(getattr(args, "record_fps", 30)),
        "record_output_root": str(getattr(args, "record_output_root", "")),
        "record_keep_frame_images": bool(getattr(args, "record_keep_frame_images", True)),
        "resume_run_dir": args.resume_run_dir,
        "results_dir": str(results_dir),
        "num_garments": len(garment_summaries),
        "num_episodes_per_garment": args.num_episodes,
        "total_requested_workers": len(worker_results),
        "total_finished_workers": len(worker_results),
        "timed_out_workers": int(sum(1 for wr in worker_results if wr.timed_out)),
        "failed_workers": failed_workers,
        "per_garment": garment_summaries,
        "overall": overall_summary,
        "created_at": time.time(),
    }

    dump_json(run_dir / "summary.json", summary)
    dump_json(run_dir / "worker_index.json", {"workers": [wr.__dict__ for wr in worker_results]})
    return summary


def run_master(args: argparse.Namespace) -> int:
    if not getattr(args, "headless", False):
        raise ValueError("parallel_eval supports --headless only.")
    if str(args.sim_device).lower() != "cpu":
        print(f"[parallel_eval] Forcing sim_device to cpu (received '{args.sim_device}').")
    args.sim_device = "cpu"
    if str(args.device).lower() != "cpu":
        print(f"[parallel_eval] Forcing device to cpu (received '{args.device}').")
    args.device = "cpu"
    if args.num_episodes <= 0:
        raise ValueError("--num_episodes must be > 0.")
    requested_worker_seeds = _parse_worker_seeds(args.worker_seeds)
    if args.use_random_seed and requested_worker_seeds is not None:
        raise ValueError("--worker_seeds cannot be combined with --use_random_seed.")

    if args.policy_type == "lerobot" and not args.dataset_root:
        raise ValueError("--dataset_root is required when --policy_type lerobot.")
    if args.policy_server_count is not None:
        if args.policy_server_count <= 0:
            raise ValueError("--policy_server_count must be > 0 when provided.")
        if args.policy_base_ws_url is None:
            raise ValueError("--policy_server_count requires --policy_base_ws_url.")

    resume_parent_dir: Path | None = None
    resume_parent_config: dict[str, Any] | None = None
    resume_states: dict[str, ResumeGarmentState] = {}
    if args.resume_run_dir:
        resume_parent_dir = Path(args.resume_run_dir).expanduser().resolve()
        resume_parent_config = load_resume_parent_config(resume_parent_dir)
        if bool(resume_parent_config.get("use_random_seed", False)):
            raise ValueError(
                "Cannot exactly resume a parent run created with --use_random_seed. "
                "A fixed garment seed is required."
            )
        args.use_random_seed = False
        parent_worker_seeds = resume_parent_config.get("worker_seeds")
        if parent_worker_seeds is not None:
            parent_worker_seeds = [int(seed) for seed in parent_worker_seeds]
            if requested_worker_seeds is not None and requested_worker_seeds != parent_worker_seeds:
                raise ValueError(
                    "Resume worker seeds do not match parent run worker seeds. "
                    f"parent={parent_worker_seeds}, current={requested_worker_seeds}."
                )
            requested_worker_seeds = parent_worker_seeds
            args.worker_seeds = ",".join(str(seed) for seed in parent_worker_seeds)
        else:
            if requested_worker_seeds is not None:
                raise ValueError(
                    "Cannot resume a parent run created with a single fixed --seed using "
                    "--worker_seeds. Use the parent seed mode for exact resume."
                )
            args.worker_seeds = None
        args.seed = int(resume_parent_config.get("seed", 42))
        for key in (
            "task",
            "garment_version",
            "max_steps",
            "step_hz",
            "policy_type",
            "task_description",
            "stabilize_steps",
            "garment_cfg_base_path",
            "particle_cfg_path",
        ):
            parent_value = resume_parent_config.get(key)
            current_value = getattr(args, key)
            if parent_value is not None and parent_value != current_value:
                raise ValueError(
                    f"Resume configuration mismatch for {key}: "
                    f"parent={parent_value!r}, current={current_value!r}."
                )
        resume_states = load_parent_worker_states(
            resume_parent_dir,
            target_episodes=args.num_episodes,
            success_grace_steps=max(int(round(float(args.step_hz) * 2.0)), 1),
        )

    if args.garments_csv:
        raw_garments = [g.strip() for g in str(args.garments_csv).split(",") if g.strip()]
        if args.allow_duplicate_garments:
            garments = raw_garments
        else:
            seen_garments: set[str] = set()
            garments: list[str] = []
            for garment in raw_garments:
                if garment not in seen_garments:
                    seen_garments.add(garment)
                    garments.append(garment)
    elif resume_parent_config is not None:
        garments = [str(g) for g in resume_parent_config.get("garments", []) if str(g)]
    else:
        garments = load_eval_garments(
            garment_type=args.garment_type,
            garment_cfg_base_path=args.garment_cfg_base_path,
            garment_version=args.garment_version,
            preserve_duplicates=bool(args.allow_duplicate_garments),
        )
    if not garments:
        raise ValueError("No garments found in evaluation list.")
    detected_gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if args.gpu_ids:
        if detected_gpu_count <= 0:
            raise ValueError("--gpu_ids was provided but no CUDA GPUs were detected.")
        parsed_gpu_ids: list[int] = []
        for token in str(args.gpu_ids).split(","):
            token = token.strip()
            if not token:
                continue
            gpu_id = int(token)
            if gpu_id < 0 or gpu_id >= detected_gpu_count:
                raise ValueError(
                    f"Invalid gpu id {gpu_id}. Detected GPU ids are 0..{detected_gpu_count - 1}."
                )
            parsed_gpu_ids.append(gpu_id)
        if not parsed_gpu_ids:
            raise ValueError("--gpu_ids did not contain any valid ids.")
        gpu_ids_for_workers = sorted(set(parsed_gpu_ids))
    else:
        gpu_ids_for_workers = list(range(detected_gpu_count)) if detected_gpu_count > 0 else []

    default_worker_budget = (
        len(gpu_ids_for_workers) if gpu_ids_for_workers else len(garments)
    )
    requested_max_workers = (
        args.max_workers
        if args.max_workers is not None
        else default_worker_budget
    )
    if requested_max_workers <= 0:
        raise ValueError("--max_workers must be > 0 when provided.")
    if gpu_ids_for_workers and requested_max_workers > len(gpu_ids_for_workers):
        print(
            "[parallel_eval] Requested max_workers exceeds available worker GPU pool. "
            f"Capping to {len(gpu_ids_for_workers)}."
        )
    if gpu_ids_for_workers:
        max_workers = min(requested_max_workers, len(garments), len(gpu_ids_for_workers))
    else:
        max_workers = min(requested_max_workers, len(garments))
    if args.ramp_up_episode_gate < 0:
        raise ValueError("--ramp_up_episode_gate must be >= 0.")
    if args.record_episodes:
        if args.record_video and args.record_fps <= 0:
            raise ValueError("--record_fps must be > 0 when --record_episodes is enabled.")
        if not getattr(args, "enable_cameras", False):
            raise ValueError("--record_episodes requires --enable_cameras.")
    if args.record_video and not args.record_episodes:
        raise ValueError("--record_video requires --record_episodes.")
    if args.record_inbuilt_step_rewards and not args.record_episodes:
        raise ValueError("--record_inbuilt_step_rewards requires --record_episodes.")
    if args.record_policy_latent and not args.record_episodes:
        raise ValueError("--record_policy_latent requires --record_episodes.")
    if args.record_for_ppo_rollout and args.policy_type not in {"openpi", "openpi_ws"}:
        raise ValueError("--record_for_ppo_rollout currently requires --policy_type openpi or openpi_ws.")

    if args.worker_timeout_sec is not None:
        if args.worker_timeout_sec <= 0:
            raise ValueError("--worker_timeout_sec must be > 0 when provided.")
        worker_timeout_sec = args.worker_timeout_sec
    else:
        # Conservative budget: startup + per-episode inference/sim time with slack.
        est_episode_sec = (args.max_steps / max(args.step_hz, 1)) + 30.0
        worker_timeout_sec = int(max(600.0, 180.0 + 1.5 * args.num_episodes * est_episode_sec))

    if args.policy_base_ws_url is not None:
        if args.policy_start_port is None:
            raise ValueError("--policy_start_port is required with --policy_base_ws_url.")
        if args.policy_port_step <= 0:
            raise ValueError("--policy_port_step must be > 0.")
        base = args.policy_base_ws_url.rstrip("/")
        policy_server_count = args.policy_server_count or max_workers
        policy_paths = [
            f"{base}:{args.policy_start_port + i * args.policy_port_step}"
            for i in range(policy_server_count)
        ]
    else:
        policy_server_count = None
        policy_paths = resolve_policy_paths(
            policy_path=args.policy_path,
            policy_paths_csv=args.policy_paths,
        )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / f"run_{stamp}_{sanitize_name(args.garment_type)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    worker_specs: list[WorkerSpec] = []
    completed_resume_results: list[WorkerResult] = []
    resume_plan: list[dict[str, Any]] = []
    for worker_id, garment in enumerate(garments):
        state = resume_states.get(garment)
        start_episode = state.start_episode if state is not None else 0
        parent_metrics_path: Path | None = None
        if state is not None:
            parent_metrics_path = state.parent_metrics_path
            if parent_metrics_path is None:
                recovered_dir = run_dir / "recovered_parent_metrics"
                recovered_dir.mkdir(parents=True, exist_ok=True)
                parent_metrics_path = (
                    recovered_dir
                    / f"worker_{worker_id:03d}_{sanitize_name(garment)}.json"
                )
                dump_json(
                    parent_metrics_path,
                    {
                        "worker_id": worker_id,
                        "garment_name": garment,
                        "status": "recovered_from_log",
                        "metrics": list(state.prefix_metrics),
                        "continuation_metrics": [],
                        "recovered_from_log": True,
                        "recovery_log_path": (
                            str(state.recovery_log_path)
                            if state.recovery_log_path is not None
                            else None
                        ),
                        "recovery_progress_path": (
                            str(state.recovery_progress_path)
                            if state.recovery_progress_path is not None
                            else None
                        ),
                    },
                )
        spec = WorkerSpec(
            worker_id=worker_id,
            garment_name=garment,
            resume_start_episode=start_episode,
            resume_parent_metrics_path=(
                str(parent_metrics_path) if parent_metrics_path is not None else ""
            ),
            seed=(
                requested_worker_seeds[worker_id % len(requested_worker_seeds)]
                if requested_worker_seeds is not None
                else (None if args.use_random_seed else int(args.seed))
            ),
        )
        resume_plan.append(
            {
                "worker_id": worker_id,
                "garment_name": garment,
                "seed": spec.seed,
                "resume_start_episode": start_episode,
                "target_num_episodes": int(args.num_episodes),
                "remaining_episodes": max(0, int(args.num_episodes) - start_episode),
                "parent_metrics_path": (
                    str(parent_metrics_path) if parent_metrics_path is not None else None
                ),
                "recovered_from_log": bool(
                    state is not None and state.recovered_from_log
                ),
            }
        )
        if state is not None and start_episode >= args.num_episodes:
            completed_resume_results.append(
                _materialize_completed_resume_worker(
                    run_dir=run_dir,
                    spec=spec,
                    state=state,
                    policy_path=policy_paths[worker_id % len(policy_paths)],
                    target_episodes=args.num_episodes,
                )
            )
        else:
            worker_specs.append(spec)

    record_output_root = (
        Path(args.record_output_root)
        if args.record_output_root
        else (run_dir / "recorded_episodes")
    )
    if args.record_episodes:
        record_output_root.mkdir(parents=True, exist_ok=True)
    args.record_output_root = str(record_output_root)
    dump_json(
        run_dir / "config.json",
        {
            "task": args.task,
            "device": args.device,
            "sim_device": args.sim_device,
            "num_episodes": args.num_episodes,
            "resume_run_dir": str(resume_parent_dir) if resume_parent_dir else None,
            "resume_plan": resume_plan,
            "max_steps": args.max_steps,
            "step_hz": args.step_hz,
            "stabilize_steps": int(args.stabilize_steps),
            "task_description": str(args.task_description),
            "garment_type": args.garment_type,
            "garments_csv": args.garments_csv,
            "allow_duplicate_garments": bool(args.allow_duplicate_garments),
            "garment_version": args.garment_version,
            "garment_cfg_base_path": str(args.garment_cfg_base_path),
            "particle_cfg_path": str(args.particle_cfg_path),
            "use_random_seed": bool(args.use_random_seed),
            "seed": int(args.seed),
            "worker_seeds_arg": args.worker_seeds,
            "worker_seeds": requested_worker_seeds,
            "worker_seed_by_worker_id": [
                {
                    "worker_id": worker_id,
                    "garment_name": garment,
                    "seed": (
                        requested_worker_seeds[worker_id % len(requested_worker_seeds)]
                        if requested_worker_seeds is not None
                        else (None if args.use_random_seed else int(args.seed))
                    ),
                }
                for worker_id, garment in enumerate(garments)
            ],
            "garments": garments,
            "max_workers": max_workers,
            "detected_gpu_count": detected_gpu_count,
            "gpu_ids_arg": args.gpu_ids,
            "gpu_ids_for_workers": gpu_ids_for_workers,
            "force_single_gpu_render": bool(args.force_single_gpu_render),
            "kit_args_base": getattr(args, "kit_args", ""),
            "kit_args_worker_injected": _merge_kit_args(
                existing_kit_args=getattr(args, "kit_args", ""),
                force_single_gpu_render=bool(args.force_single_gpu_render),
            ),
            "worker_timeout_sec": worker_timeout_sec,
            "ramp_up_episode_gate": args.ramp_up_episode_gate,
            "policy_type": args.policy_type,
            "policy_paths": policy_paths,
            "policy_base_ws_url": args.policy_base_ws_url,
            "policy_start_port": args.policy_start_port,
            "policy_port_step": args.policy_port_step,
            "policy_server_count": policy_server_count,
            "record_episodes": bool(args.record_episodes),
            "record_video": bool(args.record_video),
            "record_all_episodes": bool(args.record_all_episodes),
            "record_inbuilt_step_rewards": bool(args.record_inbuilt_step_rewards),
            "record_policy_latent": bool(args.record_policy_latent),
            "record_for_ppo_rollout": bool(args.record_for_ppo_rollout),
            "time_analytics": bool(args.time_analytics),
            "record_fps": int(args.record_fps),
            "record_output_root": str(record_output_root),
            "record_garmet_type": str(args.record_garmet_type),
            "record_export_garment_name": str(args.record_export_garment_name),
            "record_keep_frame_images": bool(args.record_keep_frame_images),
            "headless": True,
        },
    )

    print(f"[parallel_eval] Run dir: {run_dir}")
    print(f"[parallel_eval] Garments: {len(garments)}")
    print(f"[parallel_eval] Simulation device: {args.sim_device} (forced)")
    print(f"[parallel_eval] Max concurrent workers: {max_workers}")
    if resume_parent_dir is not None:
        print(
            f"[parallel_eval] Resume parent: {resume_parent_dir} | fixed garment seed: {args.seed}"
        )
        print(
            "[parallel_eval] Resume work: "
            f"{len(worker_specs)} garment worker(s) need continuation; "
            f"{len(completed_resume_results)} already meet target {args.num_episodes}."
        )
        recovered_states = [
            state for state in resume_states.values() if state.recovered_from_log
        ]
        if recovered_states:
            print(
                "[parallel_eval] Legacy log recovery: "
                f"{len(recovered_states)} garment(s), "
                f"{sum(state.start_episode for state in recovered_states)} completed "
                "episodes. Success and length are exact; dense returns are unavailable."
            )
    if args.policy_base_ws_url is not None:
        print(
            "[parallel_eval] Policy endpoint pool: "
            f"{len(policy_paths)} servers from {policy_paths[0]} to {policy_paths[-1]} "
            "(workers assigned round-robin)."
        )
    else:
        print(
            "[parallel_eval] Policy endpoint pool: "
            f"{len(policy_paths)} resolved path(s) "
            "(workers assigned round-robin)."
        )
    if gpu_ids_for_workers:
        print(f"[parallel_eval] Detected GPUs: {detected_gpu_count} | Worker GPU pool: {gpu_ids_for_workers}")
        print(
            "[parallel_eval] GPU pinning: enabled (one active worker per GPU, "
            "using --device cuda:N; no CUDA_VISIBLE_DEVICES remap)."
        )
    else:
        print(f"[parallel_eval] Detected GPUs: {detected_gpu_count} | GPU pinning: disabled.")
    if requested_worker_seeds is not None:
        print(
            "[parallel_eval] Worker seeds: per-worker fixed seeds enabled "
            f"({len(requested_worker_seeds)} seed(s), assigned round-robin by worker_id)."
        )
    elif args.use_random_seed:
        print("[parallel_eval] Worker seeds: random environment seeding enabled.")
    else:
        print(f"[parallel_eval] Worker seeds: fixed seed {int(args.seed)} for all workers.")
    if args.force_single_gpu_render:
        print(
            "[parallel_eval] Worker renderer MGPU: forced OFF "
            "(renderer.multiGpu.enabled/autoEnable=false, maxGpuCount=1)."
        )
    else:
        print("[parallel_eval] Worker renderer MGPU: unchanged (not forced off).")
    print(f"[parallel_eval] Worker timeout: {worker_timeout_sec}s")
    if args.ramp_up_episode_gate > 0:
        print(
            "[parallel_eval] Ramp-up: launch next worker after previous "
            f"starts {args.ramp_up_episode_gate} episode(s)."
        )
    else:
        print("[parallel_eval] Ramp-up disabled (immediate worker launches).")
    if args.record_episodes:
        print(
            "[parallel_eval] Episode recording: enabled "
            f"(video={bool(args.record_video)}, fps={args.record_fps}, "
            f"success_only={not args.record_all_episodes}, "
            f"keep_frame_images={bool(args.record_keep_frame_images)}, "
            f"inbuilt_step_rewards={bool(args.record_inbuilt_step_rewards)}, "
            f"policy_latent={bool(args.record_policy_latent)}, "
            f"ppo_rollout={bool(args.record_for_ppo_rollout)})."
        )
        print(f"[parallel_eval] Episode recordings root: {record_output_root}")
    else:
        print("[parallel_eval] Episode recording: disabled.")
    if args.time_analytics:
        print("[parallel_eval] Time analytics: enabled (episode + chunk timing logs).")
    else:
        print("[parallel_eval] Time analytics: disabled.")
    print("[parallel_eval] Scheduling one garment worker per garment...")

    worker_results = _spawn_worker_commands(
        args=args,
        run_dir=run_dir,
        worker_specs=worker_specs,
        policy_paths=policy_paths,
        max_workers=max_workers,
        worker_timeout_sec=worker_timeout_sec,
        gpu_ids=gpu_ids_for_workers,
        initial_results=completed_resume_results,
    )
    summary = _merge_worker_outputs(args, run_dir, worker_results)

    print("=" * 72)
    print("[parallel_eval] Summary")
    print("=" * 72)
    print(f"Requested workers: {summary['total_requested_workers']}")
    print(f"Failed workers: {len(summary['failed_workers'])}")
    print(f"Total episodes: {summary['overall']['episodes']}")
    print(f"Success rate: {summary['overall']['success_rate']:.2%}")
    print(
        f"Average return: {summary['overall']['avg_return']:.2f} "
        f"+/- {summary['overall']['std_return']:.2f}"
    )
    if summary["overall"]["missing_return_count"]:
        print(
            "Stored return coverage: "
            f"{summary['overall']['return_episode_count']}/"
            f"{summary['overall']['episodes']} episodes"
        )
    print(f"Average length: {summary['overall']['avg_length']:.2f}")
    print("-" * 72)
    print("Per-garment:")
    for g in summary["per_garment"]:
        print(
            f"  {g['garment_name']}: episodes={g['episodes']}, "
            f"success={g['success_rate']:.2%}, avg_return={g['avg_return']:.2f}"
        )
    print("=" * 72)
    print(f"[parallel_eval] Full summary JSON: {run_dir / 'summary.json'}")

    return 0 if not summary["failed_workers"] else 2


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _normalize_recording_flags(args)

    if args.mode == "worker":
        rc = run_worker(args)
        raise SystemExit(rc)

    rc = run_master(args)
    raise SystemExit(rc)
