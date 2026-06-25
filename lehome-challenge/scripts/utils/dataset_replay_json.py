"""Replay actions from an extracted episode JSON file in Isaac Sim."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
import torch

from isaaclab.envs import DirectRLEnv
from isaaclab_tasks.utils import parse_env_cfg

from lehome.utils.logger import get_logger
from lehome.utils.record import RateLimiter

from .common import stabilize_garment_after_reset

logger = get_logger(__name__)


def _validate_args(args: argparse.Namespace) -> None:
    """Validate replay_json command line arguments."""
    has_episode_json = bool(getattr(args, "episode_json", None))
    has_episodes_dir = bool(getattr(args, "episodes_dir", None))
    if has_episode_json == has_episodes_dir:
        raise ValueError(
            "Provide exactly one of --episode_json or --episodes_dir for replay_json."
        )

    if has_episode_json:
        json_path = Path(args.episode_json)
        if not json_path.exists():
            raise FileNotFoundError(f"Episode json not found: {json_path}")

    if getattr(args, "num_episodes", None) is not None and args.num_episodes <= 0:
        raise ValueError(f"num_episodes must be > 0 when provided, got {args.num_episodes}")

    if has_episodes_dir:
        episodes_dir = Path(args.episodes_dir)
        if not episodes_dir.exists() or not episodes_dir.is_dir():
            raise FileNotFoundError(f"Episodes dir not found: {episodes_dir}")
        glob_pattern = str(getattr(args, "glob", "episode_*.json")).strip()
        if not glob_pattern:
            raise ValueError("--glob must be a non-empty pattern when using --episodes_dir.")

    if args.start_frame < 0:
        raise ValueError(f"start_frame must be >= 0, got {args.start_frame}")

    if args.end_frame is not None and args.end_frame <= args.start_frame:
        raise ValueError(
            f"end_frame ({args.end_frame}) must be > start_frame ({args.start_frame})"
        )

    if args.step_hz < 0:
        raise ValueError(f"step_hz must be >= 0, got {args.step_hz}")

    if args.object_initial_pose is not None:
        pose_values = _parse_initial_pose_values(args.object_initial_pose)
        if len(pose_values) != 6:
            raise ValueError(
                "object_initial_pose must contain 6 comma-separated values: "
                "x,y,z,roll,pitch,yaw"
            )


def _resolve_episode_paths(args: argparse.Namespace) -> List[Path]:
    """Resolve one or many episode json/jsonl files to replay."""
    if getattr(args, "episode_json", None):
        count = int(getattr(args, "num_episodes", 1) or 1)
        return [Path(args.episode_json)] * count

    episodes_dir = Path(args.episodes_dir)
    glob_pattern = str(getattr(args, "glob", "episode_*.json"))
    episode_paths = sorted(
        p
        for p in episodes_dir.glob(glob_pattern)
        if p.is_file() and p.suffix.lower() in (".json", ".jsonl")
    )
    if not episode_paths:
        raise FileNotFoundError(
            f"No episode json/jsonl files found in {episodes_dir} with glob '{glob_pattern}'."
        )
    if getattr(args, "num_episodes", None):
        episode_paths = episode_paths[: int(args.num_episodes)]
    return episode_paths


def _parse_initial_pose_values(pose_str: str) -> List[float]:
    """Parse comma-separated initial pose string into float list."""
    return [float(v.strip()) for v in pose_str.split(",") if v.strip()]


def _build_initial_pose(args: argparse.Namespace) -> Optional[Dict[str, List[float]]]:
    """Build initial pose dictionary expected by env.set_all_pose."""
    if args.object_initial_pose is None:
        return None
    pose_values = _parse_initial_pose_values(args.object_initial_pose)
    return {"Garment": pose_values}


def _load_episode_frames(json_path: Path) -> List[Dict[str, Any]]:
    """Load frames from episode json/jsonl file."""
    if json_path.suffix.lower() == ".jsonl":
        frames: List[Dict[str, Any]] = []
        with json_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    frames.append(json.loads(line))
        if not frames:
            raise ValueError(f"No frames found in jsonl file: {json_path}")
        return frames

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        if not data:
            raise ValueError(f"Episode json is empty: {json_path}")
        return data

    if isinstance(data, dict) and isinstance(data.get("frames"), list):
        frames = data["frames"]
        if not frames:
            raise ValueError(f"Episode json 'frames' is empty: {json_path}")
        return frames

    raise ValueError(
        f"Unsupported json format in {json_path}. "
        f"Expected a list[dict] or dict with key 'frames'."
    )


def _to_action_tensor(
    frame: Dict[str, Any], action_key: str, device: str
) -> torch.Tensor:
    """Convert action from frame dict into env action tensor."""
    if action_key not in frame:
        raise KeyError(
            f"Frame does not contain action key '{action_key}'. "
            f"Available keys: {list(frame.keys())}"
        )

    action_np = np.asarray(frame[action_key], dtype=np.float32).reshape(-1)
    if action_np.size == 0:
        raise ValueError("Action is empty in frame.")

    return torch.from_numpy(action_np).to(device).unsqueeze(0)


def replay_json(args: argparse.Namespace) -> None:
    """Replay one or multiple trajectories using actions from episode json/jsonl."""
    _validate_args(args)

    episode_paths = _resolve_episode_paths(args)
    device = getattr(args, "device", "cpu")
    logger.info(
        f"Resolved {len(episode_paths)} episode file(s) for replay."
    )
    if len(episode_paths) > 1:
        logger.info(f"First episode: {episode_paths[0]}")
        logger.info(f"Last episode: {episode_paths[-1]}")

    env_cfg = parse_env_cfg(args.task, device=device)
    env_cfg.garment_name = args.garment_name
    env_cfg.garment_version = args.garment_version
    env_cfg.garment_cfg_base_path = args.garment_cfg_base_path
    env_cfg.particle_cfg_path = args.particle_cfg_path

    logger.info(f"Creating environment: {args.task}")
    logger.info(
        f"Garment asset: {args.garment_name} ({args.garment_version})"
    )
    env: DirectRLEnv = gym.make(args.task, cfg=env_cfg).unwrapped

    rate_limiter = RateLimiter(args.step_hz) if args.step_hz > 0 else None

    try:
        env.initialize_obs()
        initial_pose = _build_initial_pose(args)

        replayed = 0
        skipped = 0
        success_episodes = 0
        total_steps = 0

        for episode_i, json_path in enumerate(episode_paths):
            logger.info(
                f"[Episode {episode_i + 1}/{len(episode_paths)}] Loading: {json_path}"
            )
            try:
                frames = _load_episode_frames(json_path)
                start_idx = args.start_frame
                end_idx = (
                    len(frames)
                    if args.end_frame is None
                    else min(args.end_frame, len(frames))
                )
                if start_idx >= len(frames):
                    raise ValueError(
                        f"start_frame ({start_idx}) out of range for {len(frames)} frames."
                    )
                logger.info(
                    f"[Episode {episode_i + 1}] Replaying frame range: [{start_idx}, {end_idx})"
                )

                env.reset()
                if initial_pose is not None:
                    env.set_all_pose(initial_pose)
                    logger.info(
                        f"[Episode {episode_i + 1}] Applied custom initial pose: "
                        f"{initial_pose['Garment']}"
                    )

                stabilize_garment_after_reset(env, args)

                obs = env._get_observations()
                expected_action_dim = (
                    len(obs["observation.state"]) if "observation.state" in obs else None
                )
                success_achieved = False
                replay_len = end_idx - start_idx

                for idx in range(start_idx, end_idx):
                    if rate_limiter:
                        rate_limiter.sleep(env)

                    action_tensor = _to_action_tensor(frames[idx], args.action_key, device)

                    if (
                        expected_action_dim is not None
                        and action_tensor.shape[1] != expected_action_dim
                    ):
                        raise ValueError(
                            f"Action dim mismatch at frame {idx}: got {action_tensor.shape[1]}, "
                            f"expected {expected_action_dim}."
                        )

                    env.step(action_tensor)

                    try:
                        success_achieved = success_achieved or bool(env._get_success().item())
                    except Exception:
                        pass

                    progress = idx - start_idx + 1
                    if progress % 50 == 0 or idx == end_idx - 1:
                        logger.info(
                            f"[Episode {episode_i + 1}] Replayed {progress}/{replay_len} frames"
                        )

                replayed += 1
                total_steps += replay_len
                if success_achieved:
                    success_episodes += 1
                logger.info(
                    f"[Episode {episode_i + 1}] Replay complete. "
                    f"Success observed: {'yes' if success_achieved else 'no'}"
                )
            except Exception as e:
                skipped += 1
                logger.error(
                    f"[Episode {episode_i + 1}] Failed replay for {json_path}: {e}",
                    exc_info=True,
                )

        logger.info(
            "Replay summary: "
            f"requested={len(episode_paths)}, replayed={replayed}, skipped={skipped}, "
            f"success_episodes={success_episodes}, total_steps={total_steps}"
        )
    finally:
        env.close()
