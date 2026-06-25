"""Replay actions from an episode JSON and capture live world poses from Isaac Sim."""

from __future__ import annotations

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
    json_path = Path(args.episode_json)
    if not json_path.exists():
        raise FileNotFoundError(f"Episode json not found: {json_path}")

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

    if args.stabilize_steps < 0:
        raise ValueError(
            f"stabilize_steps must be >= 0, got {args.stabilize_steps}"
        )


def _parse_initial_pose_values(pose_str: str) -> List[float]:
    return [float(v.strip()) for v in pose_str.split(",") if v.strip()]


def _build_initial_pose(args: argparse.Namespace) -> Optional[Dict[str, List[float]]]:
    if args.object_initial_pose is None:
        return None
    pose_values = _parse_initial_pose_values(args.object_initial_pose)
    return {"Garment": pose_values}


def _load_episode_frames(json_path: Path) -> List[Dict[str, Any]]:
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
    if action_key not in frame:
        raise KeyError(
            f"Frame does not contain action key '{action_key}'. "
            f"Available keys: {list(frame.keys())}"
        )
    action_np = np.asarray(frame[action_key], dtype=np.float32).reshape(-1)
    if action_np.size == 0:
        raise ValueError("Action is empty in frame.")
    return torch.from_numpy(action_np).to(device).unsqueeze(0)


def _as_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x)


def _quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError(f"Expected xyzw quat with 4 values, got {q}")
    x, y, z, w = q.tolist()
    return np.array([w, x, y, z], dtype=np.float64)


def _quat_wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError(f"Expected wxyz quat with 4 values, got {q}")
    w, x, y, z = q.tolist()
    return np.array([x, y, z, w], dtype=np.float64)


def _rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _quat_xyzw_to_rot(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q_xyzw, dtype=np.float64).reshape(-1).tolist()
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _compose_T(pos_xyz: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _quat_xyzw_to_rot(quat_xyzw)
    T[:3, 3] = np.asarray(pos_xyz, dtype=np.float64).reshape(3)
    return T


def _read_top_camera_world_pose(camera_prim_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import omni.usd
    from pxr import Usd
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("USD stage is not available from omni.usd context.")

    prim = stage.GetPrimAtPath(camera_prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Top camera prim not found in stage: {camera_prim_path}")

    xformable = UsdGeom.Xformable(prim)
    M = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    T = np.array([[float(M[i][j]) for j in range(4)] for i in range(4)], dtype=np.float64)
    pos = T[:3, 3].copy()
    quat_wxyz = _rot_to_quat_wxyz(T[:3, :3])
    quat_xyzw = _quat_wxyz_to_xyzw(quat_wxyz)
    return pos, quat_xyzw, T


def _pose_payload(pos_xyz: np.ndarray, quat_xyzw: np.ndarray, T_world: np.ndarray) -> dict[str, Any]:
    return {
        "position_xyz_m": [float(v) for v in np.asarray(pos_xyz).reshape(3).tolist()],
        "orientation_quat_xyzw": [float(v) for v in np.asarray(quat_xyzw).reshape(4).tolist()],
        "orientation_quat_wxyz": [float(v) for v in _quat_xyzw_to_wxyz(quat_xyzw).tolist()],
        "T_world": [[float(v) for v in row] for row in T_world.tolist()],
    }


def replay_json_capture_world_pose(args: argparse.Namespace) -> None:
    _validate_args(args)

    json_path = Path(args.episode_json)
    frames = _load_episode_frames(json_path)
    device = getattr(args, "device", "cpu")

    start_idx = args.start_frame
    end_idx = len(frames) if args.end_frame is None else min(args.end_frame, len(frames))
    if start_idx >= len(frames):
        raise ValueError(
            f"start_frame ({start_idx}) out of range for {len(frames)} frames."
        )

    logger.info(f"Loaded {len(frames)} frames from: {json_path}")
    logger.info(f"Replaying frame range: [{start_idx}, {end_idx})")

    env_cfg = parse_env_cfg(args.task, device=device)
    env_cfg.garment_name = args.garment_name
    env_cfg.garment_version = args.garment_version
    env_cfg.garment_cfg_base_path = args.garment_cfg_base_path
    env_cfg.particle_cfg_path = args.particle_cfg_path

    logger.info(f"Creating environment: {args.task}")
    env: DirectRLEnv = gym.make(args.task, cfg=env_cfg).unwrapped
    rate_limiter = RateLimiter(args.step_hz) if args.step_hz > 0 else None

    captured_frames: list[dict[str, Any]] = []

    try:
        env.initialize_obs()
        env.reset()

        initial_pose = _build_initial_pose(args)
        if initial_pose is not None:
            env.set_all_pose(initial_pose)
            logger.info(f"Applied custom initial pose: {initial_pose['Garment']}")

        stabilize_garment_after_reset(env, args, num_steps=int(args.stabilize_steps))
        env.render()

        obs = env._get_observations()
        expected_action_dim = (
            len(obs["observation.state"]) if "observation.state" in obs else None
        )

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
            env.render()

            left_pos = _as_numpy(env.left_arm.data.root_pos_w)[0, :3]
            left_quat_xyzw = _as_numpy(env.left_arm.data.root_quat_w)[0, :4]
            T_left = _compose_T(left_pos, left_quat_xyzw)

            right_pos = _as_numpy(env.right_arm.data.root_pos_w)[0, :3]
            right_quat_xyzw = _as_numpy(env.right_arm.data.root_quat_w)[0, :4]
            T_right = _compose_T(right_pos, right_quat_xyzw)

            top_pos, top_quat_xyzw, T_top = _read_top_camera_world_pose(args.camera_prim_path)

            captured_frames.append(
                {
                    "replay_frame_index": int(idx),
                    "episode_frame_index": int(frames[idx].get("frame_index", idx)),
                    "left_robot_base": _pose_payload(left_pos, left_quat_xyzw, T_left),
                    "right_robot_base": _pose_payload(right_pos, right_quat_xyzw, T_right),
                    "top_camera": _pose_payload(top_pos, top_quat_xyzw, T_top),
                }
            )

            progress = idx - start_idx + 1
            if progress % 50 == 0 or idx == end_idx - 1:
                logger.info(f"Replayed/captured {progress}/{end_idx - start_idx} frames")

    finally:
        env.close()

    payload = {
        "metadata": {
            "task": args.task,
            "episode_json": str(json_path.resolve()),
            "action_key": args.action_key,
            "frame_range": {
                "start_frame_inclusive": int(start_idx),
                "end_frame_exclusive": int(end_idx),
            },
            "camera_prim_path": args.camera_prim_path,
            "frame": "world",
            "axis_convention": "Isaac Sim /World axes",
        },
        "frames": captured_frames,
    }

    out_path = Path(args.out_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(f"[OK] Wrote captured world poses JSON: {out_path}")
