#!/usr/bin/env python3
"""
Replay episode JSON in Isaac Sim and append EE poses read directly from simulation.

This script steps the environment with dataset actions, reads observation.state each
timestep, computes FK EE poses from that state, and also records direct EE poses from
articulation body states.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import multiprocessing
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)


SINGLE_ARM_HOME_POSITION = np.array(
    [-1.0363, -1.7135, 1.4979, 1.0534, -0.085, -0.01176], dtype=np.float32
)
LEFT_ARM_HOME_POSITION = np.array(
    [-1.2363, -1.7135, 1.4979, 1.0534, -0.085, -0.01176], dtype=np.float32
)
RIGHT_ARM_HOME_POSITION = np.array(
    [1.2363, -1.7135, 1.4979, 1.0534, -0.085, -0.01176], dtype=np.float32
)
DUAL_ARM_HOME_POSITION = np.concatenate([LEFT_ARM_HOME_POSITION, RIGHT_ARM_HOME_POSITION])
DEFAULT_DATASET_JOINT_ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def _fmt(x: float) -> float:
    return float(f"{x:.12g}")


def _mat_from_json(rows: list[list[float]]) -> np.ndarray:
    arr = np.array(rows, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got shape={arr.shape}")
    return arr


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero vector.")
    return v / n


def _axis_angle_rot(axis: np.ndarray, q_rad: float) -> np.ndarray:
    u = _normalize(axis.astype(np.float64))
    ux, uy, uz = u
    c = math.cos(q_rad)
    s = math.sin(q_rad)
    v = 1.0 - c
    return np.array(
        [
            [ux * ux * v + c, ux * uy * v - uz * s, ux * uz * v + uy * s],
            [uy * ux * v + uz * s, uy * uy * v + c, uy * uz * v - ux * s],
            [uz * ux * v - uy * s, uz * uy * v + ux * s, uz * uz * v + c],
        ],
        dtype=np.float64,
    )


def _motion_matrix(joint_type: str, axis_joint: list[float], q_rad: float) -> np.ndarray:
    jt = (joint_type or "").lower()
    axis = np.array(axis_joint if axis_joint else [0.0, 0.0, 1.0], dtype=np.float64)
    if np.linalg.norm(axis) < 1e-12:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    T = np.eye(4, dtype=np.float64)
    if jt == "revolute":
        T[:3, :3] = _axis_angle_rot(axis, q_rad)
    elif jt == "prismatic":
        T[:3, 3] = _normalize(axis) * q_rad
    return T


def _rot_to_quat_xyzw(R: np.ndarray) -> list[float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S

    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    q = q / n
    return [_fmt(float(v)) for v in q.tolist()]


def _quat_xyzw_to_order(quat_xyzw: list[float], quat_order: str) -> list[float]:
    if quat_order == "xyzw":
        return [_fmt(float(v)) for v in quat_xyzw]
    if quat_order == "wxyz":
        return [_fmt(float(v)) for v in [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]]
    raise ValueError(f"Unsupported quat_order: {quat_order}")


def _quat_to_xyzw(quat: list[float], quat_order: str) -> list[float]:
    if quat_order == "xyzw":
        return [float(v) for v in quat]
    if quat_order == "wxyz":
        return [float(quat[1]), float(quat[2]), float(quat[3]), float(quat[0])]
    raise ValueError(f"Unsupported quat_order: {quat_order}")


def _quat_reorder(quat: list[float], in_order: str, out_order: str) -> list[float]:
    if len(quat) != 4:
        raise ValueError(f"Expected 4D quaternion, got {quat}")
    quat_xyzw = _quat_to_xyzw(quat, in_order)
    return _quat_xyzw_to_order(quat_xyzw, out_order)


def _compute_ee_transform(
    T_world_base: np.ndarray,
    chain_joint_names: list[str],
    joint_transforms: dict[str, dict[str, Any]],
    joint_name_to_q: dict[str, float],
) -> np.ndarray:
    T = T_world_base.copy()
    for jn in chain_joint_names:
        rec = joint_transforms[jn]
        T_parent_joint = _mat_from_json(rec["T_parent_joint_static"])
        T_joint_child = _mat_from_json(rec["T_joint_child_static"])
        axis_joint = rec.get("axis_joint_frame", [0.0, 0.0, 1.0])
        q = float(joint_name_to_q[jn])
        T_motion = _motion_matrix(str(rec.get("type", "revolute")), axis_joint, q)
        T = T @ T_parent_joint @ T_motion @ T_joint_child
    return T


def _pose8_from_transform(T_world_ee: np.ndarray, gripper: float, quat_order: str) -> list[float]:
    pos = [_fmt(float(v)) for v in T_world_ee[:3, 3].tolist()]
    quat_xyzw = _rot_to_quat_xyzw(T_world_ee[:3, :3])
    quat_out = _quat_xyzw_to_order(quat_xyzw, quat_order)
    return pos + quat_out + [_fmt(float(gripper))]


def _launch_app_from_args(args: argparse.Namespace):
    from isaaclab.app import AppLauncher

    args.kit_args = (
        "--/log/level=error --/log/fileLogLevel=error --/log/outputStreamLevel=error"
    )
    app_launcher = AppLauncher(vars(args))
    return app_launcher.app


def _close_app(simulation_app) -> None:
    simulation_app.close()


def _stabilize_garment_after_reset(
    env: Any,
    args: argparse.Namespace,
    num_steps: int = 20,
) -> None:
    if num_steps <= 0:
        return
    is_bimanual = "Bi" in args.task or "bi" in args.task.lower()
    try:
        initial_obs = env._get_observations()
        if "observation.state" in initial_obs:
            action_dim = int(_as_numpy(initial_obs["observation.state"]).reshape(-1).size)
        else:
            action_dim = 12 if is_bimanual else 6
    except Exception:
        action_dim = 12 if is_bimanual else 6

    home_joints = DUAL_ARM_HOME_POSITION if is_bimanual else SINGLE_ARM_HOME_POSITION
    if len(home_joints) != action_dim:
        home_action = torch.zeros(1, action_dim, dtype=torch.float32, device=env.device)
    else:
        home_action = torch.from_numpy(home_joints).float().to(env.device).unsqueeze(0)

    for _ in range(num_steps):
        env.step(home_action)


def _parse_initial_pose_values(pose_str: str) -> list[float]:
    return [float(v.strip()) for v in pose_str.split(",") if v.strip()]


def _build_initial_pose(args: argparse.Namespace) -> dict[str, list[float]] | None:
    if args.object_initial_pose is None:
        return None
    pose_values = _parse_initial_pose_values(args.object_initial_pose)
    if len(pose_values) != 6:
        raise ValueError(
            "object_initial_pose must have 6 comma-separated values: x,y,z,roll,pitch,yaw"
        )
    return {"Garment": pose_values}


def _basic_validate_args(args: argparse.Namespace) -> None:
    episode_path = Path(args.episode_json)
    if not episode_path.exists():
        raise FileNotFoundError(f"Episode json not found: {episode_path}")
    fk_path = Path(args.fk_json)
    if not fk_path.exists():
        raise FileNotFoundError(f"FK json not found: {fk_path}")
    if args.start_frame < 0:
        raise ValueError(f"start_frame must be >= 0, got {args.start_frame}")
    if args.end_frame is not None and args.end_frame <= args.start_frame:
        raise ValueError(
            f"end_frame ({args.end_frame}) must be > start_frame ({args.start_frame})"
        )
    if args.step_hz < 0:
        raise ValueError(f"step_hz must be >= 0, got {args.step_hz}")
    out_path = Path(args.out_json).expanduser().resolve()
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        test_path = out_path.parent / ".write_test.tmp"
        test_path.write_text("", encoding="utf-8")
        test_path.unlink(missing_ok=True)
    except Exception as exc:
        raise PermissionError(
            f"Cannot write output file to '{out_path}'. "
            f"Please use a writable --out-json path or fix directory permissions."
        ) from exc
    if args.state_unit not in {"rad", "deg"}:
        raise ValueError(f"state_unit must be one of: rad, deg, got {args.state_unit}")
    if args.fk_quat_order not in {"xyzw", "wxyz"}:
        raise ValueError(f"fk_quat_order must be one of: xyzw, wxyz, got {args.fk_quat_order}")
    if args.sim_quat_order_in not in {"xyzw", "wxyz"}:
        raise ValueError(
            f"sim_quat_order_in must be one of: xyzw, wxyz, got {args.sim_quat_order_in}"
        )
    if args.sim_quat_order_out not in {"xyzw", "wxyz"}:
        raise ValueError(
            f"sim_quat_order_out must be one of: xyzw, wxyz, got {args.sim_quat_order_out}"
        )


def _is_probably_non_isaac_pxr(pxr_file: str | None) -> bool:
    if not pxr_file:
        return False
    p = pxr_file.lower().replace("\\", "/")
    isaac_markers = ["isaac", "isaacsim", "/ov/pkg/", "/kit/python/"]
    if any(m in p for m in isaac_markers):
        return False
    # Heuristic: normal pip venv/conda site-packages path.
    if "site-packages/pxr" in p:
        return True
    return False


def _ensure_isaac_builtin_pxr(allow_pip_pxr: bool = False) -> str:
    # Do not force unload/reload of compiled USD module; just inspect current import.
    if "pxr" in sys.modules:
        pxr = sys.modules["pxr"]
    else:
        pxr = importlib.import_module("pxr")
    pxr_file = getattr(pxr, "__file__", None)
    pxr_file_str = str(pxr_file) if pxr_file else "<unknown>"
    print(f"[INFO] pxr resolved from: {pxr_file_str}")
    if (not allow_pip_pxr) and _is_probably_non_isaac_pxr(pxr_file_str):
        raise RuntimeError(
            "pxr appears to be loaded from non-Isaac site-packages. "
            "This can conflict with Isaac Sim.\n"
            "Use Isaac's python/runtime, uninstall pip usd-core in that env, "
            "or pass --allow-pip-pxr to bypass this guard."
        )
    return pxr_file_str


def _extract_episode_frames(data: Any, src_label: str = "episode_json") -> list[dict[str, Any]]:
    if isinstance(data, list):
        if not data:
            raise ValueError(f"Episode json is empty: {src_label}")
        for i, frame in enumerate(data):
            if not isinstance(frame, dict):
                raise ValueError(f"Frame {i} is not a dict/object.")
        return data

    if isinstance(data, dict) and isinstance(data.get("frames"), list):
        frames = data["frames"]
        if not frames:
            raise ValueError(f"Episode json 'frames' is empty: {src_label}")
        return frames

    raise ValueError(
        f"Unsupported episode format: {src_label}. Expected list[dict] or dict with 'frames'."
    )


def _to_action_tensor(frame: dict[str, Any], action_key: str, device: str) -> torch.Tensor:
    action = _action_vec_from_frame(frame, action_key).astype(np.float32, copy=False)
    return torch.from_numpy(action).to(device).unsqueeze(0)


def _action_vec_from_frame(frame: dict[str, Any], action_key: str) -> np.ndarray:
    if action_key not in frame:
        raise KeyError(
            f"Frame missing action key '{action_key}'. Keys: {list(frame.keys())}"
        )
    action = np.asarray(frame[action_key], dtype=np.float64).reshape(-1)
    if action.size == 0:
        raise ValueError("Action is empty.")
    return action


def _action_vec_to_tensor(action_vec: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.asarray(action_vec, dtype=np.float32)).to(device).unsqueeze(0)


def _get_tensor_from_data(data_obj: Any, candidates: list[str]) -> Any | None:
    for name in candidates:
        if hasattr(data_obj, name):
            return getattr(data_obj, name)
    return None


def _as_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _obs_state_to_vec(obs: dict[str, Any], state_key: str) -> np.ndarray:
    if state_key not in obs:
        raise KeyError(f"Observation missing '{state_key}'. Keys: {list(obs.keys())}")
    arr = _as_numpy(obs[state_key])
    if arr.ndim == 0:
        return np.asarray([float(arr)], dtype=np.float64)
    if arr.ndim == 1:
        return np.asarray(arr, dtype=np.float64).reshape(-1)
    return np.asarray(arr[0], dtype=np.float64).reshape(-1)


def _get_body_names(arm_obj: Any) -> list[str]:
    # Try common locations across Isaac Lab versions.
    for owner in [arm_obj, getattr(arm_obj, "data", None)]:
        if owner is None:
            continue
        for name_attr in ["body_names", "link_names", "body_link_names"]:
            if hasattr(owner, name_attr):
                names = getattr(owner, name_attr)
                if names is not None:
                    return [str(n) for n in names]
    return []


def _resolve_ee_body_index(arm_obj: Any, ee_body_name: str) -> tuple[int, str]:
    # First try helper methods on articulation.
    for method_name in ["find_bodies", "find_links"]:
        if hasattr(arm_obj, method_name):
            method = getattr(arm_obj, method_name)
            try:
                out = method(ee_body_name)
                if isinstance(out, tuple) and len(out) >= 1:
                    ids = out[0]
                else:
                    ids = out
                if ids is not None and len(ids) > 0:
                    return int(ids[0]), f"{method_name}:{ee_body_name}"
            except Exception:
                pass

    # Then try explicit body names list.
    names = _get_body_names(arm_obj)
    if names:
        # exact match
        for i, n in enumerate(names):
            if n == ee_body_name:
                return i, f"body_names_exact:{ee_body_name}"
        # suffix match, useful for prim-path-like names
        for i, n in enumerate(names):
            if n.endswith("/" + ee_body_name) or n.split("/")[-1] == ee_body_name:
                return i, f"body_names_suffix:{n}"

    # Fallback: last body index (often tool/jaw in this setup).
    pos_t = _get_tensor_from_data(
        arm_obj.data, ["body_link_pos_w", "body_pos_w", "body_state_w", "body_link_state_w"]
    )
    if pos_t is None:
        raise RuntimeError("Cannot resolve EE body index; no body tensors found on articulation data.")
    arr = _as_numpy(pos_t)
    if arr.ndim == 3:
        return int(arr.shape[1] - 1), "fallback_last_body_index"
    if arr.ndim == 2:
        return int(arr.shape[0] - 1), "fallback_last_body_index"
    raise RuntimeError(f"Unsupported body tensor shape for EE index resolution: {arr.shape}")


def _resolve_gripper_joint_index(arm_obj: Any, default_idx: int = 5) -> int:
    for owner in [arm_obj, getattr(arm_obj, "data", None)]:
        if owner is None:
            continue
        if hasattr(owner, "joint_names"):
            names = [str(n) for n in getattr(owner, "joint_names")]
            for i, n in enumerate(names):
                if n == "gripper":
                    return i
    return default_idx


def _read_ee_pose_from_sim(
    arm_obj: Any,
    ee_idx: int,
    gripper_idx: int,
    sim_quat_order_in: str,
    sim_quat_order_out: str,
) -> tuple[list[float], np.ndarray, np.ndarray]:
    data = arm_obj.data

    pos_t = _get_tensor_from_data(data, ["body_link_pos_w", "body_pos_w"])
    quat_t = _get_tensor_from_data(data, ["body_link_quat_w", "body_quat_w"])

    pos = None
    quat = None

    if pos_t is not None:
        pos_arr = _as_numpy(pos_t)
        if pos_arr.ndim == 3:
            pos = pos_arr[0, ee_idx, :3]
        elif pos_arr.ndim == 2:
            pos = pos_arr[ee_idx, :3]

    if quat_t is not None:
        quat_arr = _as_numpy(quat_t)
        if quat_arr.ndim == 3:
            quat = quat_arr[0, ee_idx, :4]
        elif quat_arr.ndim == 2:
            quat = quat_arr[ee_idx, :4]

    # Fallback from packed state tensor.
    if pos is None or quat is None:
        state_t = _get_tensor_from_data(data, ["body_state_w", "body_link_state_w"])
        if state_t is None:
            raise RuntimeError("No body pose tensors found for EE readout from sim.")
        state_arr = _as_numpy(state_t)
        if state_arr.ndim == 3:
            state = state_arr[0, ee_idx]
        elif state_arr.ndim == 2:
            state = state_arr[ee_idx]
        else:
            raise RuntimeError(f"Unsupported body state shape: {state_arr.shape}")
        # Convention in Isaac tensors is typically [pos(3), quat(4), ...]
        pos = state[:3] if pos is None else pos
        quat = state[3:7] if quat is None else quat

    joint_pos = _as_numpy(data.joint_pos)
    if joint_pos.ndim == 2:
        gripper = float(joint_pos[0, gripper_idx])
    elif joint_pos.ndim == 1:
        gripper = float(joint_pos[gripper_idx])
    else:
        raise RuntimeError(f"Unsupported joint_pos shape: {joint_pos.shape}")

    quat_raw = np.asarray(quat, dtype=np.float64)
    quat_reordered = np.asarray(
        _quat_reorder(quat_raw.tolist(), sim_quat_order_in, sim_quat_order_out),
        dtype=np.float64,
    )
    pose8 = (
        [_fmt(float(v)) for v in pos.tolist()]
        + [_fmt(float(v)) for v in quat_reordered.tolist()]
        + [_fmt(gripper)]
    )
    return pose8, quat_raw, quat_reordered


def _compute_fk_ee_from_state(
    state_vec: np.ndarray,
    fk_data: dict[str, Any],
    dataset_joint_order: list[str],
    state_unit: str,
    fk_quat_order: str,
) -> tuple[list[float], list[float]]:
    chain_joint_names = list(fk_data["ordered_chains"]["ordered_joint_names_to_ee"])
    if len(chain_joint_names) not in {5, 6}:
        raise ValueError(
            f"Expected 5 or 6 actuated joints in chain-to-EE for SO101, got {len(chain_joint_names)}"
        )

    if state_vec.size < 12:
        raise ValueError(f"observation.state has {state_vec.size} values, expected at least 12")

    T_world_base_left = _mat_from_json(fk_data["base_setup"]["left_arm_base_world"]["T_world_base"])
    T_world_base_right = _mat_from_json(fk_data["base_setup"]["right_arm_base_world"]["T_world_base"])
    joint_transforms = dict(fk_data["joint_transforms"])

    name_to_idx = {name: i for i, name in enumerate(dataset_joint_order)}
    missing_names = [n for n in chain_joint_names + ["gripper"] if n not in name_to_idx]
    if missing_names:
        raise ValueError(
            f"dataset_joint_order missing required names: {missing_names}. "
            f"Got: {dataset_joint_order}"
        )

    left_state = np.asarray(state_vec[:6], dtype=np.float64).copy()
    right_state = np.asarray(state_vec[6:12], dtype=np.float64).copy()
    if state_unit == "deg":
        left_state = np.deg2rad(left_state)
        right_state = np.deg2rad(right_state)

    left_map = {n: float(left_state[name_to_idx[n]]) for n in chain_joint_names}
    right_map = {n: float(right_state[name_to_idx[n]]) for n in chain_joint_names}
    left_gripper = float(left_state[name_to_idx["gripper"]])
    right_gripper = float(right_state[name_to_idx["gripper"]])

    T_left = _compute_ee_transform(T_world_base_left, chain_joint_names, joint_transforms, left_map)
    T_right = _compute_ee_transform(T_world_base_right, chain_joint_names, joint_transforms, right_map)
    return (
        _pose8_from_transform(T_left, left_gripper, fk_quat_order),
        _pose8_from_transform(T_right, right_gripper, fk_quat_order),
    )


def _augment_frames_with_sim_ee(
    env: Any,
    frames: list[dict[str, Any]],
    args: argparse.Namespace,
    fk_data: dict[str, Any],
    dataset_joint_order: list[str],
) -> list[dict[str, Any]]:
    device = getattr(args, "device", "cpu")
    start_idx = args.start_frame
    end_idx = len(frames) if args.end_frame is None else min(args.end_frame, len(frames))

    obs = env._get_observations()
    initial_state = _obs_state_to_vec(obs, args.state_key)
    expected_action_dim = int(initial_state.size)

    left_arm = env.left_arm
    right_arm = env.right_arm
    left_ee_idx, left_ee_resolve_mode = _resolve_ee_body_index(left_arm, args.ee_body_name)
    right_ee_idx, right_ee_resolve_mode = _resolve_ee_body_index(right_arm, args.ee_body_name)
    left_gripper_idx = _resolve_gripper_joint_index(left_arm)
    right_gripper_idx = _resolve_gripper_joint_index(right_arm)

    if left_ee_resolve_mode == "fallback_last_body_index":
        print(
            f"[WARN] Left arm EE body '{args.ee_body_name}' not found; "
            f"using fallback last body index {left_ee_idx}."
        )
    else:
        print(
            f"[INFO] Left arm EE body '{args.ee_body_name}' resolved to index {left_ee_idx} "
            f"via {left_ee_resolve_mode}."
        )

    if right_ee_resolve_mode == "fallback_last_body_index":
        print(
            f"[WARN] Right arm EE body '{args.ee_body_name}' not found; "
            f"using fallback last body index {right_ee_idx}."
        )
    else:
        print(
            f"[INFO] Right arm EE body '{args.ee_body_name}' resolved to index {right_ee_idx} "
            f"via {right_ee_resolve_mode}."
        )

    out_frames = [dict(f) for f in frames]

    # Bring sim to the requested start frame by replaying preceding actions.
    for idx in range(start_idx):
        action_tensor = _to_action_tensor(frames[idx], args.action_key, device)
        if action_tensor.shape[1] != expected_action_dim:
            raise ValueError(
                f"Action dim mismatch at warmup frame {idx}: got {action_tensor.shape[1]}, expected {expected_action_dim}."
            )
        env.step(action_tensor)
        obs = env._get_observations()

    for idx in range(start_idx, end_idx):
        state_vec = _obs_state_to_vec(obs, args.state_key)
        if state_vec.size != expected_action_dim:
            raise ValueError(
                f"observation.state dim mismatch at frame {idx}: got {state_vec.size}, expected {expected_action_dim}."
            )
        action_vec = _action_vec_from_frame(frames[idx], args.action_key)
        if action_vec.size != expected_action_dim:
            raise ValueError(
                f"Action dim mismatch at frame {idx}: got {action_vec.size}, expected {expected_action_dim}."
            )

        left_fk_pose8, right_fk_pose8 = _compute_fk_ee_from_state(
            state_vec=state_vec,
            fk_data=fk_data,
            dataset_joint_order=dataset_joint_order,
            state_unit=args.state_unit,
            fk_quat_order=args.fk_quat_order,
        )
        left_action_fk_pose8, right_action_fk_pose8 = _compute_fk_ee_from_state(
            state_vec=action_vec,
            fk_data=fk_data,
            dataset_joint_order=dataset_joint_order,
            state_unit=args.state_unit,
            fk_quat_order=args.fk_quat_order,
        )

        # EE pose read directly from sim at the same pre-action state.
        left_pose8, left_quat_raw, left_quat_out = _read_ee_pose_from_sim(
            left_arm,
            left_ee_idx,
            left_gripper_idx,
            args.sim_quat_order_in,
            args.sim_quat_order_out,
        )
        right_pose8, right_quat_raw, right_quat_out = _read_ee_pose_from_sim(
            right_arm,
            right_ee_idx,
            right_gripper_idx,
            args.sim_quat_order_in,
            args.sim_quat_order_out,
        )
        combined16 = left_pose8 + right_pose8

        out_frames[idx]["observation.state_sim"] = [_fmt(float(v)) for v in state_vec.tolist()]
        out_frames[idx]["observation.ee_pose_fk_state.left"] = left_fk_pose8
        out_frames[idx]["observation.ee_pose_fk_state.right"] = right_fk_pose8
        out_frames[idx]["observation.ee_pose_fk_state"] = left_fk_pose8 + right_fk_pose8
        out_frames[idx]["action.ee_pose_fk.left"] = left_action_fk_pose8
        out_frames[idx]["action.ee_pose_fk.right"] = right_action_fk_pose8
        out_frames[idx]["action.ee_pose_fk"] = left_action_fk_pose8 + right_action_fk_pose8

        # Append EE values read directly from sim.
        out_frames[idx]["observation.ee_pose_sim"] = combined16
        out_frames[idx]["observation.ee_pose_sim.left"] = left_pose8
        out_frames[idx]["observation.ee_pose_sim.right"] = right_pose8
        out_frames[idx]["observation.ee_pose_sim_meta"] = {
            "read_phase": "pre_action_step",
            "state_key_used": args.state_key,
            "fk_quat_order_output": args.fk_quat_order,
            "ee_body_name": args.ee_body_name,
            "left_body_index": int(left_ee_idx),
            "right_body_index": int(right_ee_idx),
            "left_ee_resolve_mode": left_ee_resolve_mode,
            "right_ee_resolve_mode": right_ee_resolve_mode,
            "left_gripper_joint_index": int(left_gripper_idx),
            "right_gripper_joint_index": int(right_gripper_idx),
            "quat_order_input_from_sim_tensor": args.sim_quat_order_in,
            "quat_order_output": args.sim_quat_order_out,
            "left_quat_raw_example": [_fmt(float(v)) for v in left_quat_raw.tolist()],
            "right_quat_raw_example": [_fmt(float(v)) for v in right_quat_raw.tolist()],
            "left_quat_output_example": [_fmt(float(v)) for v in left_quat_out.tolist()],
            "right_quat_output_example": [_fmt(float(v)) for v in right_quat_out.tolist()],
        }

        action_tensor = _action_vec_to_tensor(action_vec, device)

        env.step(action_tensor)
        obs = env._get_observations()

        progress = idx - start_idx + 1
        if progress % 50 == 0 or idx == end_idx - 1:
            print(f"[INFO] Replayed {progress}/{end_idx - start_idx} frames")

    return out_frames


def _build_parser() -> argparse.ArgumentParser:
    # AppLauncher args must be present for Isaac app startup.
    from isaaclab.app import AppLauncher

    isaac_args = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(isaac_args)

    parser = argparse.ArgumentParser(
        description="Replay episode JSON in Isaac Sim; use observation.state for FK EE and append direct sim EE.",
        parents=[isaac_args],
        conflict_handler="resolve",
    )
    parser.add_argument("--task", type=str, default="LeHome-BiSO101-Direct-Garment-v2")
    parser.add_argument(
        "--episode-json",
        type=str,
        default="Datasets/episode_200.json",
        help="Path to episode json (default: Datasets/episode_200.json).",
    )
    parser.add_argument("--action-key", type=str, default="action")
    parser.add_argument(
        "--state-key",
        type=str,
        default="observation.state",
        help="Observation key containing per-frame joint states used for FK alignment.",
    )
    parser.add_argument(
        "--fk-json",
        type=str,
        default="dik_solver_workflow/output/fk_from_usd_common.json",
        help="Path to fk_from_usd_common.json used for state->EE FK.",
    )
    parser.add_argument(
        "--state-unit",
        type=str,
        default="rad",
        choices=["rad", "deg"],
        help="Unit of observation.state values used in FK computation.",
    )
    parser.add_argument(
        "--dataset-joint-order",
        type=str,
        default=",".join(DEFAULT_DATASET_JOINT_ORDER),
        help=(
            "Comma-separated per-arm order for observation.state vectors. "
            "Default: shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper"
        ),
    )
    parser.add_argument(
        "--fk-quat-order",
        type=str,
        default="wxyz",
        choices=["xyzw", "wxyz"],
        help="Quaternion order for observation.ee_pose_fk_state output.",
    )
    parser.add_argument(
        "--sim-quat-order-in",
        type=str,
        default="wxyz",
        choices=["xyzw", "wxyz"],
        help="Quaternion order in raw Isaac body quaternion tensors.",
    )
    parser.add_argument(
        "--sim-quat-order-out",
        type=str,
        default="wxyz",
        choices=["xyzw", "wxyz"],
        help="Quaternion order stored in observation.ee_pose_sim outputs.",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--step-hz", type=int, default=60)
    parser.add_argument("--task-description", type=str, default="fold the garment on the table")
    parser.add_argument(
        "--garment-name",
        type=str,
        default="Top_Long_Seen_0",
        help="Garment asset name for env initialization.",
    )
    parser.add_argument("--garment-version", type=str, default="Release")
    parser.add_argument(
        "--garment-cfg-base-path",
        type=str,
        default="Assets/objects/Challenge_Garment",
    )
    parser.add_argument(
        "--particle-cfg-path",
        type=str,
        default="source/lehome/lehome/tasks/bedroom/config_file/particle_garment_cfg.yaml",
    )
    parser.add_argument("--object-initial-pose", type=str, default=None)
    parser.add_argument(
        "--ee-body-name",
        type=str,
        default="gripper",
        help="Body/link name to read as end-effector from sim.",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default="dik_solver_workflow/output/episode_200_with_sim_ee.json",
        help="Output path for augmented json.",
    )
    parser.add_argument(
        "--allow-pip-pxr",
        action="store_true",
        default=False,
        help="Bypass guard and allow pxr loaded from non-Isaac site-packages.",
    )
    return parser


def main() -> None:
    try:
        from isaaclab.app import AppLauncher  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Isaac Sim / Isaac Lab imports failed. Run this script in the Isaac Sim environment."
        ) from exc

    parser = _build_parser()
    args = parser.parse_args()

    # Backward-compat alias expected by existing validator/helper.
    args.episode_json = args.episode_json
    args.action_key = args.action_key
    args.state_key = args.state_key
    args.fk_json = args.fk_json
    args.state_unit = args.state_unit
    args.fk_quat_order = args.fk_quat_order
    args.sim_quat_order_in = args.sim_quat_order_in
    args.sim_quat_order_out = args.sim_quat_order_out
    args.dataset_joint_order = args.dataset_joint_order
    args.start_frame = args.start_frame
    args.end_frame = args.end_frame
    args.step_hz = args.step_hz
    args.object_initial_pose = args.object_initial_pose

    _basic_validate_args(args)

    dataset_joint_order = [s.strip() for s in args.dataset_joint_order.split(",") if s.strip()]
    if len(dataset_joint_order) != 6:
        raise ValueError(
            f"dataset_joint_order must contain 6 names per arm, got {len(dataset_joint_order)}."
        )

    simulation_app = _launch_app_from_args(args)
    try:
        # Import task and env modules only AFTER SimulationApp startup so pxr resolves from Isaac runtime.
        _ensure_isaac_builtin_pxr(allow_pip_pxr=bool(args.allow_pip_pxr))

        import gymnasium as gym
        from isaaclab.envs import DirectRLEnv
        from isaaclab_tasks.utils import parse_env_cfg
        import lehome.tasks.bedroom  # noqa: F401

        episode_path = Path(args.episode_json).resolve()
        fk_path = Path(args.fk_json).resolve()
        out_path = Path(args.out_json).resolve()

        episode_obj = _load_json(episode_path)
        fk_data = _load_json(fk_path)
        frames = _extract_episode_frames(episode_obj, src_label=str(episode_path))
        if args.start_frame < 0:
            raise ValueError(f"start_frame must be >= 0, got {args.start_frame}")
        if args.start_frame >= len(frames):
            raise ValueError(f"start_frame ({args.start_frame}) out of range for {len(frames)} frames.")
        if args.end_frame is not None and args.end_frame <= args.start_frame:
            raise ValueError(
                f"end_frame ({args.end_frame}) must be > start_frame ({args.start_frame})"
            )

        device = getattr(args, "device", "cuda:0")
        env_cfg = parse_env_cfg(args.task, device=device)
        env_cfg.garment_name = args.garment_name
        env_cfg.garment_version = args.garment_version
        env_cfg.garment_cfg_base_path = args.garment_cfg_base_path
        env_cfg.particle_cfg_path = args.particle_cfg_path

        env: DirectRLEnv = gym.make(args.task, cfg=env_cfg).unwrapped
        try:
            env.initialize_obs()
            env.reset()

            initial_pose = _build_initial_pose(args)
            if initial_pose is not None:
                env.set_all_pose(initial_pose)

            _stabilize_garment_after_reset(env, args)

            augmented_frames = _augment_frames_with_sim_ee(
                env,
                frames,
                args,
                fk_data=fk_data,
                dataset_joint_order=dataset_joint_order,
            )
        finally:
            env.close()

        # Preserve the original JSON structure and append metadata field.
        if isinstance(episode_obj, list):
            out_payload: Any = augmented_frames
        else:
            out_payload = dict(episode_obj)
            out_payload["frames"] = augmented_frames

        # Keep explicit replay metadata in a side key when top-level is a dict.
        if isinstance(out_payload, dict):
            out_payload["sim_ee_append_meta"] = {
                "source_episode_json": str(episode_path),
                "fk_json": str(fk_path),
                "note": (
                    "For each frame: read current observation.state, compute FK EE from state, "
                    "compute FK EE from action (absolute joint values), read current direct sim EE, "
                    "then apply action to advance to next state."
                ),
                "ee_body_name": args.ee_body_name,
                "action_key": args.action_key,
                "state_key": args.state_key,
                "state_unit": args.state_unit,
                "fk_quat_order_output": args.fk_quat_order,
                "action_fk_output_keys": [
                    "action.ee_pose_fk.left",
                    "action.ee_pose_fk.right",
                    "action.ee_pose_fk",
                ],
                "sim_quat_order_input_from_sim_tensor": args.sim_quat_order_in,
                "sim_quat_order_output": args.sim_quat_order_out,
                "dataset_joint_order_per_arm": dataset_joint_order,
                "frame_range": [args.start_frame, args.end_frame],
            }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

        print(f"[OK] Wrote augmented episode with sim EE poses: {out_path}")
    finally:
        _close_app(simulation_app)


if __name__ == "__main__":
    main()
