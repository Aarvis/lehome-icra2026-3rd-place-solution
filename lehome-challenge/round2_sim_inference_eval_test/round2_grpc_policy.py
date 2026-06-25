"""Policy adapter for final Round 2 gRPC Docker images."""

from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict

import grpc
import numpy as np
from typing_extensions import override

from scripts.eval_policy.base_policy import BasePolicy
from scripts.eval_policy.registry import PolicyRegistry


_PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PKG_DIR))

import services_pb2
import services_pb2_grpc
from protocol import RemotePolicyConfig, TimedAction, TimedObservation


MOTOR_NAMES = [
    "left_shoulder_pan.pos",
    "left_shoulder_lift.pos",
    "left_elbow_flex.pos",
    "left_wrist_flex.pos",
    "left_wrist_roll.pos",
    "left_gripper.pos",
    "right_shoulder_pan.pos",
    "right_shoulder_lift.pos",
    "right_elbow_flex.pos",
    "right_wrist_flex.pos",
    "right_wrist_roll.pos",
    "right_gripper.pos",
]
ACTION_DIM = len(MOTOR_NAMES)

_TRANSFER_BEGIN = 1
_TRANSFER_END = 3


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _get_obs_image(observation: Dict[str, np.ndarray], key: str) -> np.ndarray:
    aliases = [key]
    if key == "observation.images.top_rgb":
        aliases.extend(["observation.image.top_rgb", "observation.top_rgb"])
    elif key == "observation.images.left_rgb":
        aliases.extend(["observation.image.left_rgb", "observation.left_rgb"])
    elif key == "observation.images.right_rgb":
        aliases.extend(["observation.image.right_rgb", "observation.right_rgb"])

    for alias in aliases:
        if alias in observation:
            image = np.asarray(observation[alias])
            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)
            return image
    raise KeyError(f"Missing image key for {key}; tried {aliases}; available={list(observation.keys())}")


def _obs_stream(payload: bytes):
    mid = len(payload) // 2
    yield services_pb2.Observation(transfer_state=_TRANSFER_BEGIN, data=payload[:mid])
    yield services_pb2.Observation(transfer_state=_TRANSFER_END, data=payload[mid:])


@PolicyRegistry.register("round2_grpc")
class Round2GrpcPolicy(BasePolicy):
    """Call a Round 2 AsyncInference gRPC policy server from LeHome sim eval.

    The sim env uses radians. The final Round 2 Docker image is tested at its
    external challenge boundary, which expects and returns degrees, so this
    adapter converts all 12 dimensions rad->deg before gRPC and deg->rad after.
    """

    def __init__(
        self,
        model_path: str | None = None,
        task_description: str = "fold the garment on the table",
        time_analytics: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.server_addr = str(model_path or os.environ.get("ROUND2_POLICY_SERVER_ADDR", "localhost:8080"))
        self.actions_per_chunk = int(os.environ.get("ROUND2_ACTIONS_PER_CHUNK", "5"))
        self.timeout_sec = float(os.environ.get("ROUND2_GRPC_TIMEOUT_SEC", "30"))
        self.convert_units = _env_bool("ROUND2_CONVERT_SIM_RAD_TO_DOCKER_DEG", True)
        self.task_description = task_description
        self.time_analytics = bool(time_analytics)

        self._pending_actions: np.ndarray | None = None
        self._pending_idx = 0
        self._timestep = 0
        self._chunk_counter = 0
        self._last_chunk_info: dict[str, Any] | None = None

        options = [
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ]
        self._channel = grpc.insecure_channel(self.server_addr, options=options)
        self._stub = services_pb2_grpc.AsyncInferenceStub(self._channel)
        self._handshake()
        print(
            "[Round2GrpcPolicy] Connected to "
            f"{self.server_addr} actions_per_chunk={self.actions_per_chunk} "
            f"convert_units={self.convert_units}"
        )

    def _handshake(self) -> None:
        self._stub.Ready(services_pb2.Empty(), timeout=self.timeout_sec)
        cfg = RemotePolicyConfig(
            policy_type="round2_sim_inference_eval_test",
            pretrained_name_or_path="round2-grpc://external",
            lerobot_features={},
            actions_per_chunk=self.actions_per_chunk,
            device="cuda",
        )
        self._stub.SendPolicyInstructions(
            services_pb2.PolicySetup(data=pickle.dumps(cfg)),
            timeout=self.timeout_sec,
        )

    def reset(self) -> None:
        self._pending_actions = None
        self._pending_idx = 0
        self._last_chunk_info = None
        # Re-send instructions so a restarted server or changed chunk size is caught early.
        self._handshake()

    def close(self) -> None:
        self._channel.close()

    @override
    def consume_last_chunk_info(self) -> Dict[str, Any] | None:
        info = self._last_chunk_info
        self._last_chunk_info = None
        return info

    def _make_round2_observation(self, observation: Dict[str, np.ndarray]) -> dict[str, Any]:
        state = np.asarray(observation["observation.state"], dtype=np.float32).reshape(-1)
        if state.size != ACTION_DIM:
            raise ValueError(f"Expected {ACTION_DIM}D sim state, got shape={state.shape}")
        state_for_server = np.rad2deg(state).astype(np.float32) if self.convert_units else state

        return {
            **{name: float(state_for_server[i]) for i, name in enumerate(MOTOR_NAMES)},
            "left_wrist": _get_obs_image(observation, "observation.images.left_rgb"),
            "right_wrist": _get_obs_image(observation, "observation.images.right_rgb"),
            "right_front": _get_obs_image(observation, "observation.images.top_rgb"),
            "task": self.task_description,
        }

    def _request_chunk(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        prep_start = time.perf_counter()
        server_obs = self._make_round2_observation(observation)
        payload = pickle.dumps(
            TimedObservation(
                timestamp=time.time(),
                timestep=self._timestep,
                observation=server_obs,
                must_go=True,
            )
        )
        payload_ms = (time.perf_counter() - prep_start) * 1000.0

        infer_start = time.perf_counter()
        self._stub.SendObservations(_obs_stream(payload), timeout=self.timeout_sec)
        response = self._stub.GetActions(services_pb2.Empty(), timeout=self.timeout_sec)
        infer_ms = (time.perf_counter() - infer_start) * 1000.0
        if not response.data:
            raise RuntimeError("Round 2 gRPC server returned empty action data")

        process_start = time.perf_counter()
        timed_actions: list[TimedAction] = pickle.loads(response.data)
        if not timed_actions:
            raise RuntimeError("Round 2 gRPC server returned zero actions")
        actions_boundary = np.stack(
            [np.asarray(item.get_action().detach().cpu().numpy(), dtype=np.float32) for item in timed_actions],
            axis=0,
        )
        if actions_boundary.ndim != 2 or actions_boundary.shape[1] != ACTION_DIM:
            raise ValueError(f"Expected action chunk shape (T,{ACTION_DIM}), got {actions_boundary.shape}")
        actions_sim = np.deg2rad(actions_boundary).astype(np.float32) if self.convert_units else actions_boundary
        process_ms = (time.perf_counter() - process_start) * 1000.0

        self._last_chunk_info = {
            "chunk_index": np.asarray(self._chunk_counter, dtype=np.int64),
            "actions": actions_sim.astype(np.float32, copy=True),
        }
        if self.time_analytics:
            self._last_chunk_info["time_analytics"] = {
                "client_payload_prep_ms": float(payload_ms),
                "client_infer_call_ms": float(infer_ms),
                "client_response_process_ms": float(process_ms),
                "chunk_horizon": int(actions_sim.shape[0]),
            }
        self._chunk_counter += 1
        self._timestep += int(actions_sim.shape[0])
        return actions_sim

    def select_action(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        if self._pending_actions is None or self._pending_idx >= len(self._pending_actions):
            self._pending_actions = self._request_chunk(observation)
            self._pending_idx = 0

        action = np.asarray(self._pending_actions[self._pending_idx], dtype=np.float32).reshape(-1)
        self._pending_idx += 1
        if action.size != ACTION_DIM:
            raise ValueError(f"Action dim mismatch: got {action.size}, expected {ACTION_DIM}")
        return action

