"""OpenPI websocket client policy adapter for LeHome evaluation."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

import numpy as np
from typing_extensions import override

from .base_policy import BasePolicy
from .registry import PolicyRegistry


_CHUNK_METADATA_KEYS = (
    "policy_latent",
    "A_final",
    "base_action",
    "delta_action",
    "scaled_delta_action",
    "delta_mean",
    "delta_std",
    "old_log_prob",
    "old_value",
    "entropy",
    "correction_scale",
    "value_coef",
    "entropy_coef",
    "delta_coef",
    "delta_l2",
)


def _get_obs_image(observation: Dict[str, np.ndarray], key: str) -> np.ndarray:
    """Get image from observation dict with compatibility aliases."""
    aliases = [key]
    if key == "observation.images.top_rgb":
        aliases.extend(["observation.image.top_rgb", "observation.top_rgb"])
    elif key == "observation.images.left_rgb":
        aliases.extend(["observation.image.left_rgb", "observation.left_rgb"])
    elif key == "observation.images.right_rgb":
        aliases.extend(["observation.image.right_rgb", "observation.right_rgb"])

    for k in aliases:
        if k in observation:
            return np.asarray(observation[k], dtype=np.uint8)

    raise KeyError(
        f"Missing required image key. Tried aliases for '{key}': {aliases}. "
        f"Available keys: {list(observation.keys())}"
    )


@PolicyRegistry.register("openpi_ws")
class OpenPIWebsocketPolicy(BasePolicy):
    """Use OpenPI model served over websocket from a separate environment."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        task_description: str = "fold the garment on the table",
        time_analytics: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        try:
            from openpi_client.websocket_client_policy import WebsocketClientPolicy
        except Exception as e:
            raise ImportError(
                "openpi_client is required for openpi_ws policy. "
                "Install it in LeHome env with: "
                "pip install -e ~/LEHOME/lehome-openpi/packages/openpi-client"
            ) from e

        # model_path can be used as websocket URI, e.g. ws://127.0.0.1:8000
        if model_path and str(model_path).startswith("ws://"):
            host_uri = str(model_path)
            self._client = WebsocketClientPolicy(host=host_uri)
        else:
            host = os.getenv("OPENPI_WS_HOST", "127.0.0.1")
            port = int(os.getenv("OPENPI_WS_PORT", "8000"))
            self._client = WebsocketClientPolicy(host=host, port=port)

        self._task_description = task_description
        self._pending_actions: Optional[np.ndarray] = None
        self._pending_idx: int = 0
        self._action_dim = 12
        self._last_chunk_info: Dict[str, Any] | None = None
        self._chunk_counter: int = 0
        self._time_analytics = bool(time_analytics)

    def reset(self) -> None:
        self._pending_actions = None
        self._pending_idx = 0
        self._last_chunk_info = None
        self._chunk_counter = 0

    def _next_action_from_chunk(self, chunk: np.ndarray) -> np.ndarray:
        if chunk.ndim == 1:
            actions = chunk.reshape(1, -1)
        elif chunk.ndim == 2:
            actions = chunk
        else:
            raise ValueError(f"Unexpected OpenPI action chunk shape: {chunk.shape}")

        self._pending_actions = actions.astype(np.float32, copy=False)
        self._pending_idx = 0
        action = self._pending_actions[self._pending_idx]
        self._pending_idx += 1
        return action

    @override
    def consume_last_chunk_info(self) -> Dict[str, Any] | None:
        chunk_info = self._last_chunk_info
        self._last_chunk_info = None
        return chunk_info

    def select_action(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        # Reuse action chunk until exhausted.
        if self._pending_actions is not None and self._pending_idx < len(self._pending_actions):
            action = self._pending_actions[self._pending_idx]
            self._pending_idx += 1
            return np.asarray(action, dtype=np.float32).reshape(-1)

        payload_start = time.perf_counter()
        state = np.asarray(observation["observation.state"], dtype=np.float32)
        if state.ndim != 1:
            state = state.reshape(-1)

        obs = {
            "observation/top_rgb": _get_obs_image(observation, "observation.images.top_rgb"),
            "observation/left_rgb": _get_obs_image(observation, "observation.images.left_rgb"),
            "observation/right_rgb": _get_obs_image(observation, "observation.images.right_rgb"),
            "observation/state": state.astype(np.float32),
            "prompt": self._task_description,
        }
        payload_prep_sec = time.perf_counter() - payload_start

        infer_start = time.perf_counter()
        result = self._client.infer(obs)
        infer_call_sec = time.perf_counter() - infer_start
        if "actions" not in result:
            raise KeyError(f"Server response missing 'actions'. Keys: {list(result.keys())}")

        process_start = time.perf_counter()
        chunk = np.asarray(result["actions"], dtype=np.float32)
        if chunk.ndim == 1:
            chunk = chunk.reshape(1, -1)
        elif chunk.ndim != 2:
            raise ValueError(f"Unexpected OpenPI action chunk shape: {chunk.shape}")

        chunk_info: Dict[str, np.ndarray] = {
            "chunk_index": np.asarray(self._chunk_counter, dtype=np.int64),
            "actions": chunk.astype(np.float32, copy=True),
        }
        for key in _CHUNK_METADATA_KEYS:
            if key in result:
                chunk_info[key] = np.asarray(result[key], dtype=np.float32)
        if self._time_analytics:
            chunk_info["time_analytics"] = {
                "client_payload_prep_ms": float(payload_prep_sec * 1000.0),
                "client_infer_call_ms": float(infer_call_sec * 1000.0),
                "client_response_process_ms": float((time.perf_counter() - process_start) * 1000.0),
                "chunk_horizon": int(chunk.shape[0]),
                "server_timing": dict(result.get("server_timing", {})),
                "policy_timing": dict(result.get("policy_timing", {})),
            }
        self._last_chunk_info = chunk_info
        self._chunk_counter += 1

        action = self._next_action_from_chunk(chunk)
        action = action.reshape(-1)
        if action.size != self._action_dim:
            raise ValueError(
                f"OpenPI action dim mismatch: got {action.size}, expected {self._action_dim}"
            )
        return action
