"""OpenPI policy adapter for LeHome evaluation."""

from __future__ import annotations

import os
import sys
from pathlib import Path
import time
from typing import Any, Dict, Optional
import urllib.parse

import numpy as np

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


def _resolve_checkpoint_dir(path_str: str) -> str:
    """Resolve checkpoint reference to a concrete directory.

    For remote URIs (e.g. `hf://...`, `gs://...`, `s3://...`), the value is
    returned unchanged and will be handled by OpenPI's downloader.
    """
    parsed = urllib.parse.urlparse(path_str)
    if parsed.scheme:
        return path_str

    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"OpenPI checkpoint path not found: {path}")

    if (path / "params").exists() or (path / "model.safetensors").exists():
        return path

    candidates = []
    for child in path.iterdir():
        if not child.is_dir():
            continue
        if (child / "params").exists() or (child / "model.safetensors").exists():
            step = int(child.name) if child.name.isdigit() else -1
            candidates.append((step, child))

    if not candidates:
        raise ValueError(
            f"No checkpoint step directory found under: {path}. "
            "Expected either <dir>/params, <dir>/model.safetensors, "
            "or child step dirs like <dir>/10000/params."
        )

    candidates.sort(key=lambda x: x[0])
    return str(candidates[-1][1])


def _ensure_openpi_importable(openpi_repo: Optional[str]) -> None:
    """Ensure `openpi` and `openpi_client` can be imported."""
    if openpi_repo is None:
        env_repo = os.getenv("OPENPI_REPO")
        if env_repo:
            openpi_repo = env_repo
        else:
            # .../LeHome-Challenge/lehome-challenge/scripts/eval_policy/openpi_policy.py
            # -> .../LeHome-Challenge/openpi
            openpi_repo = str(Path(__file__).resolve().parents[3] / "openpi")

    repo = Path(openpi_repo).expanduser().resolve()
    if not repo.exists():
        return

    src_dir = repo / "src"
    client_src_dir = repo / "packages" / "openpi-client" / "src"
    for p in (src_dir, client_src_dir):
        p_str = str(p)
        if p.exists() and p_str not in sys.path:
            sys.path.insert(0, p_str)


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


@PolicyRegistry.register("openpi")
class OpenPIPolicy(BasePolicy):
    """Run OpenPI checkpoint directly inside LeHome eval loop."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        task_description: str = "fold the garment on the table",
        config_name: str = "pi05_lehome_robot_finetune",
        openpi_repo: Optional[str] = None,
        time_analytics: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not model_path:
            raise ValueError("OpenPIPolicy requires --policy_path pointing to checkpoint.")
        config_name = os.getenv("OPENPI_CONFIG_NAME", config_name)

        _ensure_openpi_importable(openpi_repo)

        try:
            from openpi.policies import policy_config as _policy_config
            from openpi.training import config as _config
        except Exception as e:
            raise ImportError(
                "Failed to import OpenPI modules. "
                "Ensure OpenPI environment is installed, or set OPENPI_REPO "
                "to your OpenPI repo path."
            ) from e

        checkpoint_dir = _resolve_checkpoint_dir(model_path)
        train_config = _config.get_config(config_name)
        openpi_device = "cpu" if str(device).startswith("cpu") else "cuda"

        self._policy = _policy_config.create_trained_policy(
            train_config,
            str(checkpoint_dir),
            default_prompt=task_description,
            pytorch_device=openpi_device,
        )
        self._task_description = task_description
        self._action_dim = 12
        self._pending_actions: Optional[np.ndarray] = None
        self._pending_idx: int = 0
        self._last_chunk_info: Dict[str, Any] | None = None
        self._chunk_counter: int = 0
        self._time_analytics = bool(time_analytics)

    def reset(self) -> None:
        self._pending_actions = None
        self._pending_idx = 0
        self._last_chunk_info = None
        self._chunk_counter = 0

    def consume_last_chunk_info(self) -> Dict[str, Any] | None:
        chunk_info = self._last_chunk_info
        self._last_chunk_info = None
        return chunk_info

    def select_action(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        if self._pending_actions is not None and self._pending_idx < len(self._pending_actions):
            action = self._pending_actions[self._pending_idx]
            self._pending_idx += 1
            return np.asarray(action, dtype=np.float32).reshape(-1)

        payload_start = time.perf_counter()
        state = np.asarray(observation["observation.state"], dtype=np.float32)
        if state.ndim != 1:
            state = state.reshape(-1)

        openpi_obs = {
            "observation/top_rgb": _get_obs_image(observation, "observation.images.top_rgb"),
            "observation/left_rgb": _get_obs_image(observation, "observation.images.left_rgb"),
            "observation/right_rgb": _get_obs_image(observation, "observation.images.right_rgb"),
            "observation/state": state.astype(np.float32),
            "prompt": self._task_description,
        }
        payload_prep_sec = time.perf_counter() - payload_start

        infer_start = time.perf_counter()
        result = self._policy.infer(openpi_obs)
        infer_call_sec = time.perf_counter() - infer_start
        if "actions" not in result:
            raise KeyError(f"Policy response missing 'actions'. Keys: {list(result.keys())}")

        process_start = time.perf_counter()
        chunk = np.asarray(result["actions"], dtype=np.float32)
        if chunk.ndim == 1:
            chunk = chunk.reshape(1, -1)
        elif chunk.ndim != 2:
            raise ValueError(f"Unexpected OpenPI action chunk shape: {chunk.shape}")

        chunk_info: Dict[str, Any] = {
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
                "policy_timing": dict(result.get("policy_timing", {})),
            }
        self._last_chunk_info = chunk_info
        self._chunk_counter += 1
        self._pending_actions = chunk.astype(np.float32, copy=False)
        self._pending_idx = 1
        action = self._pending_actions[0].reshape(-1)

        if action.size != self._action_dim:
            raise ValueError(
                f"OpenPI action dim mismatch: got {action.size}, expected {self._action_dim}"
            )
        return action
