from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_CRITIC_DATASET_PATH = Path(__file__).resolve().parents[1] / "Critic" / "dataset.py"
_SPEC = importlib.util.spec_from_file_location("_online_rl_chunk_critic_dataset", _CRITIC_DATASET_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Could not load shared OnlineRL critic dataset from {_CRITIC_DATASET_PATH}")

_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

DEFAULT_TARGET_KEY = _MODULE.DEFAULT_TARGET_KEY
STATE_KEY_16D = _MODULE.STATE_KEY_16D
STATE_KEY_12D = _MODULE.STATE_KEY_12D
ACTION_PREFIX_16D = _MODULE.ACTION_PREFIX_16D
ACTION_PREFIX_12D = _MODULE.ACTION_PREFIX_12D

load_json = _MODULE.load_json
dump_json = _MODULE.dump_json
infer_action_horizon = _MODULE.infer_action_horizon
resolve_action_prefix = _MODULE.resolve_action_prefix
flatten_action_chunk = _MODULE.flatten_action_chunk
action_chunk_tensor = _MODULE.action_chunk_tensor
policy_latent_tensor = _MODULE.policy_latent_tensor
resolve_state_key = _MODULE.resolve_state_key
state_tensor = _MODULE.state_tensor
extract_frame_tensors = _MODULE.extract_frame_tensors
CriticSampleMeta = _MODULE.CriticSampleMeta
OnlineRLCriticDataset = _MODULE.OnlineRLCriticDataset
collate_fn = _MODULE.collate_fn
resolve_episode_json_paths = _MODULE.resolve_episode_json_paths
