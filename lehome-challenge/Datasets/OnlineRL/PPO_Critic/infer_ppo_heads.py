from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

try:
    from .dataset import PPORolloutDataset, collate_fn, resolve_episode_json_paths
    from .model import PPOHeadConfig, TemporalActorHead, TemporalValueHead
except ImportError:  # pragma: no cover
    from dataset import PPORolloutDataset, collate_fn, resolve_episode_json_paths
    from model import PPOHeadConfig, TemporalActorHead, TemporalValueHead


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test trained PPO heads on rollout JSONs.")
    parser.add_argument("episode_json_dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _load_state(path: Path, keys: tuple[str, ...], device: torch.device) -> dict:
    payload = torch.load(path, map_location=device)
    for key in keys:
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    raise ValueError(f"No state_dict found in {path}")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    paths = resolve_episode_json_paths(args.episode_json_dir, recursive=True)
    dataset = PPORolloutDataset(paths)
    config_path = args.checkpoint_dir / "config.json"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            config_dict = json.load(handle)["head_config"]
        config = PPOHeadConfig(**config_dict)
    else:
        config = PPOHeadConfig(
            action_horizon=int(dataset.action_horizon),
            action_dim=int(dataset.action_dim),
            latent_dim=int(dataset.latent_dim),
            state_dim=int(dataset.state_dim),
        )
    actor = TemporalActorHead(config).to(device)
    value = TemporalValueHead(config).to(device)
    actor.load_state_dict(_load_state(args.checkpoint_dir / "actor_head.pt", ("state_dict", "actor", "actor_head"), device))
    value.load_state_dict(_load_state(args.checkpoint_dir / "value_head.pt", ("state_dict", "value", "value_head"), device))
    actor.eval()
    value.eval()

    batch = collate_fn([dataset[i] for i in range(min(args.max_samples, len(dataset)))])
    policy_latent = batch["policy_latent"].to(device)
    base_action = batch["base_action"].to(device)
    state = batch["state"].to(device)
    delta_action = batch["delta_action"].to(device)
    with torch.no_grad():
        mean, std = actor(policy_latent, base_action, state)
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(delta_action).sum(dim=(-1, -2))
        value_pred = value(policy_latent, base_action, state)
    print(
        json.dumps(
            {
                "samples": int(policy_latent.shape[0]),
                "delta_mean_shape": list(mean.shape),
                "delta_std_shape": list(std.shape),
                "value_shape": list(value_pred.shape),
                "log_prob_mean": float(log_prob.mean().item()),
                "value_mean": float(value_pred.mean().item()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
