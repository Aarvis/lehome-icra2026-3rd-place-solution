from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path


SUCCESS_KEYS = [
    "success_eval.final_cond",
    "success_eval.cond1",
    "success_eval.cond2",
    "success_eval.cond3",
    "success_eval.cond4",
    "success_eval.cond5",
]

REWARD_CONFIG_SUFFIX = "_reward_config.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Add reward fields to an action-horizon augmented episode JSON by comparing the "
            "current state with the post-action-horizon state using a garment-specific reward config."
        )
    )
    parser.add_argument("episode_json", type=Path, help="Path to the augmented episode JSON file.")
    parser.add_argument(
        "--config",
        type=Path,
        help="Optional explicit reward config path. If omitted, the config is inferred from source_garment_name.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config",
        help="Directory containing *_reward_config.json files. Default: Datasets/RL/config",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output JSON path. Defaults to <input_stem>_with_rewards.json next to the input file.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def resolve_output_path(episode_json: Path, output: Path | None) -> Path:
    if output is not None:
        return output
    return episode_json.with_name(f"{episode_json.stem}_with_rewards.json")


def slugify(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", value.lower())
    value = re.sub(r"_+", "_", value).strip("_")
    return value


def infer_reward_config_path(source_garment_name: str, config_dir: Path) -> Path:
    source_slug = slugify(source_garment_name)
    candidates = []

    for path in config_dir.glob(f"*{REWARD_CONFIG_SUFFIX}"):
        prefix = path.stem[: -len("_reward_config")]
        if source_slug.startswith(prefix) or prefix in source_slug:
            candidates.append((len(prefix), path))

    if not candidates:
        raise FileNotFoundError(
            f"Could not infer reward config from source_garment_name='{source_garment_name}' in {config_dir}"
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def match_checkpoint_by_conditions(frame: dict, checkpoint_flow: list[dict], condition_keys: list[str], prefix: str = "") -> dict | None:
    for checkpoint in checkpoint_flow:
        if all(frame.get(f"{prefix}{key}") == checkpoint.get(key) for key in condition_keys):
            return checkpoint
    return None


def build_checkpoint_reward_map(reward_function: dict) -> dict[int, float]:
    return {
        int(item["highest_reached_checkpoint"]): float(item["reward"])
        for item in reward_function.get("checkpoint_rewards", [])
    }


def resolve_checkpoint_transition_reward(
    checkpoint_reward_map: dict[int, float],
    highest_checkpoint_reached_till_now: int,
    post_checkpoint: dict | None,
) -> tuple[float, str]:
    if post_checkpoint is None:
        return 0.0, "none"

    post_checkpoint_id = int(post_checkpoint["checkpoint_id"])
    if highest_checkpoint_reached_till_now < post_checkpoint_id:
        return checkpoint_reward_map.get(post_checkpoint_id, 0.0), "checkpoint_forward"
    return 0.0, "none"


def resolve_final_condition_reward(reward_function: dict, post_final: bool, in_terminal_reward_window: bool) -> float:
    if not in_terminal_reward_window:
        return 0.0
    if post_final:
        return float(reward_function.get("final_condition_success_reward", 0.0))
    return float(reward_function.get("final_condition_failure_reward", 0.0))


def add_rewards(episode: dict, config: dict, config_path: Path) -> dict:
    reward_function = config["reward_function"]
    checkpoint_flow = config["checkpoint_flow"]
    condition_keys = list(config["condition_keys"])
    checkpoint_reward_map = build_checkpoint_reward_map(reward_function)
    action_horizon = int(episode["action_horizon"])
    step_penalty = float(reward_function.get("step_penalty", 0.0))
    action_horizon_step_penalty = action_horizon * step_penalty

    augmented_episode = copy.deepcopy(episode)
    reward_totals = []

    terminal_reward_window_start = max(0, len(augmented_episode["frames"]) - action_horizon)

    for position, frame in enumerate(augmented_episode["frames"]):
        if "highest_checkpoint_reached_till_now" not in frame:
            raise KeyError(
                "Frame is missing 'highest_checkpoint_reached_till_now'. "
                "Re-run augment_episode_action_horizon.py before assigning rewards."
            )

        highest_checkpoint_reached_till_now = int(frame["highest_checkpoint_reached_till_now"])
        post_checkpoint = match_checkpoint_by_conditions(
            frame,
            checkpoint_flow,
            condition_keys,
            prefix="post_action_horizon.",
        )
        main_transition_reward, transition_type = resolve_checkpoint_transition_reward(
            checkpoint_reward_map,
            highest_checkpoint_reached_till_now,
            post_checkpoint,
        )
        final_condition_reward = resolve_final_condition_reward(
            reward_function,
            bool(frame["post_action_horizon.success_eval.final_cond"]),
            position >= terminal_reward_window_start,
        )
        total_reward = main_transition_reward + action_horizon_step_penalty + final_condition_reward

        frame["reward.highest_checkpoint_reached_till_now"] = highest_checkpoint_reached_till_now
        frame["reward.post_action_horizon_checkpoint_id"] = (
            int(post_checkpoint["checkpoint_id"]) if post_checkpoint is not None else None
        )
        frame["reward.post_action_horizon_checkpoint_name"] = post_checkpoint["name"] if post_checkpoint is not None else None
        frame["reward.transition_type"] = transition_type
        frame["reward.main_transition_reward"] = main_transition_reward
        frame["reward.action_horizon_step_penalty"] = action_horizon_step_penalty
        frame["reward.final_condition_reward"] = final_condition_reward
        frame["reward.total_reward"] = total_reward

        reward_totals.append(total_reward)

    augmented_episode["reward_config_path"] = str(config_path)
    augmented_episode["reward_config_name"] = config_path.name
    augmented_episode["reward_summary"] = {
        "num_frames": len(augmented_episode["frames"]),
        "min_total_reward": min(reward_totals) if reward_totals else 0.0,
        "max_total_reward": max(reward_totals) if reward_totals else 0.0,
        "mean_total_reward": sum(reward_totals) / len(reward_totals) if reward_totals else 0.0,
    }
    return augmented_episode


def main() -> None:
    args = parse_args()
    episode_json = args.episode_json.resolve()
    episode = load_json(episode_json)

    if "source_garment_name" not in episode:
        raise KeyError("Episode JSON must contain 'source_garment_name' to infer the reward config")
    if "action_horizon" not in episode:
        raise KeyError("Episode JSON must contain 'action_horizon'. Run the action-horizon augmentation first.")

    config_path = args.config.resolve() if args.config else infer_reward_config_path(
        episode["source_garment_name"], args.config_dir.resolve()
    )
    config = load_json(config_path)

    output_path = resolve_output_path(episode_json, args.output).resolve()
    rewarded_episode = add_rewards(episode, config, config_path)
    dump_json(output_path, rewarded_episode)
    print(output_path)


if __name__ == "__main__":
    main()
