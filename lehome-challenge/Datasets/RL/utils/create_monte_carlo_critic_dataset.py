from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


DEFAULT_MONTE_CARLO_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "monte_carlo_config.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a Monte Carlo critic dataset by adding discounted future returns Gi "
            "to each frame of a reward-augmented action-horizon episode JSON."
        )
    )
    parser.add_argument("episode_json", type=Path, help="Path to the reward-augmented episode JSON file.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_MONTE_CARLO_CONFIG_PATH,
        help="Monte Carlo config path. Defaults to Datasets/RL/config/monte_carlo_config.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output JSON path. Defaults to <input_stem>_with_mc.json next to the input file.",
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
    return episode_json.with_name(f"{episode_json.stem}_with_mc.json")


def compute_discounted_return(
    start_frame_index: int,
    frame_index_to_position: dict[int, int],
    frames: list[dict],
    reward_key: str,
    stride: int,
    gamma: float,
) -> tuple[float, list[int]]:
    total_return = 0.0
    exponent = 0
    contributing_frame_indices: list[int] = []
    current_frame_index = start_frame_index

    while current_frame_index in frame_index_to_position:
        position = frame_index_to_position[current_frame_index]
        reward_value = float(frames[position][reward_key])
        total_return += (gamma**exponent) * reward_value
        contributing_frame_indices.append(current_frame_index)

        exponent += 1
        current_frame_index += stride

    return total_return, contributing_frame_indices


def add_monte_carlo_returns(episode: dict, mc_config: dict, mc_config_path: Path) -> dict:
    if "frames" not in episode or not isinstance(episode["frames"], list):
        raise ValueError("Episode JSON must contain a 'frames' list")
    if "action_horizon" not in episode:
        raise KeyError("Episode JSON must contain 'action_horizon'")

    frames = episode["frames"]
    if not frames:
        raise ValueError("Episode JSON contains an empty 'frames' list")

    reward_key = str(mc_config.get("reward_key", "reward.total_reward"))
    gamma = float(mc_config["discount_factor"])
    stride = int(episode["action_horizon"])

    if reward_key not in frames[0]:
        raise KeyError(f"Reward key '{reward_key}' not found in frame data")

    frame_index_to_position = {int(frame.get("frame_index", position)): position for position, frame in enumerate(frames)}

    augmented_episode = copy.deepcopy(episode)
    mc_returns = []

    for frame in augmented_episode["frames"]:
        start_frame_index = int(frame.get("frame_index"))
        monte_carlo_return, contributing_frame_indices = compute_discounted_return(
            start_frame_index=start_frame_index,
            frame_index_to_position=frame_index_to_position,
            frames=augmented_episode["frames"],
            reward_key=reward_key,
            stride=stride,
            gamma=gamma,
        )

        frame["critic.discount_factor"] = gamma
        frame["critic.reward_key"] = reward_key
        frame["critic.return_stride"] = stride
        frame["critic.monte_carlo_return"] = monte_carlo_return
        frame["critic.monte_carlo_contributing_frame_indices"] = contributing_frame_indices
        mc_returns.append(monte_carlo_return)

    augmented_episode["monte_carlo_config_path"] = str(mc_config_path)
    augmented_episode["monte_carlo_config_name"] = mc_config_path.name
    augmented_episode["critic.discount_factor"] = gamma
    augmented_episode["critic.reward_key"] = reward_key
    augmented_episode["critic.return_stride"] = stride
    augmented_episode["critic_summary"] = {
        "num_frames": len(augmented_episode["frames"]),
        "min_monte_carlo_return": min(mc_returns) if mc_returns else 0.0,
        "max_monte_carlo_return": max(mc_returns) if mc_returns else 0.0,
        "mean_monte_carlo_return": sum(mc_returns) / len(mc_returns) if mc_returns else 0.0,
    }
    return augmented_episode


def main() -> None:
    args = parse_args()
    episode_json = args.episode_json.resolve()
    episode = load_json(episode_json)

    config_path = args.config.resolve()
    mc_config = load_json(config_path)

    output_path = resolve_output_path(episode_json, args.output).resolve()
    critic_episode = add_monte_carlo_returns(episode, mc_config, config_path)
    dump_json(output_path, critic_episode)
    print(output_path)


if __name__ == "__main__":
    main()
