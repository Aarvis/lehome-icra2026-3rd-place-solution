from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot reward values versus frame index for a reward-augmented episode JSON."
    )
    parser.add_argument("episode_json", type=Path, help="Path to the reward-augmented episode JSON file.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output PNG path. Defaults to <input_stem>_reward_vs_frame.png next to the input file.",
    )
    return parser.parse_args()


def load_episode(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_output_path(episode_json: Path, output: Path | None) -> Path:
    if output is not None:
        return output
    return episode_json.with_name(f"{episode_json.stem}_reward_vs_frame.png")


def main() -> None:
    args = parse_args()
    episode_json = args.episode_json.resolve()
    episode = load_episode(episode_json)
    frames = episode.get("frames", [])

    if not frames:
        raise ValueError(f"No frames found in {episode_json}")

    required_keys = [
        "reward.total_reward",
        "reward.main_transition_reward",
        "reward.action_horizon_step_penalty",
        "reward.final_condition_reward",
    ]
    for key in required_keys:
        if key not in frames[0]:
            raise KeyError(f"Missing reward key '{key}'. Run add_rewards_to_augmented_episode.py first.")

    frame_indices = [frame.get("frame_index", index) for index, frame in enumerate(frames)]
    total_rewards = [frame["reward.total_reward"] for frame in frames]
    main_rewards = [frame["reward.main_transition_reward"] for frame in frames]
    step_rewards = [frame["reward.action_horizon_step_penalty"] for frame in frames]
    final_rewards = [frame["reward.final_condition_reward"] for frame in frames]

    output_path = resolve_output_path(episode_json, args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(14, 8), sharex=True, constrained_layout=True)

    axes[0].plot(frame_indices, total_rewards, color="#1f77b4", linewidth=2, label="total_reward")
    axes[0].set_title(f"Reward vs Frame: {episode_json.stem}")
    axes[0].set_ylabel("Total Reward")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper right")

    axes[1].plot(frame_indices, main_rewards, color="#2a9d8f", linewidth=1.8, label="main_transition_reward")
    axes[1].plot(frame_indices, step_rewards, color="#e76f51", linewidth=1.8, label="action_horizon_step_penalty")
    axes[1].plot(frame_indices, final_rewards, color="#6a4c93", linewidth=1.8, label="final_condition_reward")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Reward Component")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right")

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(output_path)


if __name__ == "__main__":
    main()
