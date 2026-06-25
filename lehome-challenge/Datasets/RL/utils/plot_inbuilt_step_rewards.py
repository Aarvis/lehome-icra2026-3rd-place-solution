from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot reward.inbuilt_step_reward versus frame index for a recorded parallel_eval episode JSON."
        )
    )
    parser.add_argument("episode_json", type=Path, help="Path to the recorded episode JSON file.")
    parser.add_argument(
        "--reward-key",
        type=str,
        default="reward.inbuilt_step_reward",
        help="Reward key to read from each frame. Default: reward.inbuilt_step_reward",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Optional output PNG path. Defaults to <input_stem>_inbuilt_step_reward_vs_frame.png "
            "next to the input file."
        ),
    )
    return parser.parse_args()


def load_episode(path: Path) -> dict | list:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_frames(payload: dict | list, episode_json: Path) -> list[dict]:
    if isinstance(payload, dict) and isinstance(payload.get("frames"), list):
        return payload["frames"]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unsupported episode JSON structure in {episode_json}")


def resolve_output_path(episode_json: Path, output: Path | None) -> Path:
    if output is not None:
        return output
    return episode_json.with_name(f"{episode_json.stem}_inbuilt_step_reward_vs_frame.png")


def main() -> None:
    args = parse_args()
    episode_json = args.episode_json.resolve()
    payload = load_episode(episode_json)
    frames = get_frames(payload, episode_json)

    if not frames:
        raise ValueError(f"No frames found in {episode_json}")

    reward_key = str(args.reward_key)
    if not any(reward_key in frame for frame in frames):
        raise KeyError(
            f"Reward key '{reward_key}' not found in any frame of {episode_json}. "
            "Re-run parallel_eval with --record_inbuilt_step_rewards."
        )

    frame_indices = [int(frame.get("frame_index", index)) for index, frame in enumerate(frames)]
    rewards = [
        np.nan if frame.get(reward_key) is None else float(frame.get(reward_key))
        for frame in frames
    ]
    rewards_np = np.asarray(rewards, dtype=np.float64)
    valid_rewards = rewards_np[~np.isnan(rewards_np)]

    output_path = resolve_output_path(episode_json, args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
    ax.plot(
        frame_indices,
        rewards_np,
        color="#1f77b4",
        linewidth=1.8,
        marker="o",
        markersize=2.5,
        alpha=0.9,
    )
    ax.set_title(f"Inbuilt Step Reward vs Frame: {episode_json.stem}")
    ax.set_xlabel("Frame")
    ax.set_ylabel(reward_key)
    ax.grid(True, linestyle="--", alpha=0.35)

    if valid_rewards.size > 0:
        stats_text = (
            f"count={valid_rewards.size}  min={valid_rewards.min():.4f}  "
            f"mean={valid_rewards.mean():.4f}  max={valid_rewards.max():.4f}"
        )
        ax.text(
            0.01,
            0.99,
            stats_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
        )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(output_path)


if __name__ == "__main__":
    main()
