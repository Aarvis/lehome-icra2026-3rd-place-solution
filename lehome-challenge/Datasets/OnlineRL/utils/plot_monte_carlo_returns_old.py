from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ONLINE_RL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ONLINE_RL_DIR / "outputs_temp"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot critic.monte_carlo_return versus frame index for an OnlineRL Monte Carlo episode JSON."
    )
    parser.add_argument("episode_json", type=Path, help="Path to the Monte Carlo critic episode JSON file.")
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Optional output PNG path. Defaults to Datasets/OnlineRL/outputs_temp/"
            "<input_stem>_mc_return_vs_frame.png."
        ),
    )
    return parser.parse_args()


def load_episode(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_output_path(episode_json: Path, output: Path | None) -> Path:
    if output is not None:
        return output
    return DEFAULT_OUTPUT_DIR / f"{episode_json.stem}_mc_return_vs_frame.png"


def main() -> None:
    args = parse_args()
    episode_json = args.episode_json.resolve()
    episode = load_episode(episode_json)
    frames = episode.get("frames", [])

    if not frames:
        raise ValueError(f"No frames found in {episode_json}")
    if "critic.monte_carlo_return" not in frames[0]:
        raise KeyError(
            "Missing 'critic.monte_carlo_return' in frame data. "
            "Run 3_create_monte_carlo_all_rewarded_episodes.py first."
        )
    if "action_horizon" not in episode:
        raise KeyError("Episode JSON must contain 'action_horizon'")

    action_horizon = int(episode["action_horizon"])
    if action_horizon <= 0:
        raise ValueError("action_horizon must be a positive integer")

    output_path = resolve_output_path(episode_json, args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ncols = 2
    nrows = math.ceil(action_horizon / ncols)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(14, max(4 * nrows, 6)),
        sharex=False,
        sharey=False,
        constrained_layout=True,
    )
    axes_list = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for offset in range(action_horizon):
        ax = axes_list[offset]
        shard_frames = frames[offset::action_horizon]
        shard_frame_indices = [frame.get("frame_index", index) for index, frame in enumerate(shard_frames)]
        shard_mc_returns = [frame["critic.monte_carlo_return"] for frame in shard_frames]

        ax.plot(
            shard_frame_indices,
            shard_mc_returns,
            color="#264653",
            linewidth=2,
            label=f"offset {offset}",
        )
        ax.set_title(f"Start Offset {offset}")
        ax.set_xlabel("Frame")
        ax.set_ylabel("MC Return")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right")

    for ax in axes_list[action_horizon:]:
        ax.axis("off")

    fig.suptitle(f"Monte Carlo Return vs Frame by Start Offset: {episode_json.stem}")

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(output_path)


if __name__ == "__main__":
    main()
