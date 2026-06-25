from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ONLINE_RL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ONLINE_RL_DIR / "outputs_temp"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot critic.monte_carlo_return versus chunk frame index for an OnlineRL Monte Carlo episode JSON."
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
            "Run 2_create_monte_carlo_all_rewarded_episodes.py first."
        )

    output_path = resolve_output_path(episode_json, args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    chunk_indices = list(range(len(frames)))
    frame_indices = [int(frame.get("frame_index", idx)) for idx, frame in enumerate(frames)]
    mc_returns = [float(frame["critic.monte_carlo_return"]) for frame in frames]

    fig, ax = plt.subplots(
        figsize=(14, 6),
        constrained_layout=True,
    )
    ax.plot(
        chunk_indices,
        mc_returns,
        color="#264653",
        linewidth=2,
        marker="o",
        markersize=3,
    )
    ax.set_title(f"Monte Carlo Return vs Chunk Frame: {episode_json.stem}")
    ax.set_xlabel("Chunk Frame Index")
    ax.set_ylabel("critic.monte_carlo_return")
    ax.grid(True, linestyle="--", alpha=0.35)

    stats_text = (
        f"chunks={len(frames)}\n"
        f"first_frame_index={frame_indices[0]}\n"
        f"last_frame_index={frame_indices[-1]}\n"
        f"min={min(mc_returns):.6f}\n"
        f"max={max(mc_returns):.6f}"
    )
    ax.text(
        0.99,
        0.98,
        stats_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(output_path)


if __name__ == "__main__":
    main()
