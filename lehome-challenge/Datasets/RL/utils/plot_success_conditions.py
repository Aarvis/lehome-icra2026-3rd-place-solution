from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot all success_eval.cond* values against frame index for an episode JSON."
    )
    parser.add_argument("episode_json", type=Path, help="Path to the episode JSON file.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output PNG path. Defaults to the utils directory beside this script.",
    )
    return parser.parse_args()


def load_episode(episode_json: Path) -> dict:
    with episode_json.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_output_path(episode_json: Path, output: Path | None) -> Path:
    if output is not None:
        return output
    return Path(__file__).resolve().parent / f"{episode_json.stem}_success_conditions_vs_frames.png"


def discover_condition_keys(frames: list[dict]) -> list[str]:
    pattern = re.compile(r"^success_eval\.cond(\d+)$")
    keyed_conditions: list[tuple[int, str]] = []

    for key in frames[0]:
        match = pattern.match(key)
        if match:
            keyed_conditions.append((int(match.group(1)), key))

    keyed_conditions.sort(key=lambda item: item[0])
    return [key for _, key in keyed_conditions]


def main() -> None:
    args = parse_args()
    episode_json = args.episode_json.resolve()
    episode = load_episode(episode_json)
    frames = episode.get("frames", [])

    if not frames:
        raise ValueError(f"No frames found in {episode_json}")

    condition_keys = discover_condition_keys(frames)
    if not condition_keys:
        raise KeyError(f"No success_eval.cond* keys found in first frame of {episode_json}")

    x_values = [frame.get("frame_index", index) for index, frame in enumerate(frames)]
    y_values = {key: [int(bool(frame.get(key, False))) for frame in frames] for key in condition_keys}

    output_path = resolve_output_path(episode_json, args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        nrows=len(condition_keys),
        ncols=1,
        figsize=(14, max(3 * len(condition_keys), 4)),
        sharex=True,
        constrained_layout=True,
    )
    if len(condition_keys) == 1:
        axes = [axes]
    colors = [
        "#d1495b",
        "#edae49",
        "#00798c",
        "#30638e",
        "#6a4c93",
        "#5f0f40",
        "#118ab2",
        "#8ac926",
        "#ff595e",
        "#1982c4",
    ]

    for index, (ax, key) in enumerate(zip(axes, condition_keys, strict=True)):
        color = colors[index % len(colors)]
        condition_values = y_values[key]
        ax.step(
            x_values,
            condition_values,
            where="post",
            linewidth=2,
            alpha=0.95,
            color=color,
        )
        ax.fill_between(x_values, condition_values, step="post", alpha=0.15, color=color)
        ax.set_ylabel(key.replace("success_eval.", ""))
        ax.set_yticks([0, 1], labels=["False", "True"])
        ax.set_ylim(-0.1, 1.1)
        ax.grid(True, axis="both", linestyle="--", alpha=0.35)

    axes[0].set_title(f"Success Conditions vs Frames: {episode_json.stem}")
    axes[-1].set_xlabel("Frame")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(output_path)


if __name__ == "__main__":
    main()
