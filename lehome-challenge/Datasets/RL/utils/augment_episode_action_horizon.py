from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path


REWARD_CONFIG_SUFFIX = "_reward_config.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Augment an episode JSON so each frame contains an explicit action chunk and "
            "the success conditions copied from the chunk-end frame."
        )
    )
    parser.add_argument("episode_json", type=Path, help="Path to the input episode JSON file.")
    parser.add_argument(
        "--action-horizon",
        type=int,
        required=True,
        help="Number of action steps to attach to each frame, including the current frame action.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Optional output JSON path. Defaults to <input_stem>_action_horizon_<H>.json "
            "next to the input file."
        ),
    )
    parser.add_argument(
        "--padding-mode",
        choices=("repeat_last", "truncate"),
        default="truncate",
        help=(
            "Deprecated compatibility argument. In the current behavior, frames that do not have "
            "a complete action horizon and post-horizon label frame are dropped."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Optional explicit reward config path used to compute highest_checkpoint_reached_till_now.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config",
        help="Directory containing *_reward_config.json files. Default: Datasets/RL/config",
    )
    return parser.parse_args()


def resolve_output_path(episode_json: Path, action_horizon: int, output: Path | None) -> Path:
    if output is not None:
        return output
    return episode_json.with_name(f"{episode_json.stem}_action_horizon_{action_horizon}.json")


def load_episode(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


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


def match_checkpoint_id_by_conditions(frame: dict, checkpoint_flow: list[dict], condition_keys: list[str]) -> int:
    for checkpoint in checkpoint_flow:
        if all(frame.get(key) == checkpoint.get(key) for key in condition_keys):
            return int(checkpoint["checkpoint_id"])
    return 0


def get_chunk_indices(frame_index: int, action_horizon: int) -> list[int]:
    return [frame_index + offset for offset in range(action_horizon)]


def get_post_horizon_index(frame_index: int, action_horizon: int) -> int:
    return frame_index + action_horizon


def get_required_success_keys(reward_config: dict) -> list[str]:
    condition_keys = list(reward_config.get("condition_keys", []))
    return ["success_eval.final_cond", *condition_keys]


def augment_episode(episode: dict, action_horizon: int, padding_mode: str, reward_config: dict, reward_config_path: Path) -> dict:
    if action_horizon <= 0:
        raise ValueError("action_horizon must be a positive integer")

    frames = episode.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Episode JSON must contain a non-empty 'frames' list")

    checkpoint_flow = reward_config.get("checkpoint_flow", [])
    condition_keys = list(reward_config.get("condition_keys", []))
    if not checkpoint_flow or not condition_keys:
        raise ValueError("Reward config must contain 'checkpoint_flow' and 'condition_keys'")
    required_success_keys = get_required_success_keys(reward_config)
    missing_success_keys = [key for key in required_success_keys if key not in frames[0]]
    if missing_success_keys:
        available_success_keys = sorted(key for key in frames[0] if key.startswith("success_eval."))
        missing = ", ".join(missing_success_keys)
        available = ", ".join(available_success_keys) if available_success_keys else "<none>"
        raise KeyError(
            "Episode frame does not match reward config requirements. "
            f"Missing success keys: {missing}. "
            f"Config: {reward_config_path}. "
            f"Available success keys in first frame: {available}"
        )
    if "action" not in frames[0]:
        raise KeyError("Missing expected 'action' field in first frame")

    augmented_episode = copy.deepcopy(episode)
    augmented_frames = []
    last_index = len(frames) - 1
    max_valid_start_index = last_index - action_horizon
    highest_checkpoint_reached = 0

    for frame_index, frame in enumerate(frames):
        if frame_index > max_valid_start_index:
            break

        augmented_frame = copy.deepcopy(frame)
        current_checkpoint_id = match_checkpoint_id_by_conditions(frame, checkpoint_flow, condition_keys)
        highest_checkpoint_reached = max(highest_checkpoint_reached, current_checkpoint_id)
        augmented_frame["highest_checkpoint_reached_till_now"] = highest_checkpoint_reached
        chunk_indices = get_chunk_indices(frame_index, action_horizon)

        for offset, source_index in enumerate(chunk_indices):
            augmented_frame[f"action_horizon.action_{offset}"] = copy.deepcopy(frames[source_index]["action"])

        post_horizon_index = get_post_horizon_index(frame_index, action_horizon)
        post_horizon_frame = frames[post_horizon_index]
        augmented_frame["post_action_horizon.frame_index"] = post_horizon_frame.get("frame_index", post_horizon_index)
        augmented_frame["post_action_horizon.source_index"] = post_horizon_index

        for key in required_success_keys:
            augmented_frame[f"post_action_horizon.{key}"] = post_horizon_frame[key]

        augmented_frames.append(augmented_frame)

    augmented_episode["frames"] = augmented_frames
    augmented_episode["action_horizon"] = action_horizon
    augmented_episode["action_horizon_padding_mode"] = "dropped_incomplete_tail_frames"
    augmented_episode["action_horizon_num_frames"] = len(augmented_frames)
    augmented_episode["action_horizon_dropped_tail_frames"] = len(frames) - len(augmented_frames)
    augmented_episode["checkpoint_config_path"] = str(reward_config_path)
    return augmented_episode


def main() -> None:
    args = parse_args()
    episode_json = args.episode_json.resolve()
    output_path = resolve_output_path(episode_json, args.action_horizon, args.output).resolve()

    episode = load_episode(episode_json)
    if "source_garment_name" not in episode:
        raise KeyError("Episode JSON must contain 'source_garment_name' to infer the reward config")

    reward_config_path = args.config.resolve() if args.config else infer_reward_config_path(
        episode["source_garment_name"], args.config_dir.resolve()
    )
    reward_config = load_json(reward_config_path)

    augmented_episode = augment_episode(
        episode,
        args.action_horizon,
        args.padding_mode,
        reward_config,
        reward_config_path,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(augmented_episode, handle, indent=2)
        handle.write("\n")

    print(output_path)


if __name__ == "__main__":
    main()
