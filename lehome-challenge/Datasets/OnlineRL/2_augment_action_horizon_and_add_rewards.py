from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    class _TqdmFallback:
        def __init__(self, iterable, **_kwargs):
            self._iterable = iterable

        def __iter__(self):
            return iter(self._iterable)

        def set_postfix_str(self, _value: str) -> None:
            return None

        @staticmethod
        def write(message: str) -> None:
            print(message)

    def tqdm(iterable, **_kwargs):
        return _TqdmFallback(iterable, **_kwargs)


SUCCESS_KEY_PREFIX = "success_eval."
PRIMARY_REWARD_KEY = "reward.inbuilt_goal_step_reward"
LEGACY_REWARD_KEY = "reward.inbuilt_extracted_step_reward"
ACTION_HORIZON_NAME_PATTERN = re.compile(r"_AH\d+(_rewards)?$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively scan a directory for episode JSON files, attach action-horizon action chunks, "
            "and compute reward.total_reward from summed inbuilt goal-step rewards plus config-driven "
            "step penalty and terminal rewards."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Root directory to scan recursively for episode JSON files.",
    )
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=10,
        help="Number of action steps to attach to each frame. Default: 10",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().with_name("config.json"),
        help="Path to OnlineRL config.json. Default: Datasets/OnlineRL/config.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Optional output directory. If omitted, files are written beside each source JSON. "
            "If provided, the relative directory structure is mirrored there."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def is_raw_episode_json(path: Path) -> bool:
    if path.name.startswith(".") or path.suffix.lower() != ".json":
        return False
    if not path.name.startswith("episode_"):
        return False
    if ACTION_HORIZON_NAME_PATTERN.search(path.stem):
        return False
    if path.stem.endswith("_rewards") or path.stem.endswith("_with_rewards") or path.stem.endswith("_with_mc"):
        return False
    return True


def find_episode_jsons(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.rglob("*.json") if is_raw_episode_json(path))


def resolve_output_path(input_path: Path, input_dir: Path, output_dir: Path | None, action_horizon: int) -> Path:
    output_name = f"{input_path.stem}_AH{action_horizon}_rewards.json"
    if output_dir is None:
        return input_path.with_name(output_name)
    return output_dir / input_path.relative_to(input_dir).with_name(output_name)


def get_frames(payload: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"Episode JSON must contain a non-empty 'frames' list: {path}")
    return frames


def get_reward_source_key(frame: dict[str, Any], path: Path) -> str:
    if PRIMARY_REWARD_KEY in frame:
        return PRIMARY_REWARD_KEY
    if LEGACY_REWARD_KEY in frame:
        return LEGACY_REWARD_KEY
    raise KeyError(
        f"Missing '{PRIMARY_REWARD_KEY}' or '{LEGACY_REWARD_KEY}' in first frame of {path}"
    )


def get_success_keys(frame: dict[str, Any]) -> list[str]:
    return sorted(key for key in frame if key.startswith(SUCCESS_KEY_PREFIX))


def sum_window_rewards(frames: list[dict[str, Any]], start: int, horizon: int, reward_key: str, path: Path) -> float:
    total = 0.0
    for source_index in range(start, start + horizon):
        try:
            reward_value = float(frames[source_index][reward_key])
        except KeyError as exc:
            raise KeyError(f"Missing '{reward_key}' in frame {source_index} of {path}") from exc
        total += reward_value
    return total


def augment_and_reward_episode(
    episode: dict[str, Any],
    action_horizon: int,
    config: dict[str, Any],
    config_path: Path,
    source_path: Path,
) -> dict[str, Any]:
    if action_horizon <= 0:
        raise ValueError("action_horizon must be a positive integer")

    frames = get_frames(episode, source_path)
    if "action" not in frames[0]:
        raise KeyError(f"Missing expected 'action' field in first frame of {source_path}")

    reward_key = get_reward_source_key(frames[0], source_path)
    success_keys = get_success_keys(frames[0])
    if "success_eval.final_cond" not in success_keys:
        raise KeyError(f"Missing 'success_eval.final_cond' in first frame of {source_path}")

    step_penalty = float(config["step_penalty"])
    terminal_success_reward = float(config["terminal_success_reward"])
    terminal_failure_reward = float(config["terminal_failure_reward"])
    action_horizon_step_penalty = action_horizon * step_penalty

    augmented_episode = copy.deepcopy(episode)
    augmented_frames: list[dict[str, Any]] = []
    max_valid_start_index = len(frames) - 1 - action_horizon

    for frame_index, frame in enumerate(frames):
        if frame_index > max_valid_start_index:
            break

        augmented_frame = copy.deepcopy(frame)
        for offset in range(action_horizon):
            source_index = frame_index + offset
            augmented_frame[f"action_horizon.action_{offset}"] = copy.deepcopy(frames[source_index]["action"])

        post_horizon_index = frame_index + action_horizon
        post_horizon_frame = frames[post_horizon_index]
        augmented_frame["post_action_horizon.frame_index"] = post_horizon_frame.get("frame_index", post_horizon_index)
        augmented_frame["post_action_horizon.source_index"] = post_horizon_index
        for key in success_keys:
            augmented_frame[f"post_action_horizon.{key}"] = copy.deepcopy(post_horizon_frame[key])

        reward_sum = sum_window_rewards(frames, frame_index, action_horizon, reward_key, source_path)
        augmented_frame["reward.action_horizon_inbuilt_goal_sum"] = reward_sum
        augmented_frame["reward.action_horizon_step_penalty"] = action_horizon_step_penalty
        augmented_frame["reward.final_condition_reward"] = 0.0
        augmented_frame["reward.total_reward"] = reward_sum + action_horizon_step_penalty
        augmented_frames.append(augmented_frame)

    terminal_reward_window_start = max(0, len(augmented_frames) - action_horizon)
    reward_totals: list[float] = []

    for position, frame in enumerate(augmented_frames):
        if position >= terminal_reward_window_start:
            post_final = bool(frame["post_action_horizon.success_eval.final_cond"])
            frame["reward.final_condition_reward"] = (
                terminal_success_reward if post_final else terminal_failure_reward
            )
            frame["reward.total_reward"] += frame["reward.final_condition_reward"]
        reward_totals.append(float(frame["reward.total_reward"]))

    augmented_episode["frames"] = augmented_frames
    augmented_episode["action_horizon"] = action_horizon
    augmented_episode["action_horizon_padding_mode"] = "dropped_incomplete_tail_frames"
    augmented_episode["action_horizon_num_frames"] = len(augmented_frames)
    augmented_episode["action_horizon_dropped_tail_frames"] = len(frames) - len(augmented_frames)
    augmented_episode["reward_config_path"] = str(config_path)
    augmented_episode["reward_summary"] = {
        "reward_source_key": reward_key,
        "step_penalty": step_penalty,
        "terminal_success_reward": terminal_success_reward,
        "terminal_failure_reward": terminal_failure_reward,
        "num_frames": len(augmented_frames),
        "min_total_reward": min(reward_totals) if reward_totals else 0.0,
        "max_total_reward": max(reward_totals) if reward_totals else 0.0,
        "mean_total_reward": sum(reward_totals) / len(reward_totals) if reward_totals else 0.0,
    }
    return augmented_episode


def validate_config(config: dict[str, Any], config_path: Path) -> None:
    required_keys = ["step_penalty", "terminal_success_reward", "terminal_failure_reward"]
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise KeyError(f"Missing keys in {config_path}: {', '.join(missing)}")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = None if args.output_dir is None else args.output_dir.resolve()
    config_path = args.config.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    config = load_json(config_path)
    validate_config(config, config_path)

    episode_json_paths = find_episode_jsons(input_dir)
    if not episode_json_paths:
        raise FileNotFoundError(f"No episode JSONs found under {input_dir}")

    written = 0
    skipped_existing = 0
    failed: list[tuple[Path, str]] = []

    progress = tqdm(episode_json_paths, desc="OnlineRL AH+rewards", unit="json")
    for episode_json_path in progress:
        progress.set_postfix_str(episode_json_path.parent.name)
        output_path = resolve_output_path(episode_json_path, input_dir, output_dir, args.action_horizon)
        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue
        try:
            episode = load_json(episode_json_path)
            augmented_episode = augment_and_reward_episode(
                episode=episode,
                action_horizon=args.action_horizon,
                config=config,
                config_path=config_path,
                source_path=episode_json_path,
            )
            dump_json(output_path, augmented_episode)
            written += 1
        except Exception as exc:
            failed.append((episode_json_path, f"{type(exc).__name__}: {exc}"))
            tqdm.write(f"[ERROR] {episode_json_path}")
            tqdm.write(f"        {type(exc).__name__}: {exc}")

    print(f"episode_jsons_found={len(episode_json_paths)}")
    print(f"episode_jsons_written={written}")
    print(f"episode_jsons_skipped_existing={skipped_existing}")
    print(f"episode_jsons_failed={len(failed)}")
    if failed:
        failure_log_path = (output_dir or input_dir) / f"online_rl_augment_rewards_errors_AH{args.action_horizon}.log"
        failure_log_path.parent.mkdir(parents=True, exist_ok=True)
        with failure_log_path.open("w", encoding="utf-8") as handle:
            for episode_json_path, message in failed:
                handle.write(f"{episode_json_path}\n")
                handle.write(f"{message}\n\n")
        print(f"failure_log={failure_log_path}")


if __name__ == "__main__":
    main()
