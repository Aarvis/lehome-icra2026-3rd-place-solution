from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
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


DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("config.json")
CHUNK_JSON_SUFFIX = "_chunks"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively scan a directory for chunk-level episode JSON files named "
            "episode_*_chunks.json, add final reward fields, and mirror the results "
            "into --output-dir."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Root directory to scan recursively for episode_*_chunks.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory where the relative directory structure will be mirrored.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="OnlineRL config path. Default: Datasets/OnlineRL/config.json",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of JSON files to process in parallel. Default: 1",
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


def is_chunk_episode_json(path: Path) -> bool:
    if path.name.startswith(".") or path.suffix.lower() != ".json":
        return False
    if not path.name.startswith("episode_"):
        return False
    return path.stem.endswith(CHUNK_JSON_SUFFIX)


def find_chunk_episode_jsons(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.rglob("*.json") if is_chunk_episode_json(path))


def resolve_output_path(input_path: Path, input_dir: Path, output_dir: Path) -> Path:
    return output_dir / input_path.relative_to(input_dir)


def validate_config(config: dict[str, Any], config_path: Path) -> None:
    required_keys = ["step_penalty", "terminal_success_reward", "terminal_failure_reward"]
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise KeyError(f"Missing keys in {config_path}: {', '.join(missing)}")


def add_chunk_final_rewards(
    episode: dict[str, Any],
    config: dict[str, Any],
    config_path: Path,
    source_path: Path,
) -> dict[str, Any]:
    frames = episode.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"Episode JSON must contain a non-empty 'frames' list: {source_path}")

    action_horizon = int(episode.get("action_horizon", 10))
    if action_horizon <= 0:
        raise ValueError(f"Invalid action_horizon in {source_path}: {action_horizon}")

    step_penalty = float(config["step_penalty"])
    terminal_success_reward = float(config["terminal_success_reward"])
    terminal_failure_reward = float(config["terminal_failure_reward"])
    step_chunk_penalty = float(action_horizon * step_penalty)

    rewarded_episode = copy.deepcopy(episode)
    rewarded_frames = rewarded_episode["frames"]

    total_step_rewards: list[float] = []
    for index, frame in enumerate(rewarded_frames):
        if "reward.inbuilt_goal_chunk_step_reward" not in frame:
            raise KeyError(
                f"Missing 'reward.inbuilt_goal_chunk_step_reward' in frame {index} of {source_path}"
            )

        terminal_goal_reward = 0.0
        if index == len(rewarded_frames) - 1:
            post_final = bool(frame.get("post_action_horizon.success_eval.final_cond", False))
            terminal_goal_reward = terminal_success_reward if post_final else terminal_failure_reward

        inbuilt_goal_chunk_step_reward = float(frame["reward.inbuilt_goal_chunk_step_reward"])
        total_step_reward = inbuilt_goal_chunk_step_reward + step_chunk_penalty + terminal_goal_reward

        frame["reward.step_chunk_penalty"] = step_chunk_penalty
        frame["reward.terminal_goal_reward"] = terminal_goal_reward
        frame["reward.total_step_reward"] = total_step_reward
        total_step_rewards.append(total_step_reward)

    rewarded_episode["reward_config_path"] = str(config_path)
    rewarded_episode["reward_config_name"] = config_path.name
    rewarded_episode["reward_summary"] = {
        "step_penalty": step_penalty,
        "step_chunk_penalty": step_chunk_penalty,
        "terminal_success_reward": terminal_success_reward,
        "terminal_failure_reward": terminal_failure_reward,
        "num_frames": len(rewarded_frames),
        "min_total_step_reward": min(total_step_rewards) if total_step_rewards else 0.0,
        "max_total_step_reward": max(total_step_rewards) if total_step_rewards else 0.0,
        "mean_total_step_reward": (
            sum(total_step_rewards) / len(total_step_rewards) if total_step_rewards else 0.0
        ),
    }
    return rewarded_episode


def process_episode_json(
    episode_json_path: Path,
    *,
    input_dir: Path,
    output_dir: Path,
    overwrite: bool,
    config: dict[str, Any],
    config_path: Path,
) -> tuple[str, Path, str | None]:
    output_path = resolve_output_path(episode_json_path, input_dir, output_dir)
    if output_path.exists() and not overwrite:
        return "skipped_existing", episode_json_path, None

    episode = load_json(episode_json_path)
    rewarded_episode = add_chunk_final_rewards(episode, config, config_path, episode_json_path)
    dump_json(output_path, rewarded_episode)
    return "written", episode_json_path, None


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    config_path = args.config.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    config = load_json(config_path)
    validate_config(config, config_path)

    episode_json_paths = find_chunk_episode_jsons(input_dir)
    if not episode_json_paths:
        raise FileNotFoundError(f"No episode_*_chunks.json files found under {input_dir}")
    if args.workers <= 0:
        raise ValueError("--workers must be > 0")

    written = 0
    skipped_existing = 0
    failed: list[tuple[Path, str]] = []

    progress = tqdm(total=len(episode_json_paths), desc="Chunk final rewards", unit="json")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_path = {
            executor.submit(
                process_episode_json,
                episode_json_path,
                input_dir=input_dir,
                output_dir=output_dir,
                overwrite=args.overwrite,
                config=config,
                config_path=config_path,
            ): episode_json_path
            for episode_json_path in episode_json_paths
        }

        for future in as_completed(future_to_path):
            episode_json_path = future_to_path[future]
            progress.set_postfix_str(episode_json_path.parent.name)
            try:
                status, _, error_message = future.result()
                if status == "written":
                    written += 1
                elif status == "skipped_existing":
                    skipped_existing += 1
                else:
                    failed.append((episode_json_path, error_message or "Unknown processing error"))
            except Exception as exc:
                failed.append((episode_json_path, f"{type(exc).__name__}: {exc}"))
                tqdm.write(f"[ERROR] {episode_json_path}")
                tqdm.write(f"        {type(exc).__name__}: {exc}")
            finally:
                progress.update(1)
    if hasattr(progress, "close"):
        progress.close()

    print(f"input_dir={input_dir}")
    print(f"config_path={config_path}")
    print(f"output_dir={output_dir}")
    print(f"workers={args.workers}")
    print(f"episode_jsons_found={len(episode_json_paths)}")
    print(f"episode_jsons_written={written}")
    print(f"episode_jsons_skipped_existing={skipped_existing}")
    print(f"episode_jsons_failed={len(failed)}")
    if failed:
        print("failed_files:")
        for path, error in failed:
            print(f"- {path}: {error}")


if __name__ == "__main__":
    main()
