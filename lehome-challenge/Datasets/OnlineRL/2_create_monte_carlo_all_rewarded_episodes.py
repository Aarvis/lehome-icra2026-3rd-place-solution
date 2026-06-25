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
DEFAULT_REWARD_KEY = "reward.total_step_reward"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively scan a directory for OnlineRL reward-annotated chunk episode JSON files and "
            "write Monte Carlo critic copies named <episode_stem>_with_mc.json."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Root directory to scan recursively for reward-annotated chunk episode JSON files.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="OnlineRL config path. Default: Datasets/OnlineRL/config.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory. Relative directory structure is mirrored there.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files named *_with_mc.json.",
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


def is_rewarded_chunk_episode_json(path: Path) -> bool:
    if path.name.startswith(".") or path.suffix.lower() != ".json":
        return False
    if path.stem.endswith("_with_mc"):
        return False
    if not path.stem.endswith("_chunks"):
        return False
    return True


def find_rewarded_episode_jsons(input_dir: Path) -> list[Path]:
    candidates = sorted(path for path in input_dir.rglob("*.json") if is_rewarded_chunk_episode_json(path))
    rewarded_paths: list[Path] = []
    progress = tqdm(candidates, total=len(candidates), desc="Scanning reward JSONs", unit="json")
    for path in progress:
        if hasattr(progress, "set_postfix_str"):
            progress.set_postfix_str(f"valid={len(rewarded_paths)}")
        try:
            payload = load_json(path)
        except Exception:
            continue
        frames = payload.get("frames")
        if isinstance(frames, list) and frames and DEFAULT_REWARD_KEY in frames[0]:
            rewarded_paths.append(path)
            if hasattr(progress, "set_postfix_str"):
                progress.set_postfix_str(f"valid={len(rewarded_paths)}")
    if hasattr(progress, "close"):
        progress.close()
    return rewarded_paths


def resolve_output_path(input_path: Path, input_dir: Path, output_dir: Path) -> Path:
    output_name = f"{input_path.stem}_with_mc.json"
    return output_dir / input_path.relative_to(input_dir).with_name(output_name)


def compute_discounted_return(
    start_frame_index: int,
    frame_index_to_position: dict[int, int],
    frames: list[dict[str, Any]],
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


def add_monte_carlo_returns(episode: dict[str, Any], mc_config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    if "frames" not in episode or not isinstance(episode["frames"], list):
        raise ValueError("Episode JSON must contain a 'frames' list")
    if "action_horizon" not in episode:
        raise KeyError("Episode JSON must contain 'action_horizon'")

    frames = episode["frames"]
    if not frames:
        raise ValueError("Episode JSON contains an empty 'frames' list")

    reward_key = DEFAULT_REWARD_KEY
    gamma = float(mc_config["discount_factor"])
    stride = int(episode["action_horizon"])

    if reward_key not in frames[0]:
        raise KeyError(f"Reward key '{reward_key}' not found in frame data")

    frame_index_to_position = {int(frame.get("frame_index", position)): position for position, frame in enumerate(frames)}

    critic_episode = copy.deepcopy(episode)
    mc_returns: list[float] = []

    for frame in critic_episode["frames"]:
        start_frame_index = int(frame.get("frame_index"))
        monte_carlo_return, contributing_frame_indices = compute_discounted_return(
            start_frame_index=start_frame_index,
            frame_index_to_position=frame_index_to_position,
            frames=critic_episode["frames"],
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

    critic_episode["monte_carlo_config_path"] = str(config_path)
    critic_episode["monte_carlo_config_name"] = config_path.name
    critic_episode["critic.discount_factor"] = gamma
    critic_episode["critic.reward_key"] = reward_key
    critic_episode["critic.return_stride"] = stride
    critic_episode["critic_summary"] = {
        "num_frames": len(critic_episode["frames"]),
        "min_monte_carlo_return": min(mc_returns) if mc_returns else 0.0,
        "max_monte_carlo_return": max(mc_returns) if mc_returns else 0.0,
        "mean_monte_carlo_return": sum(mc_returns) / len(mc_returns) if mc_returns else 0.0,
    }
    return critic_episode


def validate_config(config: dict[str, Any], config_path: Path) -> None:
    required_keys = ["discount_factor"]
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise KeyError(f"Missing keys in {config_path}: {', '.join(missing)}")


def process_episode_json(
    episode_json_path: Path,
    *,
    input_dir: Path,
    output_dir: Path,
    overwrite: bool,
    mc_config: dict[str, Any],
    config_path: Path,
) -> tuple[str, Path, str | None]:
    output_path = resolve_output_path(episode_json_path, input_dir, output_dir)
    if output_path.exists() and not overwrite:
        return "skipped_existing", episode_json_path, None

    episode = load_json(episode_json_path)
    critic_episode = add_monte_carlo_returns(episode, mc_config, config_path)
    dump_json(output_path, critic_episode)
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

    mc_config = load_json(config_path)
    validate_config(mc_config, config_path)

    episode_json_paths = find_rewarded_episode_jsons(input_dir)
    if not episode_json_paths:
        raise FileNotFoundError(
            f"No reward-annotated chunk episode JSONs with '{DEFAULT_REWARD_KEY}' found under {input_dir}"
        )
    if args.workers <= 0:
        raise ValueError("--workers must be > 0")

    written = 0
    skipped_existing = 0
    failed: list[tuple[Path, str]] = []

    progress = tqdm(total=len(episode_json_paths), desc="Adding MC returns", unit="json")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_path = {
            executor.submit(
                process_episode_json,
                episode_json_path,
                input_dir=input_dir,
                output_dir=output_dir,
                overwrite=args.overwrite,
                mc_config=mc_config,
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
