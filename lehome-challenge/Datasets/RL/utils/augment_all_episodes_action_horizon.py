from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

from augment_episode_action_horizon import augment_episode
from augment_episode_action_horizon import infer_reward_config_path
from augment_episode_action_horizon import load_episode
from augment_episode_action_horizon import load_json


_AUGMENTED_NAME_PATTERN = re.compile(r"_AH\d+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively scan a directory for raw episode JSON files and create action-horizon "
            "augmented copies named <episode_stem>_AH<action_horizon>.json beside each source file."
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
        required=True,
        help="Number of action steps to attach to each frame.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config",
        help="Directory containing *_reward_config.json files. Default: Datasets/RL/config",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files named *_AH<action_horizon>.json.",
    )
    return parser.parse_args()


def is_raw_episode_json(path: Path) -> bool:
    if path.name.startswith("."):
        return False
    if not path.name.startswith("episode_") or path.suffix.lower() != ".json":
        return False
    if "_action_horizon_" in path.stem:
        return False
    if _AUGMENTED_NAME_PATTERN.search(path.stem):
        return False
    return True


def find_episode_jsons(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.rglob("*.json") if is_raw_episode_json(path))


def resolve_output_path(episode_json: Path, action_horizon: int) -> Path:
    return episode_json.with_name(f"{episode_json.stem}_AH{action_horizon}.json")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    config_dir = args.config_dir.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    episode_json_paths = find_episode_jsons(input_dir)
    written = 0
    skipped_existing = 0
    failed: list[tuple[Path, str]] = []

    progress = tqdm(episode_json_paths, desc="Augmenting episodes", unit="json")
    for episode_json_path in progress:
        progress.set_postfix_str(episode_json_path.parent.name)
        output_path = resolve_output_path(episode_json_path, args.action_horizon)
        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue
        try:
            episode = load_episode(episode_json_path)
            if "source_garment_name" not in episode:
                raise KeyError(f"Episode JSON is missing 'source_garment_name': {episode_json_path}")

            reward_config_path = infer_reward_config_path(episode["source_garment_name"], config_dir)
            reward_config = load_json(reward_config_path)
            augmented_episode = augment_episode(
                episode=episode,
                action_horizon=args.action_horizon,
                padding_mode="truncate",
                reward_config=reward_config,
                reward_config_path=reward_config_path,
            )
            write_json(output_path, augmented_episode)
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
        failure_log_path = input_dir / f"augment_all_episodes_action_horizon_errors_AH{args.action_horizon}.log"
        with failure_log_path.open("w", encoding="utf-8") as handle:
            for episode_json_path, message in failed:
                handle.write(f"{episode_json_path}\n")
                handle.write(f"{message}\n\n")
        print(f"failure_log={failure_log_path}")


if __name__ == "__main__":
    main()
