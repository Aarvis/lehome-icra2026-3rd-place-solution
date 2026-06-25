from __future__ import annotations

import argparse
import re
from pathlib import Path

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

from add_rewards_to_augmented_episode import add_rewards
from add_rewards_to_augmented_episode import dump_json
from add_rewards_to_augmented_episode import infer_reward_config_path
from add_rewards_to_augmented_episode import load_json


_ACTION_HORIZON_NAME_PATTERN = re.compile(r"_AH\d+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively scan a directory for action-horizon augmented episode JSON files and "
            "write reward-annotated copies named <episode_stem>_rewards.json beside each input file."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Root directory to scan recursively for augmented episode JSON files.",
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
        help="Overwrite existing output files named *_rewards.json.",
    )
    return parser.parse_args()


def is_augmented_episode_json(path: Path) -> bool:
    if path.name.startswith(".") or path.suffix.lower() != ".json":
        return False
    if path.stem.endswith("_rewards") or path.stem.endswith("_with_rewards") or path.stem.endswith("_with_mc"):
        return False
    return _ACTION_HORIZON_NAME_PATTERN.search(path.stem) is not None


def find_augmented_episode_jsons(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.rglob("*.json") if is_augmented_episode_json(path))


def resolve_output_path(episode_json: Path) -> Path:
    return episode_json.with_name(f"{episode_json.stem}_rewards.json")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    config_dir = args.config_dir.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    episode_json_paths = find_augmented_episode_jsons(input_dir)
    written = 0
    skipped_existing = 0

    progress = tqdm(episode_json_paths, desc="Adding rewards", unit="json")
    for episode_json_path in progress:
        progress.set_postfix_str(episode_json_path.parent.name)
        output_path = resolve_output_path(episode_json_path)
        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue

        episode = load_json(episode_json_path)
        if "source_garment_name" not in episode:
            raise KeyError(f"Episode JSON is missing 'source_garment_name': {episode_json_path}")
        if "action_horizon" not in episode:
            raise KeyError(f"Episode JSON is missing 'action_horizon': {episode_json_path}")

        config_path = infer_reward_config_path(episode["source_garment_name"], config_dir)
        config = load_json(config_path)
        rewarded_episode = add_rewards(episode, config, config_path)
        dump_json(output_path, rewarded_episode)
        written += 1

    print(f"episode_jsons_found={len(episode_json_paths)}")
    print(f"episode_jsons_written={written}")
    print(f"episode_jsons_skipped_existing={skipped_existing}")


if __name__ == "__main__":
    main()
