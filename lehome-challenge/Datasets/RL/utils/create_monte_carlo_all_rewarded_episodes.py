from __future__ import annotations

import argparse
from pathlib import Path

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

from create_monte_carlo_critic_dataset import DEFAULT_MONTE_CARLO_CONFIG_PATH
from create_monte_carlo_critic_dataset import add_monte_carlo_returns
from create_monte_carlo_critic_dataset import dump_json
from create_monte_carlo_critic_dataset import load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively scan a directory for reward-annotated episode JSON files and write "
            "Monte Carlo critic copies named <episode_stem>_with_mc.json beside each input file."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Root directory to scan recursively for reward-annotated episode JSON files.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_MONTE_CARLO_CONFIG_PATH,
        help="Monte Carlo config path. Defaults to Datasets/RL/config/monte_carlo_config.json.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files named *_with_mc.json.",
    )
    return parser.parse_args()


def is_rewarded_episode_json(path: Path) -> bool:
    if path.name.startswith(".") or path.suffix.lower() != ".json":
        return False
    if path.stem.endswith("_with_mc"):
        return False
    return path.stem.endswith("_rewards") or path.stem.endswith("_with_rewards")


def find_rewarded_episode_jsons(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.rglob("*.json") if is_rewarded_episode_json(path))


def resolve_output_path(episode_json: Path) -> Path:
    return episode_json.with_name(f"{episode_json.stem}_with_mc.json")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    config_path = args.config.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    mc_config = load_json(config_path)
    episode_json_paths = find_rewarded_episode_jsons(input_dir)
    written = 0
    skipped_existing = 0

    progress = tqdm(episode_json_paths, desc="Adding Monte Carlo returns", unit="json")
    for episode_json_path in progress:
        progress.set_postfix_str(episode_json_path.parent.name)
        output_path = resolve_output_path(episode_json_path)
        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue

        episode = load_json(episode_json_path)
        critic_episode = add_monte_carlo_returns(episode, mc_config, config_path)
        dump_json(output_path, critic_episode)
        written += 1

    print(f"episode_jsons_found={len(episode_json_paths)}")
    print(f"episode_jsons_written={written}")
    print(f"episode_jsons_skipped_existing={skipped_existing}")


if __name__ == "__main__":
    main()
