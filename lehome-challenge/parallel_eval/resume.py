from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import load_json


@dataclass(frozen=True)
class ResumeGarmentState:
    garment_name: str
    parent_metrics_path: Path | None
    prefix_metrics: list[dict[str, Any]]
    start_episode: int
    parent_run_dir: Path
    recovered_from_log: bool = False
    recovery_log_path: Path | None = None
    recovery_progress_path: Path | None = None


def contiguous_valid_prefix(
    metrics: list[dict[str, Any]],
    target_episodes: int,
) -> list[dict[str, Any]]:
    """Return valid episode rows starting at episode zero without gaps."""
    by_episode: dict[int, dict[str, Any]] = {}
    for metric in metrics:
        try:
            episode = int(metric.get("episode", -1))
        except (TypeError, ValueError):
            continue
        if episode < 0 or episode >= target_episodes or metric.get("error") is not None:
            continue
        by_episode.setdefault(episode, metric)

    prefix: list[dict[str, Any]] = []
    for episode in range(target_episodes):
        metric = by_episode.get(episode)
        if metric is None:
            break
        prefix.append(dict(metric))
    return prefix


def advance_garment_reset_rng(rng: Any, skipped_episodes: int) -> None:
    """Consume the six scalar uniform draws used by each garment reset."""
    if skipped_episodes < 0:
        raise ValueError("skipped_episodes must be >= 0")
    if not hasattr(rng, "uniform"):
        raise TypeError("Garment RNG must provide uniform().")
    for _ in range(int(skipped_episodes) * 6):
        rng.uniform(0.0, 1.0)


def recover_metrics_from_worker_log(
    log_path: Path,
    *,
    episodes_done: int,
    target_episodes: int,
    success_grace_steps: int,
) -> list[dict[str, Any]]:
    """Recover completed episode outcomes from a time-analytics worker log."""
    if episodes_done < 0:
        raise ValueError("episodes_done must be >= 0")
    if success_grace_steps < 0:
        raise ValueError("success_grace_steps must be >= 0")

    metrics: list[dict[str, Any]] = []
    success_seen = False
    episode_error = False
    with open(log_path, "r", encoding="utf-8", errors="replace") as log_file:
        for raw_line in log_file:
            line = raw_line.strip()
            if "[Success Check] Final result: Success" in line:
                # The environment checks success repeatedly. Any successful check
                # makes the whole episode successful; duplicate lines are not episodes.
                success_seen = True

            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("event") == "chunk_timing":
                episode_error = episode_error or event.get("finalized_reason") == "episode_error"
                continue
            if event.get("event") != "episode_timing":
                continue

            episode = int(event.get("episode_index", -1))
            num_env_steps = int(event.get("num_env_steps", 0))
            if episode != len(metrics):
                raise ValueError(
                    f"Non-contiguous episode timing in {log_path}: "
                    f"expected {len(metrics)}, found {episode}."
                )
            success = bool(success_seen)
            length = max(
                0,
                num_env_steps - success_grace_steps if success else num_env_steps,
            )
            timing = {
                key: value
                for key, value in event.items()
                if key
                not in {
                    "event",
                    "worker_id",
                    "garment_name",
                    "episode_index",
                }
            }
            metrics.append(
                {
                    "episode": episode,
                    "return": None,
                    "length": length,
                    "success": success,
                    "error": (
                        "Recovered log indicates episode_error."
                        if episode_error
                        else None
                    ),
                    "time_analytics": timing,
                    "recovered_from_log": True,
                    "return_available": False,
                }
            )
            success_seen = False
            episode_error = False

    expected = min(int(episodes_done), int(target_episodes))
    if len(metrics) < expected:
        raise ValueError(
            f"Worker log {log_path} contains {len(metrics)} completed episode timing "
            f"records, but progress reports {episodes_done} completed episodes."
        )
    return metrics[:expected]


def load_parent_worker_states(
    parent_run_dir: Path,
    target_episodes: int,
    success_grace_steps: int = 60,
) -> dict[str, ResumeGarmentState]:
    """Load resumable per-garment metrics from a previous run."""
    workers_dir = parent_run_dir / "workers"
    if not workers_dir.is_dir():
        raise FileNotFoundError(f"Parent workers directory not found: {workers_dir}")

    states: dict[str, ResumeGarmentState] = {}
    for metrics_path in sorted(workers_dir.glob("worker_*.json")):
        if metrics_path.name.endswith(".progress.json"):
            continue
        payload = load_json(metrics_path)
        garment_name = str(payload.get("garment_name", "")).strip()
        if not garment_name:
            continue
        if garment_name in states:
            raise ValueError(
                "Resume does not support duplicate garment workers in one parent run: "
                f"{garment_name}"
            )
        prefix = contiguous_valid_prefix(
            list(payload.get("metrics", [])),
            target_episodes=target_episodes,
        )
        states[garment_name] = ResumeGarmentState(
            garment_name=garment_name,
            parent_metrics_path=metrics_path.resolve(),
            prefix_metrics=prefix,
            start_episode=len(prefix),
            parent_run_dir=parent_run_dir.resolve(),
        )

    for progress_path in sorted(workers_dir.glob("worker_*.progress.json")):
        progress = load_json(progress_path)
        garment_name = str(progress.get("garment_name", "")).strip()
        episodes_done = int(progress.get("episodes_done", 0))
        if not garment_name or garment_name in states or episodes_done <= 0:
            continue

        base_name = progress_path.name[: -len(".progress.json")]
        log_path = progress_path.with_name(f"{base_name}.log")
        if not log_path.is_file():
            raise ValueError(
                f"Parent worker {garment_name} has {episodes_done} completed episodes "
                f"but has neither metrics JSON nor worker log {log_path}."
            )
        recovered_metrics = recover_metrics_from_worker_log(
            log_path,
            episodes_done=episodes_done,
            target_episodes=target_episodes,
            success_grace_steps=success_grace_steps,
        )
        prefix = contiguous_valid_prefix(
            recovered_metrics,
            target_episodes=target_episodes,
        )
        states[garment_name] = ResumeGarmentState(
            garment_name=garment_name,
            parent_metrics_path=None,
            prefix_metrics=prefix,
            start_episode=len(prefix),
            parent_run_dir=parent_run_dir.resolve(),
            recovered_from_log=True,
            recovery_log_path=log_path.resolve(),
            recovery_progress_path=progress_path.resolve(),
        )

    return states


def load_resume_parent_config(parent_run_dir: Path) -> dict[str, Any]:
    config_path = parent_run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Parent config not found: {config_path}")
    return load_json(config_path)


def load_parent_progress_counts(parent_run_dir: Path) -> dict[str, int]:
    """Load the latest completed count for parent workers without metrics JSON."""
    counts: dict[str, int] = {}
    workers_dir = parent_run_dir / "workers"
    for progress_path in sorted(workers_dir.glob("worker_*.progress.json")):
        payload = load_json(progress_path)
        garment_name = str(payload.get("garment_name", "")).strip()
        if garment_name:
            counts[garment_name] = int(payload.get("episodes_done", 0))
    return counts
