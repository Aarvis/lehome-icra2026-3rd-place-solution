from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from dataset import build_convnext_image_transform
from model import ClothFoldingCritic
from model import CriticModelConfig

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


DEFAULT_GLOB = "*.json"
DEFAULT_MULTI_SAMPLE_KEY = "multi_sample.action_chunks"
DISTILLED_PREFIX = "distilled_action_horizon.action_"
ESTIMATED_RETURN_KEY = "estimated_crtic.monte_carlo_return"
ACTION_UPDATED_KEY = "action_updated"
CRITIC_RETURN_KEY = "critic.monte_carlo_return"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load a trained critic, score the existing action chunk and multi-sample candidate chunks "
            "for every frame in every JSON under a directory, and write distilled action chunks."
        )
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing episode JSON files.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a saved critic checkpoint.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory to write mirrored output JSONs. Defaults to <input_dir>_with_distilled_critic.",
    )
    parser.add_argument("--glob", default=DEFAULT_GLOB, help=f"Filename glob. Default: {DEFAULT_GLOB}")
    parser.add_argument("--recursive", action="store_true", help="Scan recursively under input_dir.")
    parser.add_argument("--project-root", type=Path, help="Optional root used to resolve relative image paths.")
    parser.add_argument(
        "--difference-threshold",
        type=float,
        required=True,
        help="Threshold applied to the difference between the best-ranked chunk and the existing chunk.",
    )
    parser.add_argument(
        "--difference-metric",
        choices=("l2", "max_abs", "mean_abs"),
        default="l2",
        help="Metric used to compare the best-ranked chunk against the existing chunk. Default: l2",
    )
    parser.add_argument(
        "--multi-sample-key",
        default=DEFAULT_MULTI_SAMPLE_KEY,
        help=f"Frame key containing candidate chunks. Default: {DEFAULT_MULTI_SAMPLE_KEY}",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Candidate scoring batch size on the critic model. Default: 64",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("auto", "none", "bfloat16", "float16"),
        default="auto",
        help=(
            "Optional autocast dtype for critic inference. "
            "'auto' uses bfloat16 on CUDA and disables autocast elsewhere. Default: auto"
        ),
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output JSONs.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[ClothFoldingCritic, CriticModelConfig]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = CriticModelConfig(**checkpoint["model_config"])
    model = ClothFoldingCritic(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, model_config


def resolve_episode_json_paths(input_dir: Path, pattern: str, recursive: bool) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    iterator = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    paths = sorted(path.resolve() for path in iterator if path.is_file())
    if not paths:
        raise ValueError(f"No JSON files matching '{pattern}' found in {input_dir}")
    return paths


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def remove_multi_sample_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            key: remove_multi_sample_fields(value)
            for key, value in obj.items()
            if not str(key).startswith("multi_sample.")
        }
    if isinstance(obj, list):
        return [remove_multi_sample_fields(value) for value in obj]
    return obj


def resolve_output_dir(input_dir: Path, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir.resolve()
    return input_dir.resolve().parent / f"{input_dir.resolve().name}_with_distilled_critic"


def resolve_project_root(episode_json_path: Path, explicit_project_root: Path | None) -> Path:
    if explicit_project_root is not None:
        return explicit_project_root.resolve()
    return episode_json_path.resolve().parents[2]


def resolve_image_path(image_path: str, project_root: Path) -> Path:
    path = Path(image_path)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def load_rgb_image(image_path: Path):
    with Image.open(image_path) as image:
        return image.convert("RGB")


def infer_action_horizon(frame: dict[str, Any]) -> int:
    indices: list[int] = []
    for key in frame:
        if key.startswith("action_horizon.action_"):
            indices.append(int(key.rsplit("_", 1)[-1]))
    if not indices:
        raise KeyError("No action_horizon.action_<k> fields found in frame")
    return max(indices) + 1


def get_existing_action_chunk(frame: dict[str, Any], *, action_horizon: int) -> np.ndarray:
    actions = []
    for offset in range(action_horizon):
        key = f"action_horizon.action_{offset}"
        if key not in frame:
            raise KeyError(f"Missing required frame key: {key}")
        action = np.asarray(frame[key], dtype=np.float32).reshape(-1)
        if action.shape[0] != 12:
            raise ValueError(f"Expected 12D action at {key}, got shape {action.shape}")
        actions.append(action)
    return np.stack(actions, axis=0)


def get_candidate_action_chunks(frame: dict[str, Any], *, multi_sample_key: str, action_horizon: int) -> np.ndarray:
    candidate_data = frame.get(multi_sample_key)
    if candidate_data is None:
        return np.zeros((0, action_horizon, 12), dtype=np.float32)

    candidates = np.asarray(candidate_data, dtype=np.float32)
    if candidates.ndim != 3:
        raise ValueError(f"{multi_sample_key} must have shape (K,T,D), got {candidates.shape}")
    if candidates.shape[1] != action_horizon:
        raise ValueError(
            f"{multi_sample_key} action horizon mismatch. Expected {action_horizon}, got {candidates.shape[1]}"
        )
    if candidates.shape[2] != 12:
        raise ValueError(f"{multi_sample_key} action dim mismatch. Expected 12, got {candidates.shape[2]}")
    return candidates


def flatten_action_chunks(action_chunks: np.ndarray) -> torch.Tensor:
    if action_chunks.ndim != 3:
        raise ValueError(f"Expected action_chunks shape (N,T,D), got {action_chunks.shape}")
    return torch.tensor(action_chunks.reshape(action_chunks.shape[0], -1), dtype=torch.float32)


def build_observation_tensors(
    *,
    frame: dict[str, Any],
    project_root: Path,
    image_transform,
) -> dict[str, torch.Tensor]:
    top_path = resolve_image_path(frame["observation.image.top_rgb_frame"], project_root)
    left_path = resolve_image_path(frame["observation.image.left_rgb_frame"], project_root)
    right_path = resolve_image_path(frame["observation.image.right_rgb_frame"], project_root)
    return {
        "top_image": image_transform(load_rgb_image(top_path)),
        "left_image": image_transform(load_rgb_image(left_path)),
        "right_image": image_transform(load_rgb_image(right_path)),
        "state": torch.tensor(frame["observation.state"], dtype=torch.float32),
    }


def resolve_amp_dtype(device: torch.device, amp_dtype: str) -> torch.dtype | None:
    if device.type != "cuda" or amp_dtype == "none":
        return None
    if amp_dtype == "auto":
        return torch.bfloat16
    if amp_dtype == "bfloat16":
        return torch.bfloat16
    if amp_dtype == "float16":
        return torch.float16
    raise ValueError(f"Unsupported amp dtype: {amp_dtype}")


def make_autocast_context(device: torch.device, amp_dtype: torch.dtype | None):
    if device.type != "cuda" or amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def encode_observation_features(
    model: ClothFoldingCritic,
    *,
    observation: dict[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> torch.Tensor:
    with torch.inference_mode():
        with make_autocast_context(device, amp_dtype):
            top_image = observation["top_image"].unsqueeze(0).to(device, non_blocking=True)
            left_image = observation["left_image"].unsqueeze(0).to(device, non_blocking=True)
            right_image = observation["right_image"].unsqueeze(0).to(device, non_blocking=True)
            state = observation["state"].unsqueeze(0).to(device, non_blocking=True)
            image_features = model.image_encoder(top_image, left_image, right_image)
            state_features = model.state_encoder(state)
            return torch.cat([image_features, state_features], dim=-1)


def score_action_chunks(
    model: ClothFoldingCritic,
    *,
    observation_features: torch.Tensor,
    action_chunks_flat: torch.Tensor,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> torch.Tensor:
    scores = []
    num_candidates = action_chunks_flat.shape[0]
    with torch.inference_mode():
        for start in range(0, num_candidates, batch_size):
            end = min(start + batch_size, num_candidates)
            batch_actions = action_chunks_flat[start:end].to(device, non_blocking=True)
            batch_len = end - start

            with make_autocast_context(device, amp_dtype):
                action_features = model.action_encoder(batch_actions)
                shared_features = observation_features.expand(batch_len, -1)
                fused_features = torch.cat([shared_features, action_features], dim=-1)
                batch_scores = model.critic_head(fused_features).squeeze(-1).cpu()
            scores.append(batch_scores)
    return torch.cat(scores, dim=0)


def compute_chunk_difference(chunk_a: np.ndarray, chunk_b: np.ndarray, *, metric: str) -> float:
    delta = np.asarray(chunk_a, dtype=np.float32) - np.asarray(chunk_b, dtype=np.float32)
    if metric == "l2":
        return float(np.linalg.norm(delta.reshape(-1)))
    if metric == "max_abs":
        return float(np.max(np.abs(delta)))
    if metric == "mean_abs":
        return float(np.mean(np.abs(delta)))
    raise ValueError(f"Unsupported difference metric: {metric}")


def summarize_signed_differences(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": float(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p99": float(np.percentile(arr, 99)),
        "p95": float(np.percentile(arr, 95)),
        "p5": float(np.percentile(arr, 5)),
    }


def apply_distillation_to_frame(
    *,
    frame: dict[str, Any],
    project_root: Path,
    model: ClothFoldingCritic,
    image_transform,
    device: torch.device,
    difference_threshold: float,
    difference_metric: str,
    multi_sample_key: str,
    batch_size: int,
    amp_dtype: torch.dtype | None,
) -> tuple[dict[str, Any], float | None]:
    action_horizon = infer_action_horizon(frame)
    existing_chunk = get_existing_action_chunk(frame, action_horizon=action_horizon)
    candidate_chunks = get_candidate_action_chunks(frame, multi_sample_key=multi_sample_key, action_horizon=action_horizon)

    all_chunks = np.concatenate([existing_chunk[np.newaxis, ...], candidate_chunks], axis=0)
    observation = build_observation_tensors(frame=frame, project_root=project_root, image_transform=image_transform)
    observation_features = encode_observation_features(
        model,
        observation=observation,
        device=device,
        amp_dtype=amp_dtype,
    )
    scores = score_action_chunks(
        model,
        observation_features=observation_features,
        action_chunks_flat=flatten_action_chunks(all_chunks),
        batch_size=batch_size,
        device=device,
        amp_dtype=amp_dtype,
    )

    best_index = int(torch.argmax(scores).item())
    best_chunk = all_chunks[best_index]
    best_score = float(scores[best_index].item())
    existing_score = float(scores[0].item())
    difference_value = compute_chunk_difference(best_chunk, existing_chunk, metric=difference_metric)

    keep_candidate = best_index != 0 and difference_value > difference_threshold
    distilled_chunk = best_chunk if keep_candidate else existing_chunk
    action_updated = bool(keep_candidate)
    distilled_score = best_score if action_updated else existing_score
    critic_return = frame.get(CRITIC_RETURN_KEY)
    signed_return_delta = None
    if critic_return is not None:
        signed_return_delta = float(distilled_score) - float(critic_return)

    updated_frame = remove_multi_sample_fields(dict(frame))
    for offset in range(action_horizon):
        updated_frame[f"{DISTILLED_PREFIX}{offset}"] = np.asarray(distilled_chunk[offset], dtype=np.float32).tolist()
    updated_frame[ACTION_UPDATED_KEY] = action_updated
    updated_frame[ESTIMATED_RETURN_KEY] = float(distilled_score)
    return updated_frame, signed_return_delta


def process_episode(
    *,
    episode_json_path: Path,
    output_path: Path,
    model: ClothFoldingCritic,
    image_transform,
    device: torch.device,
    project_root: Path | None,
    difference_threshold: float,
    difference_metric: str,
    multi_sample_key: str,
    batch_size: int,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    episode = load_json(episode_json_path)
    frames = episode.get("frames")
    if not isinstance(frames, list):
        raise ValueError(f"Episode JSON must contain a frames list: {episode_json_path}")

    resolved_project_root = resolve_project_root(episode_json_path, project_root)
    output_episode = remove_multi_sample_fields(dict(episode))
    output_frames = []
    updated_count = 0
    updated_return_deltas: list[float] = []
    not_updated_return_deltas: list[float] = []
    frame_progress = tqdm(
        total=len(frames),
        desc=f"Frames {episode_json_path.name}",
        unit="frame",
        leave=True,
    )
    try:
        for frame in frames:
            updated_frame, signed_return_delta = apply_distillation_to_frame(
                frame=frame,
                project_root=resolved_project_root,
                model=model,
                image_transform=image_transform,
                device=device,
                difference_threshold=difference_threshold,
                difference_metric=difference_metric,
                multi_sample_key=multi_sample_key,
                batch_size=batch_size,
                amp_dtype=amp_dtype,
            )
            if updated_frame.get(ACTION_UPDATED_KEY):
                updated_count += 1
            if signed_return_delta is not None and updated_frame.get(ACTION_UPDATED_KEY):
                updated_return_deltas.append(float(signed_return_delta))
            if signed_return_delta is not None and not updated_frame.get(ACTION_UPDATED_KEY):
                not_updated_return_deltas.append(float(signed_return_delta))
            output_frames.append(updated_frame)
            frame_progress.set_postfix(updated=updated_count, refresh=False)
            frame_progress.update(1)
    finally:
        frame_progress.close()
    output_episode["frames"] = output_frames
    output_episode["distillation_summary"] = {
        "frames_total": int(len(output_frames)),
        "frames_action_updated": int(updated_count),
        "updated_signed_return_delta": summarize_signed_differences(updated_return_deltas),
        "not_updated_signed_return_delta": summarize_signed_differences(not_updated_return_deltas),
    }
    dump_json(output_path, output_episode)
    return {
        "frames_total": int(len(output_frames)),
        "frames_action_updated": int(updated_count),
        "updated_signed_return_deltas": updated_return_deltas,
        "not_updated_signed_return_deltas": not_updated_return_deltas,
    }


def main() -> None:
    args = parse_args()
    if args.difference_threshold < 0:
        raise ValueError("--difference-threshold must be >= 0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")

    device = torch.device(args.device)
    amp_dtype = resolve_amp_dtype(device, str(args.amp_dtype))
    model, model_config = load_checkpoint(args.checkpoint.resolve(), device)
    image_transform = build_convnext_image_transform(model_config.backbone_name)

    input_dir = args.input_dir.resolve()
    output_dir = resolve_output_dir(input_dir, args.output_dir)
    episode_json_paths = resolve_episode_json_paths(input_dir, args.glob, args.recursive)
    frames_total = 0
    frames_action_updated = 0
    updated_return_deltas_all: list[float] = []
    not_updated_return_deltas_all: list[float] = []

    for episode_json_path in tqdm(episode_json_paths, desc="Episodes", unit="episode"):
        relative_path = episode_json_path.relative_to(input_dir)
        output_path = (output_dir / relative_path).resolve()
        if output_path.exists() and not args.overwrite:
            continue

        episode_stats = process_episode(
            episode_json_path=episode_json_path,
            output_path=output_path,
            model=model,
            image_transform=image_transform,
            device=device,
            project_root=args.project_root,
            difference_threshold=float(args.difference_threshold),
            difference_metric=str(args.difference_metric),
            multi_sample_key=str(args.multi_sample_key),
            batch_size=int(args.batch_size),
            amp_dtype=amp_dtype,
        )
        frames_total += int(episode_stats["frames_total"])
        frames_action_updated += int(episode_stats["frames_action_updated"])
        updated_return_deltas_all.extend(episode_stats["updated_signed_return_deltas"])
        not_updated_return_deltas_all.extend(episode_stats["not_updated_signed_return_deltas"])

    delta_summary = summarize_signed_differences(updated_return_deltas_all)
    not_updated_delta_summary = summarize_signed_differences(not_updated_return_deltas_all)
    print(
        "Done: "
        f"episodes={len(episode_json_paths)}, frames_total={frames_total}, "
        f"frames_action_updated={frames_action_updated}"
    )
    if delta_summary:
        print(
            "Updated signed delta estimated_crtic.monte_carlo_return - critic.monte_carlo_return: "
            f"count={int(delta_summary['count'])}, mean={delta_summary['mean']:.6g}, "
            f"median={delta_summary['median']:.6g}, "
            f"min={delta_summary['min']:.6g}, max={delta_summary['max']:.6g}, "
            f"p5={delta_summary['p5']:.6g}, p25={delta_summary['p25']:.6g}, "
            f"p75={delta_summary['p75']:.6g}, p95={delta_summary['p95']:.6g}, "
            f"p99={delta_summary['p99']:.6g}"
        )
    if not_updated_delta_summary:
        print(
            "Not-updated signed delta estimated_crtic.monte_carlo_return - critic.monte_carlo_return: "
            f"count={int(not_updated_delta_summary['count'])}, mean={not_updated_delta_summary['mean']:.6g}, "
            f"median={not_updated_delta_summary['median']:.6g}, "
            f"min={not_updated_delta_summary['min']:.6g}, max={not_updated_delta_summary['max']:.6g}, "
            f"p5={not_updated_delta_summary['p5']:.6g}, p25={not_updated_delta_summary['p25']:.6g}, "
            f"p75={not_updated_delta_summary['p75']:.6g}, p95={not_updated_delta_summary['p95']:.6g}, "
            f"p99={not_updated_delta_summary['p99']:.6g}"
        )


if __name__ == "__main__":
    main()
