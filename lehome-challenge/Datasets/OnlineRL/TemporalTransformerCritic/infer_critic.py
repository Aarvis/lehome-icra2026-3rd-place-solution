from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

try:
    from .dataset import DEFAULT_TARGET_KEY, dump_json, extract_frame_tensors, load_json, resolve_episode_json_paths
    from .model import TemporalTransformerCriticConfig, OnlineRLTemporalTransformerCritic
except ImportError:  # pragma: no cover
    from dataset import DEFAULT_TARGET_KEY, dump_json, extract_frame_tensors, load_json, resolve_episode_json_paths
    from model import TemporalTransformerCriticConfig, OnlineRLTemporalTransformerCritic


ESTIMATED_RETURN_KEY = "temporal_transformer_critic.estimated_monte_carlo_return"
SUCCESS_PROBABILITY_KEY = "temporal_transformer_critic.success_probability"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run temporal transformer critic inference on OnlineRL JSONs.")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--target-key", default=DEFAULT_TARGET_KEY)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--amp-dtype", choices=("auto", "none", "bfloat16", "float16"), default="auto")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> OnlineRLTemporalTransformerCritic:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = TemporalTransformerCriticConfig(**checkpoint["model_config"])
    model = OnlineRLTemporalTransformerCritic(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def resolve_output_path(input_path: Path, input_dir: Path, output_dir: Path) -> Path:
    return output_dir / input_path.relative_to(input_dir)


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


def predict_json(
    episode: dict[str, Any],
    *,
    model: OnlineRLTemporalTransformerCritic,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    batch_size: int,
    target_key: str,
) -> dict[str, Any]:
    frames = episode.get("frames", [])
    if not frames:
        raise ValueError("Episode JSON contains an empty 'frames' list")
    action_horizon = int(episode.get("action_horizon", model.config.action_horizon))

    valid_positions: list[int] = []
    policy_latent_batches: list[torch.Tensor] = []
    state_batches: list[torch.Tensor] = []
    action_batches: list[torch.Tensor] = []
    for position, frame in enumerate(frames):
        try:
            sample = extract_frame_tensors(frame, action_horizon=action_horizon, target_key=None)
        except Exception:
            continue
        valid_positions.append(position)
        policy_latent_batches.append(sample["policy_latent"])
        state_batches.append(sample["state"])
        action_batches.append(sample["action_chunk"])

    if not valid_positions:
        raise ValueError("No valid frames with policy_latent/state/action_chunk found in episode JSON")

    policy_latent = torch.stack(policy_latent_batches)
    state = torch.stack(state_batches)
    action_chunk = torch.stack(action_batches)

    predictions: list[torch.Tensor] = []
    success_probabilities: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(valid_positions), batch_size):
            end = min(start + batch_size, len(valid_positions))
            with make_autocast_context(device, amp_dtype):
                outputs = model.forward_with_aux(
                    policy_latent[start:end].to(device),
                    state[start:end].to(device),
                    action_chunk[start:end].to(device),
                )
                batch_pred = outputs["return"].squeeze(-1).detach().cpu()
                batch_success = torch.sigmoid(outputs["success_logit"]).squeeze(-1).detach().cpu()
            predictions.append(batch_pred)
            success_probabilities.append(batch_success)

    predicted_returns = torch.cat(predictions, dim=0).tolist()
    predicted_success_probabilities = torch.cat(success_probabilities, dim=0).tolist()
    output_episode = json.loads(json.dumps(episode))

    absolute_errors: list[float] = []
    squared_errors: list[float] = []
    for position, predicted_return, success_probability in zip(
        valid_positions,
        predicted_returns,
        predicted_success_probabilities,
        strict=True,
    ):
        output_episode["frames"][position][ESTIMATED_RETURN_KEY] = float(predicted_return)
        output_episode["frames"][position][SUCCESS_PROBABILITY_KEY] = float(success_probability)
        if target_key in output_episode["frames"][position]:
            target_value = float(output_episode["frames"][position][target_key])
            error = float(predicted_return) - target_value
            output_episode["frames"][position]["temporal_transformer_critic.prediction_error"] = error
            absolute_errors.append(abs(error))
            squared_errors.append(error * error)

    output_episode["temporal_transformer_critic_inference"] = {
        "estimated_return_key": ESTIMATED_RETURN_KEY,
        "success_probability_key": SUCCESS_PROBABILITY_KEY,
        "num_predicted_frames": len(valid_positions),
    }
    if absolute_errors:
        output_episode["temporal_transformer_critic_inference"].update(
            {
                "target_key": target_key,
                "mae": sum(absolute_errors) / len(absolute_errors),
                "rmse": (sum(squared_errors) / len(squared_errors)) ** 0.5,
            }
        )
    return output_episode


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    device = torch.device(args.device)
    amp_dtype = resolve_amp_dtype(device, args.amp_dtype)
    model = load_checkpoint(args.checkpoint.resolve(), device)
    episode_json_paths = resolve_episode_json_paths(input_dir, recursive=args.recursive)

    written = 0
    skipped_existing = 0
    failed: list[tuple[Path, str]] = []

    progress = tqdm(episode_json_paths, desc="Temporal transformer critic inference", unit="json")
    for episode_json_path in progress:
        progress.set_postfix_str(episode_json_path.parent.name)
        output_path = resolve_output_path(episode_json_path, input_dir, output_dir)
        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue

        try:
            episode = load_json(episode_json_path)
            predicted_episode = predict_json(
                episode,
                model=model,
                device=device,
                amp_dtype=amp_dtype,
                batch_size=args.batch_size,
                target_key=args.target_key,
            )
            predicted_episode["temporal_transformer_critic_inference"]["checkpoint_path"] = str(args.checkpoint.resolve())
            dump_json(output_path, predicted_episode)
            written += 1
        except Exception as exc:
            failed.append((episode_json_path, f"{type(exc).__name__}: {exc}"))
            if hasattr(tqdm, "write"):
                tqdm.write(f"[ERROR] {episode_json_path}")
                tqdm.write(f"        {type(exc).__name__}: {exc}")

    print(f"input_dir={input_dir}")
    print(f"output_dir={output_dir}")
    print(f"checkpoint={args.checkpoint.resolve()}")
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
