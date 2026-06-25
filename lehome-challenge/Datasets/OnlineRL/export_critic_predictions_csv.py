from __future__ import annotations

import argparse
import csv
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

from Critic.dataset import DEFAULT_TARGET_KEY, OnlineRLCriticDataset, collate_fn, resolve_episode_json_paths
from Critic.model import CriticModelConfig, OnlineRLChunkCritic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run batched critic inference over all episode JSONs under an input directory and export "
            "per-frame predictions to a CSV."
        )
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing episode JSON files.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a critic checkpoint .pt file, or a directory containing one.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="CSV file to write. Parent directories are created automatically.",
    )
    parser.add_argument("--target-key", default=DEFAULT_TARGET_KEY)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp-dtype", choices=("auto", "none", "bfloat16", "float16"), default="auto")
    parser.add_argument("--pin-memory", action="store_true", default=True)
    parser.add_argument("--no-pin-memory", dest="pin_memory", action="store_false")
    return parser.parse_args()


def resolve_checkpoint_path(checkpoint_arg: Path) -> Path:
    checkpoint_arg = checkpoint_arg.resolve()
    if checkpoint_arg.is_file():
        return checkpoint_arg
    if not checkpoint_arg.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_arg}")
    if not checkpoint_arg.is_dir():
        raise ValueError(f"Checkpoint path is neither a file nor a directory: {checkpoint_arg}")

    best_paths = sorted(checkpoint_arg.rglob("best.pt"))
    if len(best_paths) == 1:
        return best_paths[0].resolve()
    if len(best_paths) > 1:
        raise ValueError(
            "Multiple best.pt checkpoints found under "
            f"{checkpoint_arg}. Please pass an explicit checkpoint file."
        )

    last_paths = sorted(checkpoint_arg.rglob("last.pt"))
    if len(last_paths) == 1:
        return last_paths[0].resolve()
    if len(last_paths) > 1:
        raise ValueError(
            "Multiple last.pt checkpoints found under "
            f"{checkpoint_arg}. Please pass an explicit checkpoint file."
        )

    pt_paths = sorted(checkpoint_arg.rglob("*.pt"))
    if len(pt_paths) == 1:
        return pt_paths[0].resolve()
    if len(pt_paths) > 1:
        raise ValueError(
            f"Multiple checkpoint files found under {checkpoint_arg}. Please pass an explicit checkpoint file."
        )
    raise FileNotFoundError(f"No checkpoint files found under {checkpoint_arg}")


def load_model(checkpoint_path: Path, device: torch.device) -> OnlineRLChunkCritic:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint["model_config"]
    model = OnlineRLChunkCritic(config=CriticModelConfig(**model_config))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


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


def build_loader(args: argparse.Namespace) -> tuple[OnlineRLCriticDataset, DataLoader, list[Path]]:
    episode_json_paths = resolve_episode_json_paths(args.input_dir.resolve(), recursive=True)
    dataset = OnlineRLCriticDataset(
        episode_json_paths,
        target_key=str(args.target_key),
        require_target=True,
    )
    pin_memory = bool(args.pin_memory and torch.cuda.is_available() and str(args.device).startswith("cuda"))
    effective_num_workers = int(args.num_workers)
    if os.name == "nt" and effective_num_workers > 0:
        print(
            "Windows detected: forcing num_workers=0 because this dataset is fully preloaded in memory and "
            "worker process startup/pickling can appear stalled."
        )
        effective_num_workers = 0

    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": effective_num_workers,
        "collate_fn": collate_fn,
        "pin_memory": pin_memory,
    }
    if effective_num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    loader = DataLoader(dataset, **loader_kwargs)
    return dataset, loader, episode_json_paths


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_csv = args.output_csv.resolve()
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    device = torch.device(args.device)
    amp_dtype = resolve_amp_dtype(device, args.amp_dtype)
    pin_memory = bool(args.pin_memory and device.type == "cuda")

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    dataset, loader, episode_json_paths = build_loader(args)
    model = load_model(checkpoint_path, device)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0

    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "json_path",
                "frame_number",
                "actual_critic_return",
                "estimated_critic_return",
                "mae",
                "rmse",
                "huber_loss",
            ]
        )
        handle.flush()

        progress = tqdm(loader, total=len(loader), desc="Exporting critic CSV", unit="batch")
        with torch.inference_mode():
            for batch in progress:
                policy_latent = batch["policy_latent"].to(device, non_blocking=pin_memory)
                state = batch["state"].to(device, non_blocking=pin_memory)
                action_chunk = batch["action_chunk"].to(device, non_blocking=pin_memory)
                target_return = batch["target_return"].to(device, non_blocking=pin_memory).squeeze(-1)

                with make_autocast_context(device, amp_dtype):
                    prediction = model(policy_latent, state, action_chunk).squeeze(-1)

                prediction_cpu = prediction.detach().float().cpu()
                target_cpu = target_return.detach().float().cpu()
                mae_cpu = (prediction_cpu - target_cpu).abs()
                rmse_cpu = (prediction_cpu - target_cpu).pow(2).sqrt()
                huber_cpu = F.smooth_l1_loss(prediction_cpu, target_cpu, reduction="none")

                for meta, actual_value, estimated_value, mae_value, rmse_value, huber_value in zip(
                    batch["meta"],
                    target_cpu.tolist(),
                    prediction_cpu.tolist(),
                    mae_cpu.tolist(),
                    rmse_cpu.tolist(),
                    huber_cpu.tolist(),
                    strict=True,
                ):
                    writer.writerow(
                        [
                            meta.episode_json,
                            meta.frame_index,
                            actual_value,
                            estimated_value,
                            mae_value,
                            rmse_value,
                            huber_value,
                        ]
                    )
                    rows_written += 1

                progress.set_postfix(rows=rows_written)
                handle.flush()

        if hasattr(progress, "close"):
            progress.close()

    print(f"input_dir={input_dir}")
    print(f"checkpoint={checkpoint_path}")
    print(f"output_csv={output_csv}")
    print(f"episode_jsons_found={len(episode_json_paths)}")
    print(f"sample_count={len(dataset)}")
    print(f"rows_written={rows_written}")
    print(f"device={device}")
    print(f"amp_dtype={amp_dtype}")


if __name__ == "__main__":
    main()
