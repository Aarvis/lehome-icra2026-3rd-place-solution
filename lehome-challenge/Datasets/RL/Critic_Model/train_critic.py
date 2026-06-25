from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

from dataset import EpisodeFrameCriticDataset
from model import ClothFoldingCritic
from model import CriticModelConfig


DEFAULT_TRAIN_CONFIG_PATH = Path(__file__).resolve().parent / "critic_train_config.example.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a multimodal critic using a JSON config file.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_TRAIN_CONFIG_PATH,
        help="Path to critic training config JSON. Defaults to Critic_Model/critic_train_config.example.json.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_optional_path(path_value: str | None, config_dir: Path) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()
    return (config_dir / path).resolve()


def load_runtime_args(config_path: Path) -> SimpleNamespace:
    config = load_json(config_path)
    config_dir = config_path.parent
    dataset_config = config.get("dataset", {})
    training_config = config.get("training", {})

    episode_json_dir = _resolve_optional_path(dataset_config.get("episode_json_dir"), config_dir)
    if episode_json_dir is None:
        raise KeyError("Config must define dataset.episode_json_dir")

    project_root = _resolve_optional_path(dataset_config.get("project_root"), config_dir)
    save_dir = _resolve_optional_path(training_config.get("save_dir"), config_dir)
    if save_dir is None:
        raise KeyError("Config must define training.save_dir")

    return SimpleNamespace(
        config_path=config_path.resolve(),
        config_data=config,
        episode_json_dir=episode_json_dir,
        project_root=project_root,
        save_dir=save_dir,
        backbone_name=training_config.get("backbone_name", "convnext_tiny"),
        pretrained_backbone=bool(training_config.get("pretrained_backbone", True)),
        freeze_backbone=bool(training_config.get("freeze_backbone", True)),
        batch_size=int(training_config.get("batch_size", 8)),
        epochs=int(training_config.get("epochs", 10)),
        learning_rate=float(training_config.get("learning_rate", 1e-4)),
        weight_decay=float(training_config.get("weight_decay", 1e-4)),
        val_split=float(training_config.get("val_split", 0.1)),
        num_workers=int(training_config.get("num_workers", 0)),
        seed=int(training_config.get("seed", 42)),
        loss=str(training_config.get("loss", "huber")),
        device=str(training_config.get("device", "cuda" if torch.cuda.is_available() else "cpu")),
        log_every_n_steps=int(training_config.get("log_every_n_steps", 100)),
        eval_every_n_steps=int(training_config.get("eval_every_n_steps", 1000)),
        save_checkpoint_every_n_steps=int(training_config.get("save_checkpoint_every_n_steps", 0)),
        save_checkpoint_at_steps=sorted(
            {int(step) for step in training_config.get("save_checkpoint_at_steps", []) if int(step) > 0}
        ),
        pin_memory=bool(training_config.get("pin_memory", True)),
        persistent_workers=bool(training_config.get("persistent_workers", True)),
        prefetch_factor=int(training_config.get("prefetch_factor", 4)),
        mixed_precision=str(training_config.get("mixed_precision", "bf16")),
        allow_tf32=bool(training_config.get("allow_tf32", True)),
        cudnn_benchmark=bool(training_config.get("cudnn_benchmark", True)),
        matmul_precision=str(training_config.get("matmul_precision", "high")),
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch: list[dict]) -> dict:
    return {
        "top_image": torch.stack([item["top_image"] for item in batch]),
        "left_image": torch.stack([item["left_image"] for item in batch]),
        "right_image": torch.stack([item["right_image"] for item in batch]),
        "state": torch.stack([item["state"] for item in batch]),
        "action_chunk": torch.stack([item["action_chunk"] for item in batch]),
        "target_return": torch.stack([item["target_return"] for item in batch]),
        "meta": [item["meta"] for item in batch],
    }


def resolve_episode_json_paths(args: argparse.Namespace) -> list[Path]:
    episode_json_dir = args.episode_json_dir.resolve()
    if not episode_json_dir.exists():
        raise FileNotFoundError(f"Episode JSON directory not found: {episode_json_dir}")
    if not episode_json_dir.is_dir():
        raise NotADirectoryError(f"Episode JSON path is not a directory: {episode_json_dir}")

    excluded_names = {
        "critic_dataset_manifest.json",
        "critic_dataset_formatter_failures.json",
    }
    episode_json_paths = sorted(
        path.resolve()
        for path in episode_json_dir.glob("*.json")
        if path.is_file() and path.name not in excluded_names
    )
    if not episode_json_paths:
        raise ValueError(f"No critic-training JSON files found in {episode_json_dir}")
    return episode_json_paths


def build_loaders(args: argparse.Namespace):
    episode_json_paths = resolve_episode_json_paths(args)
    dataset = EpisodeFrameCriticDataset(
        episode_json_paths,
        backbone_name=args.backbone_name,
        project_root=args.project_root,
    )
    if len(dataset) == 0:
        raise ValueError("No training samples found in the provided episode JSONs")

    val_size = max(1, int(len(dataset) * args.val_split))
    train_size = max(1, len(dataset) - val_size)
    if train_size + val_size > len(dataset):
        val_size = len(dataset) - train_size
    if val_size == 0:
        val_dataset = Subset(dataset, [])
        train_dataset = dataset
    else:
        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(args.seed),
        )

    train_loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.num_workers,
        "collate_fn": collate_fn,
        "pin_memory": args.pin_memory,
    }
    val_loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "collate_fn": collate_fn,
        "pin_memory": args.pin_memory,
    }
    if args.num_workers > 0:
        train_loader_kwargs["persistent_workers"] = args.persistent_workers
        val_loader_kwargs["persistent_workers"] = args.persistent_workers
        train_loader_kwargs["prefetch_factor"] = args.prefetch_factor
        val_loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_loader = DataLoader(
        train_dataset,
        **train_loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        **val_loader_kwargs,
    )
    return dataset, train_loader, val_loader, episode_json_paths


def build_model(args: argparse.Namespace) -> ClothFoldingCritic:
    config = CriticModelConfig(
        backbone_name=args.backbone_name,
        pretrained_backbone=args.pretrained_backbone,
        freeze_backbone=args.freeze_backbone,
    )
    return ClothFoldingCritic(config)


def compute_loss(prediction: torch.Tensor, target: torch.Tensor, loss_name: str) -> torch.Tensor:
    if loss_name == "huber":
        return nn.SmoothL1Loss()(prediction, target)
    return nn.MSELoss()(prediction, target)


def build_autocast_context(args: SimpleNamespace, device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    if args.mixed_precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if args.mixed_precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def build_grad_scaler(args: SimpleNamespace, device: torch.device):
    scaler_enabled = device.type == "cuda" and args.mixed_precision == "fp16"
    try:
        return torch.amp.GradScaler(device="cuda", enabled=scaler_enabled)
    except AttributeError:  # pragma: no cover
        return torch.cuda.amp.GradScaler(enabled=scaler_enabled)


def run_eval(model, loader, device, loss_name: str, args: SimpleNamespace, *, desc: str | None = None) -> float:
    model.train(False)
    total_loss = 0.0
    total_items = 0

    eval_iterator = loader
    if desc is not None:
        eval_iterator = tqdm(loader, total=len(loader), desc=desc, unit="step", leave=False)

    for batch in eval_iterator:
        top_image = batch["top_image"].to(device, non_blocking=args.pin_memory)
        left_image = batch["left_image"].to(device, non_blocking=args.pin_memory)
        right_image = batch["right_image"].to(device, non_blocking=args.pin_memory)
        state = batch["state"].to(device, non_blocking=args.pin_memory)
        action_chunk = batch["action_chunk"].to(device, non_blocking=args.pin_memory)
        target_return = batch["target_return"].to(device, non_blocking=args.pin_memory)

        with torch.no_grad():
            with build_autocast_context(args, device):
                prediction = model(top_image, left_image, right_image, state, action_chunk)
                loss = compute_loss(prediction, target_return, loss_name)

        batch_size = target_return.shape[0]
        total_loss += loss.item() * batch_size
        total_items += batch_size

    if desc is not None and hasattr(eval_iterator, "close"):
        eval_iterator.close()

    return total_loss / max(total_items, 1)


def compute_gradient_norm(parameters) -> float:
    total_norm_sq = 0.0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        param_norm = parameter.grad.detach().data.norm(2).item()
        total_norm_sq += param_norm * param_norm
    return total_norm_sq ** 0.5


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total_params, trainable_params


def save_checkpoint(save_path: Path, model, optimizer, args, epoch: int, val_loss: float) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "model_config": model.config.__dict__,
            "train_args": {key: value for key, value in vars(args).items() if key != "config_data"},
        },
        save_path,
    )


def save_and_log_checkpoint(save_path: Path, model, optimizer, args, epoch: int, val_loss: float, checkpoint_type: str) -> None:
    save_checkpoint(save_path, model, optimizer, args, epoch, val_loss)
    emit_log({
        "event": "checkpoint",
        "epoch": epoch,
        "step": getattr(args, "_current_step_for_logging", None),
        "path": str(save_path),
        "type": checkpoint_type,
        "val_loss": val_loss,
    })


def emit_log(payload: dict) -> None:
    message = json.dumps(payload)
    if hasattr(tqdm, "write"):
        tqdm.write(message)
    else:
        print(message)


def main() -> None:
    cli_args = parse_args()
    args = load_runtime_args(cli_args.config.resolve())
    set_seed(args.seed)
    device = torch.device(args.device)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    try:
        torch.set_float32_matmul_precision(args.matmul_precision)
    except Exception:
        pass

    emit_log({
        "event": "startup",
        "status": "loading_config",
        "config_path": str(args.config_path),
        "episode_json_dir": str(args.episode_json_dir),
        "save_dir": str(args.save_dir),
        "device": str(device),
        "backbone_name": args.backbone_name,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "val_split": args.val_split,
        "num_workers": args.num_workers,
        "loss": args.loss,
        "log_every_n_steps": args.log_every_n_steps,
        "eval_every_n_steps": args.eval_every_n_steps,
        "save_checkpoint_every_n_steps": args.save_checkpoint_every_n_steps,
        "save_checkpoint_at_steps": args.save_checkpoint_at_steps,
        "pin_memory": args.pin_memory,
        "persistent_workers": args.persistent_workers,
        "prefetch_factor": args.prefetch_factor if args.num_workers > 0 else None,
        "mixed_precision": args.mixed_precision,
        "allow_tf32": args.allow_tf32,
        "cudnn_benchmark": args.cudnn_benchmark,
        "matmul_precision": args.matmul_precision,
        "freeze_backbone": args.freeze_backbone,
        "pretrained_backbone": args.pretrained_backbone,
    })

    dataset, train_loader, val_loader, episode_json_paths = build_loaders(args)
    model = build_model(args).to(device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total_params, trainable_param_count = count_parameters(model)
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    grad_scaler = build_grad_scaler(args, device)
    total_training_steps = args.epochs * len(train_loader)

    emit_log({
        "event": "startup",
        "status": "dataset_ready",
        "episode_json_count": len(episode_json_paths),
        "num_samples": len(dataset),
        "train_batches_per_epoch": len(train_loader),
        "val_batches_per_epoch": len(val_loader),
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "total_training_steps": total_training_steps,
    })
    emit_log({
        "event": "startup",
        "status": "model_ready",
        "model_name": "ClothFoldingCritic",
        "backbone_name": args.backbone_name,
        "total_parameters": total_params,
        "trainable_parameters": trainable_param_count,
    })
    if episode_json_paths:
        emit_log({
            "event": "startup",
            "status": "sample_inputs",
            "first_episode_json": str(episode_json_paths[0]),
            "last_episode_json": str(episode_json_paths[-1]),
        })
    emit_log({
        "event": "startup",
        "status": "training_begin",
    })

    best_val_loss = float("inf")
    history = []
    global_step = 0
    saved_manual_checkpoint_steps: set[int] = set()

    for epoch in range(1, args.epochs + 1):
        model.train(True)
        epoch_train_loss_total = 0.0
        epoch_train_items = 0

        progress_bar = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f"Epoch {epoch}/{args.epochs}",
            unit="step",
            leave=True,
        )
        for batch_index, batch in enumerate(progress_bar, start=1):
            top_image = batch["top_image"].to(device, non_blocking=args.pin_memory)
            left_image = batch["left_image"].to(device, non_blocking=args.pin_memory)
            right_image = batch["right_image"].to(device, non_blocking=args.pin_memory)
            state = batch["state"].to(device, non_blocking=args.pin_memory)
            action_chunk = batch["action_chunk"].to(device, non_blocking=args.pin_memory)
            target_return = batch["target_return"].to(device, non_blocking=args.pin_memory)

            optimizer.zero_grad(set_to_none=True)
            with build_autocast_context(args, device):
                prediction = model(top_image, left_image, right_image, state, action_chunk)
                loss = compute_loss(prediction, target_return, args.loss)

            if grad_scaler.is_enabled():
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
            else:
                loss.backward()
            gradient_norm = compute_gradient_norm(trainable_parameters)
            if grad_scaler.is_enabled():
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                optimizer.step()

            batch_size = target_return.shape[0]
            epoch_train_loss_total += loss.item() * batch_size
            epoch_train_items += batch_size
            global_step += 1
            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                grad=f"{gradient_norm:.4f}",
                step=f"{global_step}/{total_training_steps}",
            )

            if args.log_every_n_steps > 0 and global_step % args.log_every_n_steps == 0:
                train_log = {
                    "event": "train",
                    "epoch": epoch,
                    "step": global_step,
                    "batch_in_epoch": batch_index,
                    "train_loss": loss.item(),
                    "gradient_norm": gradient_norm,
                }
                history.append(train_log)
                emit_log(train_log)

            if args.eval_every_n_steps > 0 and global_step % args.eval_every_n_steps == 0:
                eval_loss = run_eval(
                    model,
                    val_loader,
                    device,
                    args.loss,
                    args,
                    desc=f"Eval step {global_step}",
                ) if len(val_loader.dataset) else (
                    epoch_train_loss_total / max(epoch_train_items, 1)
                )
                eval_log = {
                    "event": "eval",
                    "epoch": epoch,
                    "step": global_step,
                    "eval_loss": eval_loss,
                    "trigger": "step",
                }
                history.append(eval_log)
                emit_log(eval_log)
                if eval_loss < best_val_loss:
                    best_val_loss = eval_loss
                    args._current_step_for_logging = global_step
                    save_and_log_checkpoint(args.save_dir / "best.pt", model, optimizer, args, epoch, eval_loss, "best")
                model.train(True)

            if (
                args.save_checkpoint_every_n_steps > 0
                and global_step % args.save_checkpoint_every_n_steps == 0
            ):
                step_checkpoint_path = args.save_dir / f"step_{global_step:08d}.pt"
                args._current_step_for_logging = global_step
                save_and_log_checkpoint(step_checkpoint_path, model, optimizer, args, epoch, best_val_loss, "step")

            if global_step in args.save_checkpoint_at_steps and global_step not in saved_manual_checkpoint_steps:
                manual_checkpoint_path = args.save_dir / f"step_manual_{global_step:08d}.pt"
                args._current_step_for_logging = global_step
                save_and_log_checkpoint(manual_checkpoint_path, model, optimizer, args, epoch, best_val_loss, "manual_step")
                saved_manual_checkpoint_steps.add(global_step)
        progress_bar.close()

        train_loss = epoch_train_loss_total / max(epoch_train_items, 1)
        val_loss = run_eval(
            model,
            val_loader,
            device,
            args.loss,
            args,
            desc=f"Eval epoch {epoch}",
        ) if len(val_loader.dataset) else train_loss

        eval_log = {
            "event": "eval",
            "epoch": epoch,
            "step": global_step,
            "eval_loss": val_loss,
            "trigger": "epoch_end",
        }
        history.append(eval_log)
        emit_log(eval_log)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            args._current_step_for_logging = global_step
            save_and_log_checkpoint(args.save_dir / "best.pt", model, optimizer, args, epoch, val_loss, "best")

        epoch_log = {
            "event": "epoch_end",
            "epoch": epoch,
            "step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "num_samples": len(dataset),
        }
        history.append(epoch_log)
        emit_log(epoch_log)

        latest_path = args.save_dir / "last.pt"
        args._current_step_for_logging = global_step
        save_and_log_checkpoint(latest_path, model, optimizer, args, epoch, val_loss, "last")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            args._current_step_for_logging = global_step
            save_and_log_checkpoint(args.save_dir / "best.pt", model, optimizer, args, epoch, val_loss, "best")

    (args.save_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
