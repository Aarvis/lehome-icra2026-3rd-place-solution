from __future__ import annotations

import argparse
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler, random_split

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

try:
    from .dataset import DEFAULT_TARGET_KEY, OnlineRLCriticDataset, collate_fn, resolve_episode_json_paths
    from .model import CriticModelConfig, OnlineRLChunkCritic
except ImportError:  # pragma: no cover
    from dataset import DEFAULT_TARGET_KEY, OnlineRLCriticDataset, collate_fn, resolve_episode_json_paths
    from model import CriticModelConfig, OnlineRLChunkCritic


DEFAULT_TRAIN_CONFIG_PATH = Path(__file__).resolve().parent / "critic_train_config.example.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an OnlineRL chunk critic using a JSON config file.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG_PATH)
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
    model_config = config.get("model", {})
    wandb_config = config.get("wandb", {})

    episode_json_dir = _resolve_optional_path(dataset_config.get("episode_json_dir"), config_dir)
    if episode_json_dir is None:
        raise KeyError("Config must define dataset.episode_json_dir")
    val_episode_json_dir = _resolve_optional_path(dataset_config.get("val_episode_json_dir"), config_dir)

    save_dir = _resolve_optional_path(training_config.get("save_dir"), config_dir)
    if save_dir is None:
        raise KeyError("Config must define training.save_dir")

    return SimpleNamespace(
        config_path=config_path.resolve(),
        episode_json_dir=episode_json_dir,
        val_episode_json_dir=val_episode_json_dir,
        target_key=str(dataset_config.get("target_key", DEFAULT_TARGET_KEY)),
        recursive=bool(dataset_config.get("recursive", True)),
        save_dir=save_dir,
        batch_size=int(training_config.get("batch_size", 256)),
        epochs=int(training_config.get("epochs", 20)),
        learning_rate=float(training_config.get("learning_rate", 3e-4)),
        weight_decay=float(training_config.get("weight_decay", 1e-4)),
        val_split=float(training_config.get("val_split", 0.1)),
        num_workers=int(training_config.get("num_workers", 8)),
        seed=int(training_config.get("seed", 42)),
        loss=str(training_config.get("loss", "huber")),
        grad_clip_norm=float(training_config.get("grad_clip_norm", 1.0)),
        device=str(training_config.get("device", "cuda" if torch.cuda.is_available() else "cpu")),
        log_every_n_steps=int(training_config.get("log_every_n_steps", 50)),
        eval_every_n_steps=int(training_config.get("eval_every_n_steps", 500)),
        save_checkpoint_every_n_steps=int(training_config.get("save_checkpoint_every_n_steps", 0)),
        pin_memory=bool(training_config.get("pin_memory", True)),
        persistent_workers=bool(training_config.get("persistent_workers", True)),
        prefetch_factor=int(training_config.get("prefetch_factor", 4)),
        mixed_precision=str(training_config.get("mixed_precision", "bf16")),
        allow_tf32=bool(training_config.get("allow_tf32", True)),
        cudnn_benchmark=bool(training_config.get("cudnn_benchmark", True)),
        matmul_precision=str(training_config.get("matmul_precision", "high")),
        compile_model=bool(training_config.get("compile_model", False)),
        weighted_sampling=bool(training_config.get("weighted_sampling", False)),
        lower_percentile_weight=float(training_config.get("lower_percentile_weight", 2.0)),
        middle_percentile_weight=float(training_config.get("middle_percentile_weight", 1.0)),
        upper_percentile_weight=float(training_config.get("upper_percentile_weight", 2.0)),
        step_hidden_dim=int(model_config.get("step_hidden_dim", 512)),
        step_embed_dim=int(model_config.get("step_embed_dim", 256)),
        value_hidden_dim_1=int(model_config.get("value_hidden_dim_1", 1024)),
        value_hidden_dim_2=int(model_config.get("value_hidden_dim_2", 256)),
        use_layernorm=bool(model_config.get("use_layernorm", True)),
        dropout=float(model_config.get("dropout", 0.0)),
        wandb_enabled=bool(wandb_config.get("enabled", False)),
        wandb_api_key=str(wandb_config.get("api_key", "")),
        wandb_project=str(wandb_config.get("project", "online-rl-critic")),
        wandb_entity=(None if wandb_config.get("entity") in (None, "") else str(wandb_config.get("entity"))),
        wandb_run_name=(None if wandb_config.get("run_name") in (None, "") else str(wandb_config.get("run_name"))),
        wandb_tags=[str(tag) for tag in wandb_config.get("tags", [])],
    )


def emit_log(payload: dict) -> None:
    message = json.dumps(payload)
    if hasattr(tqdm, "write"):
        tqdm.write(message)
    else:
        print(message)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_wandb(args: SimpleNamespace):
    if not args.wandb_enabled:
        return None
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover
        raise ImportError("wandb is required when wandb.enabled=true in the config.") from exc

    if args.wandb_api_key:
        os.environ["WANDB_API_KEY"] = args.wandb_api_key
        wandb.login(key=args.wandb_api_key, relogin=True)
    os.environ["WANDB_LOG_MODEL"] = "false"
    config_payload = {
        "config_path": str(args.config_path),
        "episode_json_dir": str(args.episode_json_dir),
        "val_episode_json_dir": (
            str(args.val_episode_json_dir) if args.val_episode_json_dir is not None else None
        ),
        "target_key": args.target_key,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "val_split": args.val_split,
        "num_workers": args.num_workers,
        "loss": args.loss,
        "grad_clip_norm": args.grad_clip_norm,
        "device": args.device,
        "mixed_precision": args.mixed_precision,
        "allow_tf32": args.allow_tf32,
        "compile_model": args.compile_model,
        "weighted_sampling": args.weighted_sampling,
        "lower_percentile_weight": args.lower_percentile_weight,
        "middle_percentile_weight": args.middle_percentile_weight,
        "upper_percentile_weight": args.upper_percentile_weight,
        "step_hidden_dim": args.step_hidden_dim,
        "step_embed_dim": args.step_embed_dim,
        "value_hidden_dim_1": args.value_hidden_dim_1,
        "value_hidden_dim_2": args.value_hidden_dim_2,
        "use_layernorm": args.use_layernorm,
        "dropout": args.dropout,
    }
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        tags=args.wandb_tags,
        config=config_payload,
        settings=wandb.Settings(disable_git=True),
    )


def wandb_log(run, payload: dict) -> None:
    if run is None:
        return
    filtered = {}
    for key, value in payload.items():
        if isinstance(value, (int, float, bool)):
            filtered[key] = value
    if filtered:
        step = filtered.get("global_step")
        run.log(filtered, step=step if isinstance(step, int) else None)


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


def compute_loss(prediction: torch.Tensor, target: torch.Tensor, loss_name: str) -> torch.Tensor:
    if loss_name == "huber":
        return nn.SmoothL1Loss()(prediction, target)
    return nn.MSELoss()(prediction, target)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total_params, trainable_params


def _dataset_target_values(dataset) -> torch.Tensor:
    if isinstance(dataset, Subset):
        base_dataset = dataset.dataset
        indices = list(dataset.indices)
    else:
        base_dataset = dataset
        indices = list(range(len(dataset)))

    values: list[float] = []
    for index in indices:
        target_tensor = base_dataset._samples[index]["target_return"]
        if target_tensor is None:
            raise ValueError("Weighted sampling requires target returns for every training sample.")
        values.append(float(target_tensor.item()))
    return torch.tensor(values, dtype=torch.float32)


def build_weighted_sampler(dataset, args: SimpleNamespace) -> tuple[WeightedRandomSampler, dict]:
    target_values = _dataset_target_values(dataset)
    lower_cutoff = float(torch.quantile(target_values, 0.25).item())
    upper_cutoff = float(torch.quantile(target_values, 0.75).item())

    lower_mask = target_values < lower_cutoff
    upper_mask = target_values > upper_cutoff
    middle_mask = ~(lower_mask | upper_mask)

    weights = torch.full_like(target_values, fill_value=float(args.middle_percentile_weight), dtype=torch.float32)
    weights[lower_mask] = float(args.lower_percentile_weight)
    weights[upper_mask] = float(args.upper_percentile_weight)

    sampler = WeightedRandomSampler(
        weights=weights.double(),
        num_samples=len(weights),
        replacement=True,
    )
    summary = {
        "weighted_sampling": True,
        "lower_percentile_cutoff": lower_cutoff,
        "upper_percentile_cutoff": upper_cutoff,
        "lower_percentile_weight": float(args.lower_percentile_weight),
        "middle_percentile_weight": float(args.middle_percentile_weight),
        "upper_percentile_weight": float(args.upper_percentile_weight),
        "lower_sample_count": int(lower_mask.sum().item()),
        "middle_sample_count": int(middle_mask.sum().item()),
        "upper_sample_count": int(upper_mask.sum().item()),
    }
    return sampler, summary


def build_dataset_and_loaders(args: SimpleNamespace):
    train_episode_json_paths = resolve_episode_json_paths(args.episode_json_dir, recursive=args.recursive)
    train_source_dataset = OnlineRLCriticDataset(
        train_episode_json_paths,
        target_key=args.target_key,
        require_target=True,
    )

    if args.val_episode_json_dir is not None:
        val_episode_json_paths = resolve_episode_json_paths(args.val_episode_json_dir, recursive=args.recursive)
        val_source_dataset = OnlineRLCriticDataset(
            val_episode_json_paths,
            target_key=args.target_key,
            require_target=True,
        )
        if (
            train_source_dataset.action_horizon != val_source_dataset.action_horizon
            or train_source_dataset.action_dim != val_source_dataset.action_dim
            or train_source_dataset.state_dim != val_source_dataset.state_dim
            or train_source_dataset.latent_dim != val_source_dataset.latent_dim
        ):
            raise ValueError(
                "Train and validation datasets must have matching action/state/latent dimensions."
            )
        train_dataset = train_source_dataset
        val_dataset = val_source_dataset
    else:
        val_size = max(1, int(len(train_source_dataset) * args.val_split))
        train_size = max(1, len(train_source_dataset) - val_size)
        if train_size + val_size > len(train_source_dataset):
            val_size = len(train_source_dataset) - train_size
        if val_size == 0:
            val_dataset = Subset(train_source_dataset, [])
            train_dataset = train_source_dataset
        else:
            train_dataset, val_dataset = random_split(
                train_source_dataset,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(args.seed),
            )
        val_episode_json_paths = train_episode_json_paths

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

    sampler_summary = {"weighted_sampling": False}
    if args.weighted_sampling:
        train_sampler, sampler_summary = build_weighted_sampler(train_dataset, args)
        train_loader_kwargs["sampler"] = train_sampler
        train_loader_kwargs["shuffle"] = False

    train_loader = DataLoader(train_dataset, **train_loader_kwargs)
    val_loader = DataLoader(val_dataset, **val_loader_kwargs)
    return (
        train_source_dataset,
        train_loader,
        val_loader,
        train_episode_json_paths,
        val_episode_json_paths,
        sampler_summary,
    )


def build_model(args: SimpleNamespace, dataset: OnlineRLCriticDataset) -> OnlineRLChunkCritic:
    config = CriticModelConfig(
        action_horizon=int(dataset.action_horizon),
        latent_dim=int(dataset.latent_dim),
        action_dim=int(dataset.action_dim),
        state_dim=int(dataset.state_dim),
        step_hidden_dim=args.step_hidden_dim,
        step_embed_dim=args.step_embed_dim,
        value_hidden_dim_1=args.value_hidden_dim_1,
        value_hidden_dim_2=args.value_hidden_dim_2,
        use_layernorm=args.use_layernorm,
        dropout=args.dropout,
    )
    return OnlineRLChunkCritic(config)


def run_eval(
    model: OnlineRLChunkCritic,
    loader: DataLoader,
    device: torch.device,
    args: SimpleNamespace,
    *,
    desc: str | None = None,
) -> float:
    model.train(False)
    total_loss = 0.0
    total_items = 0

    eval_iterator = loader
    if desc is not None:
        eval_iterator = tqdm(loader, total=len(loader), desc=desc, unit="step", leave=False)

    for batch in eval_iterator:
        policy_latent = batch["policy_latent"].to(device, non_blocking=args.pin_memory)
        state = batch["state"].to(device, non_blocking=args.pin_memory)
        action_chunk = batch["action_chunk"].to(device, non_blocking=args.pin_memory)
        target_return = batch["target_return"].to(device, non_blocking=args.pin_memory)

        with torch.no_grad():
            with build_autocast_context(args, device):
                prediction = model(policy_latent, state, action_chunk)
                loss = compute_loss(prediction, target_return, args.loss)

        batch_size = target_return.shape[0]
        total_loss += loss.item() * batch_size
        total_items += batch_size

    if desc is not None and hasattr(eval_iterator, "close"):
        eval_iterator.close()

    return total_loss / max(total_items, 1)


def save_checkpoint(
    save_path: Path,
    model: OnlineRLChunkCritic,
    optimizer: torch.optim.Optimizer,
    args: SimpleNamespace,
    epoch: int,
    global_step: int,
    val_loss: float,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "val_loss": val_loss,
            "model_config": model.config.__dict__,
            "train_args": dict(vars(args)),
        },
        save_path,
    )


def main() -> None:
    cli_args = parse_args()
    args = load_runtime_args(cli_args.config.resolve())
    set_seed(args.seed)
    device = torch.device(args.device)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    wandb_run = init_wandb(args)

    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    try:
        torch.set_float32_matmul_precision(args.matmul_precision)
    except Exception:
        pass

    dataset_index_start_payload = {
        "event": "dataset_index_start",
        "episode_json_dir": str(args.episode_json_dir),
        "val_episode_json_dir": (
            str(args.val_episode_json_dir) if args.val_episode_json_dir is not None else None
        ),
        "recursive": args.recursive,
    }
    emit_log(dataset_index_start_payload)
    wandb_log(wandb_run, dataset_index_start_payload)
    (
        train_source_dataset,
        train_loader,
        val_loader,
        train_episode_json_paths,
        val_episode_json_paths,
        sampler_summary,
    ) = build_dataset_and_loaders(args)
    dataset_index_done_payload = {
        "event": "dataset_index_done",
        "train_dataset_json_count": len(train_episode_json_paths),
        "val_dataset_json_count": len(val_episode_json_paths),
        "train_sample_count": len(train_loader.dataset),
        "val_sample_count": len(val_loader.dataset),
        "state_field": train_source_dataset.state_key,
        "action_prefix": train_source_dataset.action_prefix,
        "action_horizon": train_source_dataset.action_horizon,
        "latent_dim": train_source_dataset.latent_dim,
        "action_dim": train_source_dataset.action_dim,
        "state_dim": train_source_dataset.state_dim,
        **sampler_summary,
    }
    emit_log(dataset_index_done_payload)
    wandb_log(wandb_run, dataset_index_done_payload)
    model = build_model(args, train_source_dataset).to(device)
    if args.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = build_grad_scaler(args, device)

    total_params, trainable_params = count_parameters(model)
    startup_payload = {
        "event": "startup",
        "config_path": str(args.config_path),
        "episode_json_dir": str(args.episode_json_dir),
        "val_episode_json_dir": (
            str(args.val_episode_json_dir) if args.val_episode_json_dir is not None else None
        ),
        "save_dir": str(args.save_dir),
        "device": str(device),
        "train_dataset_json_count": len(train_episode_json_paths),
        "val_dataset_json_count": len(val_episode_json_paths),
        "train_sample_count": len(train_loader.dataset),
        "val_sample_count": len(val_loader.dataset),
        "state_field": train_source_dataset.state_key,
        "action_prefix": train_source_dataset.action_prefix,
        "action_horizon": train_source_dataset.action_horizon,
        "latent_dim": train_source_dataset.latent_dim,
        "action_dim": train_source_dataset.action_dim,
        "state_dim": train_source_dataset.state_dim,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "val_split": (None if args.val_episode_json_dir is not None else args.val_split),
        "num_workers": args.num_workers,
        "mixed_precision": args.mixed_precision,
        "allow_tf32": args.allow_tf32,
        "compile_model": args.compile_model,
        "weighted_sampling": args.weighted_sampling,
        "lower_percentile_weight": args.lower_percentile_weight,
        "middle_percentile_weight": args.middle_percentile_weight,
        "upper_percentile_weight": args.upper_percentile_weight,
        **sampler_summary,
    }
    emit_log(startup_payload)
    wandb_log(wandb_run, startup_payload)

    best_val_loss = float("inf")
    global_step = 0
    try:
        for epoch in range(args.epochs):
            epoch_start_payload = {
                "event": "epoch_start",
                "epoch": epoch,
                "global_step": global_step,
                "num_train_batches": len(train_loader),
                "num_val_batches": len(val_loader),
            }
            emit_log(epoch_start_payload)
            wandb_log(wandb_run, epoch_start_payload)
            model.train(True)
            train_progress = tqdm(train_loader, total=len(train_loader), desc=f"epoch {epoch + 1}/{args.epochs}", unit="step")

            for batch in train_progress:
                global_step += 1
                policy_latent = batch["policy_latent"].to(device, non_blocking=args.pin_memory)
                state = batch["state"].to(device, non_blocking=args.pin_memory)
                action_chunk = batch["action_chunk"].to(device, non_blocking=args.pin_memory)
                target_return = batch["target_return"].to(device, non_blocking=args.pin_memory)

                optimizer.zero_grad(set_to_none=True)
                with build_autocast_context(args, device):
                    prediction = model(policy_latent, state, action_chunk)
                    loss = compute_loss(prediction, target_return, args.loss)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = (
                        float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm))
                        if args.grad_clip_norm > 0
                        else 0.0
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    grad_norm = (
                        float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm))
                        if args.grad_clip_norm > 0
                        else 0.0
                    )
                    optimizer.step()

                train_progress.set_postfix(loss=f"{loss.item():.6f}", step=global_step)

                if global_step % args.log_every_n_steps == 0:
                    train_payload = {
                        "event": "train_step",
                        "epoch": epoch,
                        "global_step": global_step,
                        "loss": float(loss.item()),
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                        "grad_norm": grad_norm,
                    }
                    emit_log(train_payload)
                    wandb_log(wandb_run, train_payload)

                if global_step % args.eval_every_n_steps == 0:
                    val_loss = run_eval(model, val_loader, device, args, desc=f"val@{global_step}")
                    eval_payload = {
                        "event": "eval",
                        "epoch": epoch,
                        "global_step": global_step,
                        "val_loss": val_loss,
                        "best_val_loss": min(best_val_loss, val_loss),
                    }
                    emit_log(eval_payload)
                    wandb_log(wandb_run, eval_payload)
                    save_checkpoint(args.save_dir / "last.pt", model, optimizer, args, epoch, global_step, val_loss)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint(args.save_dir / "best.pt", model, optimizer, args, epoch, global_step, val_loss)
                    if args.save_checkpoint_every_n_steps > 0 and global_step % args.save_checkpoint_every_n_steps == 0:
                        save_checkpoint(
                            args.save_dir / "checkpoints" / f"step_{global_step:08d}.pt",
                            model,
                            optimizer,
                            args,
                            epoch,
                            global_step,
                            val_loss,
                        )

            train_progress.close()
            val_loss = run_eval(model, val_loader, device, args, desc=f"val_epoch_{epoch + 1}")
            epoch_payload = {
                "event": "epoch_end",
                "epoch": epoch,
                "global_step": global_step,
                "val_loss": val_loss,
                "best_val_loss": min(best_val_loss, val_loss),
            }
            emit_log(epoch_payload)
            wandb_log(wandb_run, epoch_payload)
            save_checkpoint(args.save_dir / "last.pt", model, optimizer, args, epoch, global_step, val_loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(args.save_dir / "best.pt", model, optimizer, args, epoch, global_step, val_loss)

        finished_payload = {"event": "finished", "best_val_loss": best_val_loss, "save_dir": str(args.save_dir)}
        emit_log(finished_payload)
        wandb_log(wandb_run, finished_payload)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
