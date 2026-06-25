from __future__ import annotations

import argparse
import json
import os
import random
import re
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler, random_split

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

try:
    from .dataset import DEFAULT_TARGET_KEY, OnlineRLCriticDataset, collate_fn, resolve_episode_json_paths
    from .model import TemporalTransformerCriticConfig, OnlineRLTemporalTransformerCritic
except ImportError:  # pragma: no cover
    from dataset import DEFAULT_TARGET_KEY, OnlineRLCriticDataset, collate_fn, resolve_episode_json_paths
    from model import TemporalTransformerCriticConfig, OnlineRLTemporalTransformerCritic


DEFAULT_TRAIN_CONFIG_PATH = Path(__file__).resolve().parent / "critic_train_config.example.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an OnlineRL temporal transformer critic.")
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
    ranking_config = training_config.get("ranking", {})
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
        batch_size=int(training_config.get("batch_size", 128)),
        epochs=int(training_config.get("epochs", 50)),
        learning_rate=float(training_config.get("learning_rate", 2e-4)),
        weight_decay=float(training_config.get("weight_decay", 5e-4)),
        val_split=float(training_config.get("val_split", 0.1)),
        num_workers=int(training_config.get("num_workers", 0)),
        seed=int(training_config.get("seed", 42)),
        loss=str(training_config.get("loss", "huber")),
        grad_clip_norm=float(training_config.get("grad_clip_norm", 1.0)),
        device=str(training_config.get("device", "cuda" if torch.cuda.is_available() else "cpu")),
        log_every_n_steps=int(training_config.get("log_every_n_steps", 20)),
        eval_every_n_steps=int(training_config.get("eval_every_n_steps", 100)),
        save_checkpoint_every_n_steps=int(training_config.get("save_checkpoint_every_n_steps", 0)),
        pin_memory=bool(training_config.get("pin_memory", True)),
        persistent_workers=bool(training_config.get("persistent_workers", False)),
        prefetch_factor=int(training_config.get("prefetch_factor", 2)),
        mixed_precision=str(training_config.get("mixed_precision", "bf16")),
        allow_tf32=bool(training_config.get("allow_tf32", True)),
        cudnn_benchmark=bool(training_config.get("cudnn_benchmark", True)),
        matmul_precision=str(training_config.get("matmul_precision", "high")),
        compile_model=bool(training_config.get("compile_model", False)),
        weighted_sampling=bool(training_config.get("weighted_sampling", True)),
        lower_percentile_weight=float(training_config.get("lower_percentile_weight", 4.0)),
        middle_percentile_weight=float(training_config.get("middle_percentile_weight", 1.0)),
        upper_percentile_weight=float(training_config.get("upper_percentile_weight", 4.0)),
        rank_loss_weight=float(ranking_config.get("weight", 0.25)),
        rank_margin=float(ranking_config.get("target_margin", 0.05)),
        rank_max_pairs=int(ranking_config.get("max_pairs_per_batch", 8192)),
        rank_group_by=str(ranking_config.get("group_by", "none")),
        success_loss_weight=float(training_config.get("success_loss_weight", 0.2)),
        token_dim=int(model_config.get("token_dim", 256)),
        step_hidden_dim=int(model_config.get("step_hidden_dim", 512)),
        flat_hidden_dim=int(model_config.get("flat_hidden_dim", 512)),
        action_stats_hidden_dim=int(model_config.get("action_stats_hidden_dim", 128)),
        num_layers=int(model_config.get("num_layers", 4)),
        num_heads=int(model_config.get("num_heads", 8)),
        mlp_ratio=float(model_config.get("mlp_ratio", 4.0)),
        value_hidden_dim=int(model_config.get("value_hidden_dim", 256)),
        use_layernorm=bool(model_config.get("use_layernorm", True)),
        dropout=float(model_config.get("dropout", 0.1)),
        wandb_enabled=bool(wandb_config.get("enabled", False)),
        wandb_api_key=str(wandb_config.get("api_key", "")),
        wandb_project=str(wandb_config.get("project", "lehome-onlinerl-temporal-transformer-critic")),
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
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        tags=args.wandb_tags,
        config={key: value for key, value in vars(args).items() if isinstance(value, (int, float, str, bool))},
        settings=wandb.Settings(disable_git=True),
    )


def wandb_log(run, payload: dict) -> None:
    if run is None:
        return
    filtered = {key: value for key, value in payload.items() if isinstance(value, (int, float, bool))}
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


def compute_regression_loss(prediction: torch.Tensor, target: torch.Tensor, loss_name: str) -> torch.Tensor:
    if loss_name == "huber":
        return nn.SmoothL1Loss()(prediction, target)
    if loss_name == "mse":
        return nn.MSELoss()(prediction, target)
    raise ValueError(f"Unsupported regression loss: {loss_name}")


def compute_pairwise_ranking_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    target_margin: float,
    max_pairs: int,
    pair_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pred = prediction.reshape(-1)
    ret = target.reshape(-1)
    if pred.numel() < 2:
        return pred.new_zeros(())

    target_diff = ret[:, None] - ret[None, :]
    pred_diff = pred[:, None] - pred[None, :]
    mask = target_diff.abs() > target_margin
    if pair_mask is not None:
        if pair_mask.shape != mask.shape:
            raise ValueError(f"pair_mask shape mismatch. Expected {tuple(mask.shape)}, got {tuple(pair_mask.shape)}")
        mask = mask & pair_mask.to(device=mask.device, dtype=torch.bool)
    if not bool(mask.any()):
        return pred.new_zeros(())

    labels = target_diff[mask].sign()
    selected_pred_diff = pred_diff[mask]
    if max_pairs > 0 and selected_pred_diff.numel() > max_pairs:
        indices = torch.randperm(selected_pred_diff.numel(), device=selected_pred_diff.device)[:max_pairs]
        selected_pred_diff = selected_pred_diff[indices]
        labels = labels[indices]

    return F.softplus(-labels * selected_pred_diff).mean()


def compute_pairwise_ranking_accuracy(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    target_margin: float,
    pair_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred = prediction.reshape(-1)
    ret = target.reshape(-1)
    if pred.numel() < 2:
        return pred.new_zeros(()), pred.new_zeros(())

    target_diff = ret[:, None] - ret[None, :]
    pred_diff = pred[:, None] - pred[None, :]
    mask = target_diff.abs() > target_margin
    if pair_mask is not None:
        mask = mask & pair_mask.to(device=mask.device, dtype=torch.bool)
    if not bool(mask.any()):
        return pred.new_zeros(()), pred.new_zeros(())

    correct = (target_diff[mask].sign() * pred_diff[mask] > 0).float()
    return correct.mean(), mask.sum().to(dtype=pred.dtype)


def compute_total_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    args: SimpleNamespace,
    pair_mask: torch.Tensor | None = None,
    success_logit: torch.Tensor | None = None,
    success_target: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    regression_loss = compute_regression_loss(prediction, target, args.loss)
    ranking_loss = compute_pairwise_ranking_loss(
        prediction,
        target,
        target_margin=args.rank_margin,
        max_pairs=args.rank_max_pairs,
        pair_mask=pair_mask,
    )
    success_loss = prediction.new_zeros(())
    if success_logit is not None and success_target is not None and args.success_loss_weight > 0:
        valid_mask = success_target >= 0
        if bool(valid_mask.any()):
            success_loss = F.binary_cross_entropy_with_logits(
                success_logit.reshape(-1)[valid_mask],
                success_target.reshape(-1)[valid_mask],
            )
    total_loss = regression_loss + args.rank_loss_weight * ranking_loss + args.success_loss_weight * success_loss
    return total_loss, regression_loss, ranking_loss, success_loss


_WORKER_GARMENT_RE = re.compile(
    r"worker_\d+_(?P<garment>(?:Pant|Top)_(?:Short|Long))_(?:Seen|Unseen)_\d+",
    re.IGNORECASE,
)


def parse_garment_type_from_episode_path(episode_json: str) -> str:
    match = _WORKER_GARMENT_RE.search(episode_json)
    if match:
        return match.group("garment").lower()

    parts = Path(episode_json).parts
    for part in parts:
        lowered = part.lower()
        if "pant_short" in lowered:
            return "pant_short"
        if "pant_long" in lowered:
            return "pant_long"
        if "top_short" in lowered:
            return "top_short"
        if "top_long" in lowered:
            return "top_long"
    return "unknown"


def parse_success_label_from_episode_path(episode_json: str) -> float:
    parts = [part.lower() for part in Path(episode_json).parts]
    if "success" in parts:
        return 1.0
    if "failure" in parts:
        return 0.0
    lowered = episode_json.lower()
    if "\\success\\" in lowered or "/success/" in lowered:
        return 1.0
    if "\\failure\\" in lowered or "/failure/" in lowered:
        return 0.0
    return -1.0


def make_success_targets(batch: dict, device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [parse_success_label_from_episode_path(item.episode_json) for item in batch["meta"]],
        dtype=torch.float32,
        device=device,
    )


def make_ranking_pair_mask(batch: dict, args: SimpleNamespace, device: torch.device) -> torch.Tensor | None:
    if args.rank_group_by in ("none", "", "all"):
        return None
    if args.rank_group_by != "garment_type":
        raise ValueError(f"Unsupported ranking.group_by value: {args.rank_group_by}")

    garment_types = [parse_garment_type_from_episode_path(item.episode_json) for item in batch["meta"]]
    labels = torch.tensor(
        [hash(garment_type) for garment_type in garment_types],
        dtype=torch.int64,
        device=device,
    )
    return labels[:, None] == labels[None, :]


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
    sampler = WeightedRandomSampler(weights=weights.double(), num_samples=len(weights), replacement=True)
    return sampler, {
        "weighted_sampling": True,
        "lower_percentile_cutoff": lower_cutoff,
        "upper_percentile_cutoff": upper_cutoff,
        "lower_sample_count": int(lower_mask.sum().item()),
        "middle_sample_count": int(middle_mask.sum().item()),
        "upper_sample_count": int(upper_mask.sum().item()),
    }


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
            raise ValueError("Train and validation datasets must have matching action/state/latent dimensions.")
        train_dataset = train_source_dataset
        val_dataset = val_source_dataset
    else:
        val_size = max(1, int(len(train_source_dataset) * args.val_split))
        train_size = max(1, len(train_source_dataset) - val_size)
        if train_size + val_size > len(train_source_dataset):
            val_size = len(train_source_dataset) - train_size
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

    return (
        train_source_dataset,
        DataLoader(train_dataset, **train_loader_kwargs),
        DataLoader(val_dataset, **val_loader_kwargs),
        train_episode_json_paths,
        val_episode_json_paths,
        sampler_summary,
    )


def build_model(args: SimpleNamespace, dataset: OnlineRLCriticDataset) -> OnlineRLTemporalTransformerCritic:
    config = TemporalTransformerCriticConfig(
        action_horizon=int(dataset.action_horizon),
        latent_dim=int(dataset.latent_dim),
        action_dim=int(dataset.action_dim),
        state_dim=int(dataset.state_dim),
        token_dim=args.token_dim,
        step_hidden_dim=args.step_hidden_dim,
        flat_hidden_dim=args.flat_hidden_dim,
        action_stats_hidden_dim=args.action_stats_hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        value_hidden_dim=args.value_hidden_dim,
        use_layernorm=args.use_layernorm,
        dropout=args.dropout,
    )
    return OnlineRLTemporalTransformerCritic(config)


def run_eval(
    model: OnlineRLTemporalTransformerCritic,
    loader: DataLoader,
    device: torch.device,
    args: SimpleNamespace,
    *,
    desc: str | None = None,
) -> dict[str, float]:
    model.train(False)
    total_loss_sum = 0.0
    regression_loss_sum = 0.0
    ranking_loss_sum = 0.0
    success_loss_sum = 0.0
    ranking_correct_sum = 0.0
    ranking_pair_count = 0.0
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
                outputs = model.forward_with_aux(policy_latent, state, action_chunk)
                prediction = outputs["return"]
                pair_mask = make_ranking_pair_mask(batch, args, device)
                success_target = make_success_targets(batch, device)
                total_loss, regression_loss, ranking_loss, success_loss = compute_total_loss(
                    prediction,
                    target_return,
                    args,
                    pair_mask=pair_mask,
                    success_logit=outputs["success_logit"],
                    success_target=success_target,
                )
                ranking_accuracy, ranking_pairs = compute_pairwise_ranking_accuracy(
                    prediction,
                    target_return,
                    target_margin=args.rank_margin,
                    pair_mask=pair_mask,
                )
        batch_size = target_return.shape[0]
        total_loss_sum += float(total_loss.item()) * batch_size
        regression_loss_sum += float(regression_loss.item()) * batch_size
        ranking_loss_sum += float(ranking_loss.item()) * batch_size
        success_loss_sum += float(success_loss.item()) * batch_size
        ranking_correct_sum += float(ranking_accuracy.item()) * float(ranking_pairs.item())
        ranking_pair_count += float(ranking_pairs.item())
        total_items += batch_size

    if desc is not None and hasattr(eval_iterator, "close"):
        eval_iterator.close()
    denom = max(total_items, 1)
    return {
        "val_loss": total_loss_sum / denom,
        "val_regression_loss": regression_loss_sum / denom,
        "val_ranking_loss": ranking_loss_sum / denom,
        "val_success_loss": success_loss_sum / denom,
        "val_ranking_accuracy": ranking_correct_sum / max(ranking_pair_count, 1.0),
        "val_ranking_pair_count": ranking_pair_count,
    }


def save_checkpoint(
    save_path: Path,
    model: OnlineRLTemporalTransformerCritic,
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

    emit_log({
        "event": "dataset_index_start",
        "episode_json_dir": str(args.episode_json_dir),
        "val_episode_json_dir": str(args.val_episode_json_dir) if args.val_episode_json_dir else None,
        "recursive": args.recursive,
    })
    (
        train_source_dataset,
        train_loader,
        val_loader,
        train_episode_json_paths,
        val_episode_json_paths,
        sampler_summary,
    ) = build_dataset_and_loaders(args)

    model = build_model(args, train_source_dataset).to(device)
    if args.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = build_grad_scaler(args, device)
    total_params, trainable_params = count_parameters(model)

    startup_payload = {
        "event": "startup",
        "config_path": str(args.config_path),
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
        "rank_loss_weight": args.rank_loss_weight,
        "rank_margin": args.rank_margin,
        "rank_max_pairs": args.rank_max_pairs,
        "rank_group_by": args.rank_group_by,
        "success_loss_weight": args.success_loss_weight,
        **sampler_summary,
    }
    emit_log(startup_payload)
    wandb_log(wandb_run, startup_payload)

    best_val_loss = float("inf")
    global_step = 0
    try:
        for epoch in range(args.epochs):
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
                    outputs = model.forward_with_aux(policy_latent, state, action_chunk)
                    prediction = outputs["return"]
                    pair_mask = make_ranking_pair_mask(batch, args, device)
                    success_target = make_success_targets(batch, device)
                    loss, regression_loss, ranking_loss, success_loss = compute_total_loss(
                        prediction,
                        target_return,
                        args,
                        pair_mask=pair_mask,
                        success_logit=outputs["success_logit"],
                        success_target=success_target,
                    )
                    ranking_accuracy, ranking_pairs = compute_pairwise_ranking_accuracy(
                        prediction,
                        target_return,
                        target_margin=args.rank_margin,
                        pair_mask=pair_mask,
                    )

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm))
                    optimizer.step()

                train_progress.set_postfix(loss=f"{loss.item():.6f}", rank=f"{ranking_loss.item():.6f}", step=global_step)
                if global_step % args.log_every_n_steps == 0:
                    payload = {
                        "event": "train_step",
                        "epoch": epoch,
                        "global_step": global_step,
                        "loss": float(loss.item()),
                        "regression_loss": float(regression_loss.item()),
                        "ranking_loss": float(ranking_loss.item()),
                        "success_loss": float(success_loss.item()),
                        "ranking_accuracy": float(ranking_accuracy.item()),
                        "ranking_pair_count": float(ranking_pairs.item()),
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                        "grad_norm": grad_norm,
                    }
                    emit_log(payload)
                    wandb_log(wandb_run, payload)

                if global_step % args.eval_every_n_steps == 0:
                    eval_metrics = run_eval(model, val_loader, device, args, desc=f"val@{global_step}")
                    val_loss = eval_metrics["val_loss"]
                    payload = {
                        "event": "eval",
                        "epoch": epoch,
                        "global_step": global_step,
                        **eval_metrics,
                        "best_val_loss": min(best_val_loss, val_loss),
                    }
                    emit_log(payload)
                    wandb_log(wandb_run, payload)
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
            eval_metrics = run_eval(model, val_loader, device, args, desc=f"val_epoch_{epoch + 1}")
            val_loss = eval_metrics["val_loss"]
            payload = {
                "event": "epoch_end",
                "epoch": epoch,
                "global_step": global_step,
                **eval_metrics,
                "best_val_loss": min(best_val_loss, val_loss),
            }
            emit_log(payload)
            wandb_log(wandb_run, payload)
            save_checkpoint(args.save_dir / "last.pt", model, optimizer, args, epoch, global_step, val_loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(args.save_dir / "best.pt", model, optimizer, args, epoch, global_step, val_loss)

        emit_log({"event": "finished", "best_val_loss": best_val_loss, "save_dir": str(args.save_dir)})
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
