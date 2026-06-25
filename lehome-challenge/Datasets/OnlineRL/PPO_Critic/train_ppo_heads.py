from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, random_split

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

try:
    from .dataset import DEFAULT_RETURN_KEY, PPORolloutDataset, collate_fn, resolve_episode_json_paths
    from .model import PPOHeadConfig, TemporalActorHead, TemporalValueHead, count_parameters
except ImportError:  # pragma: no cover
    from dataset import DEFAULT_RETURN_KEY, PPORolloutDataset, collate_fn, resolve_episode_json_paths
    from model import PPOHeadConfig, TemporalActorHead, TemporalValueHead, count_parameters


DEFAULT_TRAIN_CONFIG_PATH = Path(__file__).resolve().parent / "ppo_train_config.example.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LeHome PPO actor/value heads from recorded rollout JSONs.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG_PATH)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _resolve_optional_path(path_value: str | None, config_dir: Path) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()
    return (config_dir / path).resolve()


def _resolve_dataset_path(path_value: str | None, config_dir: Path) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()

    config_relative = (config_dir / path).resolve()
    if config_relative.exists():
        return config_relative

    online_rl_relative = (config_dir.parent / path).resolve()
    if online_rl_relative.exists():
        return online_rl_relative

    # Prefer OnlineRL-relative paths in error messages for dataset roots.
    return online_rl_relative


def _parse_weighted_dataset_sources(
    dataset_config: dict,
    config_dir: Path,
    *,
    plural_key: str,
    singular_key: str,
) -> list[dict]:
    sources = dataset_config.get(plural_key)
    if sources is None:
        path = _resolve_optional_path(dataset_config.get(singular_key), config_dir)
        if path is None:
            return []
        return [{"path": path, "weight": 1.0, "name": path.name}]

    if not isinstance(sources, list) or not sources:
        raise ValueError(f"dataset.{plural_key} must be a non-empty list when provided.")

    parsed: list[dict] = []
    for index, source in enumerate(sources):
        if isinstance(source, str):
            path_value = source
            weight = 1.0
            name = None
        elif isinstance(source, dict):
            path_value = source.get("path") or source.get("episode_json_dir")
            weight = float(source.get("weight", 1.0))
            name = source.get("name")
        else:
            raise TypeError(f"dataset.{plural_key}[{index}] must be a string or object.")

        path = _resolve_dataset_path(path_value, config_dir)
        if path is None:
            raise KeyError(f"dataset.{plural_key}[{index}] must define path")
        if weight <= 0:
            raise ValueError(f"dataset.{plural_key}[{index}].weight must be > 0, got {weight}")
        parsed.append({"path": path, "weight": weight, "name": str(name or path.name)})

    return parsed


def load_runtime_args(config_path: Path) -> SimpleNamespace:
    config = load_json(config_path)
    config_dir = config_path.parent
    dataset_config = config.get("dataset", {})
    training_config = config.get("training", {})
    model_config = config.get("model", {})
    wandb_config = config.get("wandb", {})
    best_selection_config = training_config.get("best_selection", {})

    dataset_sources = _parse_weighted_dataset_sources(
        dataset_config,
        config_dir,
        plural_key="episode_json_dirs",
        singular_key="episode_json_dir",
    )
    if not dataset_sources:
        raise KeyError("Config must define dataset.episode_json_dir or dataset.episode_json_dirs")
    val_dataset_sources = _parse_weighted_dataset_sources(
        dataset_config,
        config_dir,
        plural_key="val_episode_json_dirs",
        singular_key="val_episode_json_dir",
    )
    save_dir = _resolve_optional_path(training_config.get("save_dir"), config_dir)
    if save_dir is None:
        raise KeyError("Config must define training.save_dir")

    return SimpleNamespace(
        config_path=config_path.resolve(),
        config=config,
        dataset_sources=dataset_sources,
        val_dataset_sources=val_dataset_sources,
        episode_json_dir=dataset_sources[0]["path"],
        val_episode_json_dir=(val_dataset_sources[0]["path"] if val_dataset_sources else None),
        recursive=bool(dataset_config.get("recursive", True)),
        return_key=str(dataset_config.get("return_key", DEFAULT_RETURN_KEY)),
        save_dir=save_dir,
        actor_head_path=_resolve_optional_path(training_config.get("actor_head_path"), config_dir),
        value_head_path=_resolve_optional_path(training_config.get("value_head_path"), config_dir),
        batch_size=int(training_config.get("batch_size", 128)),
        epochs=int(training_config.get("epochs", 30)),
        learning_rate=float(training_config.get("learning_rate", 2e-4)),
        weight_decay=float(training_config.get("weight_decay", 1e-4)),
        val_split=float(training_config.get("val_split", 0.1)),
        num_workers=int(training_config.get("num_workers", 0)),
        seed=int(training_config.get("seed", 78)),
        device=str(training_config.get("device", "cuda" if torch.cuda.is_available() else "cpu")),
        mixed_precision=str(training_config.get("mixed_precision", "bf16")),
        allow_tf32=bool(training_config.get("allow_tf32", True)),
        cudnn_benchmark=bool(training_config.get("cudnn_benchmark", True)),
        matmul_precision=str(training_config.get("matmul_precision", "high")),
        compile_model=bool(training_config.get("compile_model", False)),
        pin_memory=bool(training_config.get("pin_memory", True)),
        persistent_workers=bool(training_config.get("persistent_workers", False)),
        prefetch_factor=int(training_config.get("prefetch_factor", 2)),
        clip_eps=float(training_config.get("clip_eps", 0.2)),
        value_coef=float(training_config.get("value_coef", 0.5)),
        entropy_coef=float(training_config.get("entropy_coef", 0.005)),
        delta_coef=float(training_config.get("delta_coef", 0.001)),
        grad_clip_norm=float(training_config.get("grad_clip_norm", 1.0)),
        advantage_normalize=bool(training_config.get("advantage_normalize", True)),
        log_every_n_steps=int(training_config.get("log_every_n_steps", 20)),
        eval_every_n_steps=int(training_config.get("eval_every_n_steps", 100)),
        save_every_epochs=int(training_config.get("save_every_epochs", 5)),
        save_checkpoint_every_n_steps=int(training_config.get("save_checkpoint_every_n_steps", 0)),
        best_selection_enabled=bool(best_selection_config.get("enabled", True)),
        best_selection_min_kl=float(best_selection_config.get("min_approx_kl", 0.003)),
        best_selection_target_kl=float(best_selection_config.get("target_approx_kl", 0.02)),
        best_selection_max_kl=float(best_selection_config.get("max_approx_kl", 0.05)),
        best_selection_target_clip=float(best_selection_config.get("target_clip_fraction", 0.25)),
        best_selection_max_clip=float(best_selection_config.get("max_clip_fraction", 0.40)),
        best_selection_target_ratio_max=float(best_selection_config.get("target_ratio_max", 1.80)),
        best_selection_max_ratio_max=float(best_selection_config.get("max_ratio_max", 2.00)),
        best_selection_target_ratio_mean=float(best_selection_config.get("target_ratio_mean", 1.0)),
        best_selection_min_explained_variance=float(best_selection_config.get("min_explained_variance", 0.55)),
        best_selection_target_explained_variance=float(best_selection_config.get("target_explained_variance", 0.60)),
        best_selection_max_value_loss=float(best_selection_config.get("max_value_loss", 0.015)),
        best_selection_require_positive_advantage=bool(best_selection_config.get("require_positive_advantage", False)),
        best_selection_weights=dict(best_selection_config.get("weights", {})),
        token_dim=int(model_config.get("token_dim", 256)),
        num_layers=int(model_config.get("num_layers", 4)),
        num_heads=int(model_config.get("num_heads", 8)),
        mlp_ratio=float(model_config.get("mlp_ratio", 2.0)),
        dropout=float(model_config.get("dropout", 0.0)),
        log_std_init=float(model_config.get("log_std_init", -0.5)),
        min_log_std=float(model_config.get("min_log_std", -5.0)),
        max_log_std=float(model_config.get("max_log_std", 1.0)),
        wandb_enabled=bool(wandb_config.get("enabled", False)),
        wandb_api_key=str(wandb_config.get("api_key", "")),
        wandb_project=str(wandb_config.get("project", "lehome-ppo-heads")),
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


def wandb_log(run, payload: dict) -> None:
    if run is None:
        return
    filtered = {key: value for key, value in payload.items() if isinstance(value, (int, float, bool))}
    if filtered:
        step = filtered.get("global_step")
        run.log(filtered, step=step if isinstance(step, int) else None)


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_autocast_context(args: SimpleNamespace, device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    if args.mixed_precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if args.mixed_precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def build_grad_scaler(args: SimpleNamespace, device: torch.device):
    enabled = device.type == "cuda" and args.mixed_precision == "fp16"
    try:
        return torch.amp.GradScaler(device="cuda", enabled=enabled)
    except AttributeError:  # pragma: no cover
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _extract_state_dict(payload: dict, keys: tuple[str, ...]) -> dict:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    if all(isinstance(key, str) for key in payload.keys()) and any(torch.is_tensor(v) for v in payload.values()):
        return payload
    raise ValueError("Checkpoint does not contain a loadable state_dict.")


def load_head_if_present(module: torch.nn.Module, path: Path | None, *, keys: tuple[str, ...], device: torch.device) -> None:
    if path is None:
        return
    payload = torch.load(path, map_location=device)
    module.load_state_dict(_extract_state_dict(payload, keys))


def _resolve_weighted_episode_paths(sources: list[dict], *, recursive: bool) -> tuple[list[Path], dict[str, float], list[dict]]:
    all_paths: list[Path] = []
    path_weights: dict[str, float] = {}
    summaries: list[dict] = []
    seen_paths: set[str] = set()
    for source in sources:
        paths = resolve_episode_json_paths(source["path"], recursive=recursive)
        weight = float(source["weight"])
        duplicate_count = 0
        added_count = 0
        for path in paths:
            key = str(path.resolve())
            if key in seen_paths:
                duplicate_count += 1
                continue
            seen_paths.add(key)
            all_paths.append(path)
            path_weights[key] = weight
            added_count += 1
        summaries.append(
            {
                "name": source["name"],
                "path": str(source["path"]),
                "weight": weight,
                "json_count": len(paths),
                "added_json_count": added_count,
                "duplicate_json_count": duplicate_count,
            }
        )
    if not all_paths:
        raise ValueError("No PPO rollout JSONs found in configured dataset sources.")
    return all_paths, path_weights, summaries


def build_datasets_and_loaders(args: SimpleNamespace):
    train_paths, train_path_weights, train_source_summaries = _resolve_weighted_episode_paths(
        args.dataset_sources,
        recursive=args.recursive,
    )
    train_source = PPORolloutDataset(train_paths, return_key=args.return_key, path_weights=train_path_weights)
    args.dataset_source_summaries = train_source_summaries
    if args.val_dataset_sources:
        val_paths, val_path_weights, val_source_summaries = _resolve_weighted_episode_paths(
            args.val_dataset_sources,
            recursive=args.recursive,
        )
        val_source = PPORolloutDataset(val_paths, return_key=args.return_key, path_weights=val_path_weights)
        args.val_dataset_source_summaries = val_source_summaries
        if (
            train_source.action_horizon != val_source.action_horizon
            or train_source.action_dim != val_source.action_dim
            or train_source.state_dim != val_source.state_dim
            or train_source.latent_dim != val_source.latent_dim
        ):
            raise ValueError("Train and validation datasets must have matching PPO dimensions.")
        train_dataset = train_source
        val_dataset = val_source
    else:
        args.val_dataset_source_summaries = train_source_summaries
        if len(train_source) < 2:
            train_dataset = train_source
            val_dataset = Subset(train_source, [])
        else:
            val_size = max(1, int(len(train_source) * args.val_split))
            train_size = max(1, len(train_source) - val_size)
            if train_size + val_size > len(train_source):
                val_size = len(train_source) - train_size
            train_dataset, val_dataset = random_split(
                train_source,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(args.seed),
            )
        val_paths = train_paths

    train_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.num_workers,
        "collate_fn": collate_fn,
        "pin_memory": args.pin_memory,
    }
    val_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "collate_fn": collate_fn,
        "pin_memory": args.pin_memory,
    }
    if args.num_workers > 0:
        train_kwargs["persistent_workers"] = args.persistent_workers
        val_kwargs["persistent_workers"] = args.persistent_workers
        train_kwargs["prefetch_factor"] = args.prefetch_factor
        val_kwargs["prefetch_factor"] = args.prefetch_factor
    return train_source, DataLoader(train_dataset, **train_kwargs), DataLoader(val_dataset, **val_kwargs), train_paths, val_paths


def build_heads(args: SimpleNamespace, dataset: PPORolloutDataset, device: torch.device) -> tuple[TemporalActorHead, TemporalValueHead, PPOHeadConfig]:
    config = PPOHeadConfig(
        action_horizon=int(dataset.action_horizon),
        action_dim=int(dataset.action_dim),
        latent_dim=int(dataset.latent_dim),
        state_dim=int(dataset.state_dim),
        token_dim=args.token_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        log_std_init=args.log_std_init,
        min_log_std=args.min_log_std,
        max_log_std=args.max_log_std,
    )
    actor = TemporalActorHead(config).to(device)
    value = TemporalValueHead(config).to(device)
    load_head_if_present(actor, args.actor_head_path, keys=("actor", "actor_head", "state_dict", "model_state_dict"), device=device)
    load_head_if_present(value, args.value_head_path, keys=("value", "value_head", "state_dict", "model_state_dict"), device=device)
    return actor, value, config


def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.to(dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def compute_ppo_losses(
    actor: TemporalActorHead,
    value: TemporalValueHead,
    batch: dict,
    args: SimpleNamespace,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    policy_latent = batch["policy_latent"].to(device, non_blocking=args.pin_memory)
    base_action = batch["base_action"].to(device, non_blocking=args.pin_memory)
    state = batch["state"].to(device, non_blocking=args.pin_memory)
    delta_action = batch["delta_action"].to(device, non_blocking=args.pin_memory)
    old_log_prob = batch["old_log_prob"].to(device, non_blocking=args.pin_memory).reshape(-1)
    old_value = batch["old_value"].to(device, non_blocking=args.pin_memory).reshape(-1)
    returns = batch["target_return"].to(device, non_blocking=args.pin_memory).reshape(-1)
    sample_weight = batch.get("sample_weight")
    if sample_weight is None:
        weights = torch.ones_like(returns)
    else:
        weights = sample_weight.to(device, non_blocking=args.pin_memory).reshape(-1).to(dtype=returns.dtype)
    weights = weights.clamp_min(1e-8)

    delta_mean, delta_std = actor(policy_latent, base_action, state)
    distribution = torch.distributions.Normal(delta_mean, delta_std)
    new_log_prob = distribution.log_prob(delta_action).sum(dim=(-1, -2))
    entropy_per_sample = distribution.entropy().sum(dim=(-1, -2))
    entropy = weighted_mean(entropy_per_sample, weights)
    value_pred = value(policy_latent, base_action, state).reshape(-1)

    advantages = returns - old_value
    raw_advantages = advantages
    if args.advantage_normalize and advantages.numel() > 1:
        advantage_mean = weighted_mean(advantages, weights)
        advantage_var = weighted_mean(torch.square(advantages - advantage_mean), weights)
        advantages = (advantages - advantage_mean) / (torch.sqrt(advantage_var) + 1e-8)

    ratio = torch.exp(new_log_prob - old_log_prob)
    clipped_ratio = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
    policy_loss = -weighted_mean(torch.minimum(ratio * advantages, clipped_ratio * advantages), weights)
    value_loss = weighted_mean(F.smooth_l1_loss(value_pred, returns, reduction="none"), weights)
    delta_l2_loss = weighted_mean(torch.square(delta_mean).mean(dim=(-1, -2)), weights)
    total_loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy + args.delta_coef * delta_l2_loss

    with torch.no_grad():
        approx_kl = weighted_mean(old_log_prob - new_log_prob, weights)
        clip_fraction = weighted_mean(((ratio - 1.0).abs() > args.clip_eps).float(), weights)
        return_mean = weighted_mean(returns, weights)
        residual_var = weighted_mean(torch.square((returns - value_pred) - weighted_mean(returns - value_pred, weights)), weights)
        return_var = weighted_mean(torch.square(returns - return_mean), weights)
        explained_var = 1.0 - residual_var / (return_var + 1e-8)

    return {
        "total_loss": total_loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "delta_l2_loss": delta_l2_loss,
        "ratio_mean": weighted_mean(ratio, weights),
        "ratio_min": ratio.min(),
        "ratio_max": ratio.max(),
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
        "value_pred_mean": weighted_mean(value_pred, weights),
        "return_mean": return_mean,
        "advantage_mean": weighted_mean(raw_advantages, weights),
        "advantage_std": torch.sqrt(weighted_mean(torch.square(raw_advantages - weighted_mean(raw_advantages, weights)), weights)),
        "explained_variance": explained_var,
        "sample_weight_mean": weights.mean(),
        "sample_weight_min": weights.min(),
        "sample_weight_max": weights.max(),
    }


def run_eval(actor: TemporalActorHead, value: TemporalValueHead, loader: DataLoader, args: SimpleNamespace, device: torch.device) -> dict[str, float]:
    actor.eval()
    value.eval()
    sums: dict[str, float] = {}
    total_items = 0
    for batch in loader:
        batch_size = int(batch["target_return"].shape[0])
        with torch.no_grad():
            with build_autocast_context(args, device):
                losses = compute_ppo_losses(actor, value, batch, args, device)
        for key, tensor in losses.items():
            if key == "total_loss" or tensor.ndim == 0:
                sums[f"val_{key}"] = sums.get(f"val_{key}", 0.0) + float(tensor.item()) * batch_size
        total_items += batch_size
    denom = max(total_items, 1)
    return {key: value_sum / denom for key, value_sum in sums.items()}


def _positive(value: float) -> float:
    return max(0.0, float(value))


def _selection_weight(args: SimpleNamespace, name: str, default: float) -> float:
    return float(args.best_selection_weights.get(name, default))


def add_checkpoint_selection_metrics(metrics: dict, args: SimpleNamespace) -> dict:
    """Add deployment-oriented checkpoint selection fields.

    Lower ppo_selection_score is better. The score favors checkpoints that are
    close to the rollout policy, have useful value prediction, and come from
    rollout data with positive advantage.
    """

    if not args.best_selection_enabled:
        metrics["ppo_selection_score"] = float(metrics.get("val_total_loss", float("inf")))
        metrics["ppo_selection_eligible"] = True
        metrics["ppo_selection_reason"] = "val_total_loss"
        return metrics

    kl = abs(float(metrics.get("val_approx_kl", 0.0)))
    clip = float(metrics.get("val_clip_fraction", 1.0))
    ratio_mean = float(metrics.get("val_ratio_mean", 1.0))
    ratio_max = float(metrics.get("val_ratio_max", float("inf")))
    value_loss = float(metrics.get("val_value_loss", float("inf")))
    explained_variance = float(metrics.get("val_explained_variance", 0.0))
    advantage_mean = float(metrics.get("val_advantage_mean", 0.0))
    delta_l2 = float(metrics.get("val_delta_l2_loss", 0.0))
    total_loss = float(metrics.get("val_total_loss", 0.0))

    low_kl_penalty = _positive(args.best_selection_min_kl - kl) / max(args.best_selection_min_kl, 1e-8)
    high_kl_penalty = _positive(kl - args.best_selection_target_kl) / max(
        args.best_selection_max_kl - args.best_selection_target_kl,
        1e-8,
    )
    clip_penalty = _positive(clip - args.best_selection_target_clip) / max(
        args.best_selection_max_clip - args.best_selection_target_clip,
        1e-8,
    )
    ratio_max_penalty = _positive(ratio_max - args.best_selection_target_ratio_max) / max(
        args.best_selection_max_ratio_max - args.best_selection_target_ratio_max,
        1e-8,
    )
    ratio_mean_penalty = abs(ratio_mean - args.best_selection_target_ratio_mean) / 0.05
    ev_penalty = _positive(args.best_selection_target_explained_variance - explained_variance) / max(
        args.best_selection_target_explained_variance - args.best_selection_min_explained_variance,
        1e-8,
    )
    value_loss_penalty = value_loss / max(args.best_selection_max_value_loss, 1e-8)
    negative_advantage_penalty = _positive(-advantage_mean) / 0.05
    # Small tie-breaker only. Raw total loss can be dominated by entropy, so do not let it decide.
    total_loss_tiebreak = 0.01 * total_loss

    score = (
        _selection_weight(args, "low_kl", 0.15) * low_kl_penalty
        + _selection_weight(args, "high_kl", 2.50) * high_kl_penalty
        + _selection_weight(args, "clip_fraction", 1.50) * clip_penalty
        + _selection_weight(args, "ratio_max", 2.00) * ratio_max_penalty
        + _selection_weight(args, "ratio_mean", 0.75) * ratio_mean_penalty
        + _selection_weight(args, "explained_variance", 1.00) * ev_penalty
        + _selection_weight(args, "value_loss", 0.75) * value_loss_penalty
        + _selection_weight(args, "negative_advantage", 1.00) * negative_advantage_penalty
        + _selection_weight(args, "delta_l2", 0.05) * delta_l2
        + _selection_weight(args, "total_loss_tiebreak", 1.00) * total_loss_tiebreak
    )

    eligible = (
        kl <= args.best_selection_max_kl
        and clip <= args.best_selection_max_clip
        and ratio_max <= args.best_selection_max_ratio_max
        and explained_variance >= args.best_selection_min_explained_variance
        and value_loss <= args.best_selection_max_value_loss
        and (advantage_mean > 0.0 or not args.best_selection_require_positive_advantage)
    )
    # Do not make every checkpoint ineligible on noisy runs; instead add a large penalty.
    if not eligible:
        score += 100.0

    metrics["ppo_selection_score"] = float(score)
    metrics["ppo_selection_eligible"] = bool(eligible)
    metrics["ppo_selection_kl_penalty"] = float(low_kl_penalty + high_kl_penalty)
    metrics["ppo_selection_clip_penalty"] = float(clip_penalty)
    metrics["ppo_selection_ratio_max_penalty"] = float(ratio_max_penalty)
    metrics["ppo_selection_ratio_mean_penalty"] = float(ratio_mean_penalty)
    metrics["ppo_selection_ev_penalty"] = float(ev_penalty)
    metrics["ppo_selection_value_loss_penalty"] = float(value_loss_penalty)
    metrics["ppo_selection_negative_advantage_penalty"] = float(negative_advantage_penalty)
    metrics["ppo_selection_reason"] = "deployment_score"
    return metrics


def save_heads(
    checkpoint_dir: Path,
    *,
    actor: TemporalActorHead,
    value: TemporalValueHead,
    optimizer: torch.optim.Optimizer,
    args: SimpleNamespace,
    head_config: PPOHeadConfig,
    epoch: int,
    global_step: int,
    metrics: dict,
) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    train_args = {key: value for key, value in vars(args).items() if isinstance(value, (int, float, str, bool)) or value is None}
    base_payload = {
        "config": head_config.to_dict(),
        "train_args": train_args,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "metrics": metrics,
    }
    torch.save({"state_dict": actor.state_dict(), **base_payload}, checkpoint_dir / "actor_head.pt")
    torch.save({"state_dict": value.state_dict(), **base_payload}, checkpoint_dir / "value_head.pt")
    torch.save(
        {
            "actor": actor.state_dict(),
            "value": value.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            **base_payload,
        },
        checkpoint_dir / "ppo_heads.pt",
    )
    dump_json(checkpoint_dir / "config.json", {"head_config": head_config.to_dict(), "train_args": train_args})
    dump_json(checkpoint_dir / "metrics.json", metrics)


def main() -> None:
    cli_args = parse_args()
    args = load_runtime_args(cli_args.config.resolve())
    set_seed(args.seed)
    device = torch.device(args.device)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config_path, args.save_dir / "train_config.json")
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

    emit_log(
        {
            "event": "dataset_index_start",
            "dataset_sources": [
                {"path": str(source["path"]), "weight": float(source["weight"]), "name": source["name"]}
                for source in args.dataset_sources
            ],
            "recursive": args.recursive,
        }
    )
    train_source, train_loader, val_loader, train_paths, val_paths = build_datasets_and_loaders(args)
    actor, value, head_config = build_heads(args, train_source, device)
    if args.compile_model and hasattr(torch, "compile"):
        actor = torch.compile(actor)
        value = torch.compile(value)
    optimizer = torch.optim.AdamW(
        list(actor.parameters()) + list(value.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = build_grad_scaler(args, device)
    actor_total, actor_trainable = count_parameters(actor)
    value_total, value_trainable = count_parameters(value)
    startup_payload = {
        "event": "startup",
        "config_path": str(args.config_path),
        "save_dir": str(args.save_dir),
        "device": str(device),
        "train_dataset_json_count": len(train_paths),
        "val_dataset_json_count": len(val_paths),
        "train_dataset_sources": args.dataset_source_summaries,
        "val_dataset_sources": args.val_dataset_source_summaries,
        "train_sample_count": len(train_loader.dataset),
        "val_sample_count": len(val_loader.dataset),
        "action_horizon": train_source.action_horizon,
        "latent_dim": train_source.latent_dim,
        "action_dim": train_source.action_dim,
        "state_dim": train_source.state_dim,
        "actor_params": actor_total,
        "actor_trainable_params": actor_trainable,
        "value_params": value_total,
        "value_trainable_params": value_trainable,
        "total_params": actor_total + value_total,
        "trainable_params": actor_trainable + value_trainable,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "clip_eps": args.clip_eps,
        "value_coef": args.value_coef,
        "entropy_coef": args.entropy_coef,
        "delta_coef": args.delta_coef,
    }
    emit_log(startup_payload)
    wandb_log(wandb_run, startup_payload)

    best_selection_score = float("inf")
    best_val_loss = float("inf")
    global_step = 0
    latest_metrics: dict = {}
    try:
        for epoch in range(args.epochs):
            actor.train(True)
            value.train(True)
            progress = tqdm(train_loader, total=len(train_loader), desc=f"epoch {epoch + 1}/{args.epochs}", unit="step")
            for batch in progress:
                global_step += 1
                optimizer.zero_grad(set_to_none=True)
                with build_autocast_context(args, device):
                    losses = compute_ppo_losses(actor, value, batch, args, device)
                    total_loss = losses["total_loss"]
                if scaler.is_enabled():
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = (
                        float(torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(value.parameters()), args.grad_clip_norm))
                        if args.grad_clip_norm > 0
                        else 0.0
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    grad_norm = (
                        float(torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(value.parameters()), args.grad_clip_norm))
                        if args.grad_clip_norm > 0
                        else 0.0
                    )
                    optimizer.step()

                progress.set_postfix(loss=f"{float(total_loss.item()):.5f}", step=global_step)
                if global_step % args.log_every_n_steps == 0:
                    payload = {
                        "event": "train_step",
                        "epoch": epoch,
                        "global_step": global_step,
                        "grad_norm": grad_norm,
                        **{key: float(value.item()) for key, value in losses.items() if value.ndim == 0},
                    }
                    emit_log(payload)
                    wandb_log(wandb_run, payload)

                if args.eval_every_n_steps > 0 and global_step % args.eval_every_n_steps == 0 and len(val_loader.dataset) > 0:
                    eval_payload = {"event": "eval_step", "epoch": epoch, "global_step": global_step}
                    eval_payload.update(run_eval(actor, value, val_loader, args, device))
                    eval_payload = add_checkpoint_selection_metrics(eval_payload, args)
                    latest_metrics = eval_payload
                    emit_log(eval_payload)
                    wandb_log(wandb_run, eval_payload)
                    val_loss = float(eval_payload.get("val_total_loss", float("inf")))
                    selection_score = float(eval_payload.get("ppo_selection_score", val_loss))
                    if selection_score < best_selection_score:
                        best_selection_score = selection_score
                        best_val_loss = val_loss
                        save_heads(
                            args.save_dir / "best",
                            actor=actor,
                            value=value,
                            optimizer=optimizer,
                            args=args,
                            head_config=head_config,
                            epoch=epoch,
                            global_step=global_step,
                            metrics=eval_payload,
                        )
                if args.save_checkpoint_every_n_steps > 0 and global_step % args.save_checkpoint_every_n_steps == 0:
                    save_heads(
                        args.save_dir / f"step_{global_step:06d}",
                        actor=actor,
                        value=value,
                        optimizer=optimizer,
                        args=args,
                        head_config=head_config,
                        epoch=epoch,
                        global_step=global_step,
                        metrics=latest_metrics,
                    )
            if hasattr(progress, "close"):
                progress.close()

            if len(val_loader.dataset) > 0:
                epoch_eval = {"event": "epoch_eval", "epoch": epoch, "global_step": global_step}
                epoch_eval.update(run_eval(actor, value, val_loader, args, device))
                epoch_eval = add_checkpoint_selection_metrics(epoch_eval, args)
            else:
                epoch_eval = {
                    "event": "epoch_eval",
                    "epoch": epoch,
                    "global_step": global_step,
                    "val_total_loss": float("nan"),
                    "ppo_selection_score": float("inf"),
                    "ppo_selection_eligible": False,
                    "ppo_selection_reason": "empty_val_dataset",
                }
            latest_metrics = epoch_eval
            emit_log(epoch_eval)
            wandb_log(wandb_run, epoch_eval)
            val_loss = float(epoch_eval.get("val_total_loss", float("inf")))
            selection_score = float(epoch_eval.get("ppo_selection_score", val_loss))
            if selection_score < best_selection_score:
                best_selection_score = selection_score
                best_val_loss = val_loss
                save_heads(
                    args.save_dir / "best",
                    actor=actor,
                    value=value,
                    optimizer=optimizer,
                    args=args,
                    head_config=head_config,
                    epoch=epoch,
                    global_step=global_step,
                    metrics=epoch_eval,
                )
            if args.save_every_epochs > 0 and (epoch + 1) % args.save_every_epochs == 0:
                save_heads(
                    args.save_dir / f"epoch_{epoch + 1:04d}",
                    actor=actor,
                    value=value,
                    optimizer=optimizer,
                    args=args,
                    head_config=head_config,
                    epoch=epoch,
                    global_step=global_step,
                    metrics=epoch_eval,
                )

        save_heads(
            args.save_dir / "latest",
            actor=actor,
            value=value,
            optimizer=optimizer,
            args=args,
            head_config=head_config,
            epoch=args.epochs - 1,
            global_step=global_step,
            metrics=latest_metrics,
        )
        done_payload = {
            "event": "training_done",
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "best_selection_score": best_selection_score,
            "best_selection_reason": "ppo_selection_score" if args.best_selection_enabled else "val_total_loss",
            "latest_checkpoint_dir": str(args.save_dir / "latest"),
            "best_checkpoint_dir": str(args.save_dir / "best"),
        }
        emit_log(done_payload)
        wandb_log(wandb_run, done_payload)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
