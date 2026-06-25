import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


SINGLE_ARM_HOME_POSITION = np.array(
    [-1.0363, -1.7135, 1.4979, 1.0534, -0.085, -0.01176], dtype=np.float32
)
LEFT_ARM_HOME_POSITION = np.array(
    [-1.2363, -1.7135, 1.4979, 1.0534, -0.085, -0.01176], dtype=np.float32
)
RIGHT_ARM_HOME_POSITION = np.array(
    [1.2363, -1.7135, 1.4979, 1.0534, -0.085, -0.01176], dtype=np.float32
)
DUAL_ARM_HOME_POSITION = np.concatenate(
    [LEFT_ARM_HOME_POSITION, RIGHT_ARM_HOME_POSITION]
)


class RateLimiter:
    """Simple fixed-rate loop helper."""

    def __init__(self, hz: int):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz if hz > 0 else 0.0
        self.render_period = min(0.0166, self.sleep_duration) if hz > 0 else 0.0

    def sleep(self, env: Any) -> None:
        if self.hz <= 0:
            return
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()
        self.last_time = self.last_time + self.sleep_duration
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


def stabilize_garment_after_reset(env: Any, task_name: str, num_steps: int = 20) -> None:
    """Run a few no-op/home steps after reset so cloth settles."""
    if num_steps <= 0:
        return
    is_bimanual = "Bi" in task_name or "bi" in task_name.lower()
    try:
        initial_obs = env._get_observations()
        action_dim = (
            len(initial_obs["observation.state"])
            if "observation.state" in initial_obs
            else (12 if is_bimanual else 6)
        )
    except Exception:
        action_dim = 12 if is_bimanual else 6

    home_joints = DUAL_ARM_HOME_POSITION if is_bimanual else SINGLE_ARM_HOME_POSITION
    if len(home_joints) != action_dim:
        home_action = torch.zeros(1, action_dim, dtype=torch.float32, device=env.device)
    else:
        home_action = torch.from_numpy(home_joints).float().to(env.device).unsqueeze(0)

    for _ in range(num_steps):
        env.step(home_action)


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def load_eval_garments(
    garment_type: str,
    garment_cfg_base_path: str,
    garment_version: str = "Release",
    preserve_duplicates: bool = False,
) -> list[str]:
    """Load garment names from challenge list files."""
    base = Path(garment_cfg_base_path)
    version_root = base / garment_version
    if not version_root.exists():
        raise FileNotFoundError(f"Garment version path not found: {version_root}")

    if garment_type == "custom":
        eval_list_path = version_root / "Release_test_list.txt"
    else:
        type_map = {
            "top_long": "Top_Long",
            "top_short": "Top_Short",
            "pant_long": "Pant_Long",
            "pant_short": "Pant_Short",
        }
        file_prefix = type_map.get(garment_type)
        if file_prefix is None:
            raise ValueError(f"Unsupported garment_type: {garment_type}")
        eval_list_path = version_root / file_prefix / f"{file_prefix}.txt"

    if not eval_list_path.exists():
        raise FileNotFoundError(f"Evaluation list not found: {eval_list_path}")

    with open(eval_list_path, "r", encoding="utf-8") as f:
        garments = [line.strip() for line in f if line.strip()]

    if preserve_duplicates:
        return garments

    # Preserve order but ensure uniqueness
    seen = set()
    unique = []
    for garment in garments:
        if garment not in seen:
            seen.add(garment)
            unique.append(garment)
    return unique


def resolve_policy_paths(
    policy_path: str,
    policy_paths_csv: str | None,
) -> list[str]:
    """Resolve policy endpoint/path pool used by workers."""
    candidates: list[str] = []
    if policy_paths_csv:
        candidates = [x.strip() for x in policy_paths_csv.split(",") if x.strip()]
    elif "," in policy_path:
        candidates = [x.strip() for x in policy_path.split(",") if x.strip()]
    else:
        candidates = [policy_path]

    if not candidates:
        raise ValueError("No policy paths provided.")
    return candidates


def summarize_metrics(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    if not metrics:
        return {
            "episodes": 0,
            "success_count": 0,
            "success_rate": 0.0,
            "avg_return": 0.0,
            "std_return": 0.0,
            "return_episode_count": 0,
            "missing_return_count": 0,
            "return_coverage": 0.0,
            "avg_length": 0.0,
        }
    return_values = [
        float(m["return"])
        for m in metrics
        if m.get("return") is not None and np.isfinite(float(m["return"]))
    ]
    returns = np.asarray(return_values, dtype=np.float64)
    lengths = np.asarray([m["length"] for m in metrics], dtype=np.float64)
    successes = np.asarray([1 if m["success"] else 0 for m in metrics], dtype=np.float64)
    return {
        "episodes": int(len(metrics)),
        "success_count": int(successes.sum()),
        "success_rate": float(successes.mean()),
        "avg_return": float(returns.mean()) if len(returns) else 0.0,
        "std_return": float(returns.std(ddof=1) if len(returns) > 1 else 0.0),
        "return_episode_count": int(len(returns)),
        "missing_return_count": int(len(metrics) - len(returns)),
        "return_coverage": float(len(returns) / len(metrics)),
        "avg_length": float(lengths.mean()),
    }


def _calculate_distance(point_a: Any, point_b: Any) -> float:
    point_a_np = np.asarray(point_a, dtype=np.float64)
    point_b_np = np.asarray(point_b, dtype=np.float64)
    return float(np.linalg.norm(point_a_np - point_b_np))


def _get_object_particle_positions_cm(particle_object: Any, index_list: list[int]) -> list[list[float]] | None:
    try:
        _, mesh_points, _, _ = particle_object.get_current_mesh_points()
    except Exception:
        try:
            mesh_points = (
                particle_object._cloth_prim_view.get_world_positions().squeeze(0).detach().cpu().numpy()
            )
        except Exception:
            return None
    return (np.asarray(mesh_points)[index_list] * 100.0).tolist()


def _make_condition_detail(
    *,
    description: str,
    value: float,
    threshold: float,
    passed: bool,
    operator: str,
    points: tuple[int, int],
) -> dict[str, Any]:
    return {
        "description": str(description),
        "value": float(value),
        "threshold": float(threshold),
        "passed": bool(passed),
        "operator": str(operator),
        "points": [int(point) for point in points],
    }


def _check_top_sleeve_conditions(
    points_cm: list[list[float]], success_distance: list[float]
) -> tuple[bool, dict[str, dict[str, Any]]]:
    dist_0_4 = _calculate_distance(points_cm[0], points_cm[4])
    dist_2_3 = _calculate_distance(points_cm[2], points_cm[3])
    dist_1_5 = _calculate_distance(points_cm[1], points_cm[5])
    dist_0_1 = _calculate_distance(points_cm[0], points_cm[1])
    dist_4_5 = _calculate_distance(points_cm[4], points_cm[5])
    cond1 = dist_0_4 <= success_distance[0]
    cond2 = dist_2_3 <= success_distance[1]
    cond3 = dist_1_5 <= success_distance[2]
    cond4 = dist_0_1 >= success_distance[3]
    cond5 = dist_4_5 >= success_distance[4]
    details = {
        "condition_1": _make_condition_detail(
            description=f"dist(p[0], p[4]) = {dist_0_4:.2f} <= {success_distance[0]}",
            value=dist_0_4,
            threshold=success_distance[0],
            passed=cond1,
            operator="<=",
            points=(0, 4),
        ),
        "condition_2": _make_condition_detail(
            description=f"dist(p[2], p[3]) = {dist_2_3:.2f} <= {success_distance[1]}",
            value=dist_2_3,
            threshold=success_distance[1],
            passed=cond2,
            operator="<=",
            points=(2, 3),
        ),
        "condition_3": _make_condition_detail(
            description=f"dist(p[1], p[5]) = {dist_1_5:.2f} <= {success_distance[2]}",
            value=dist_1_5,
            threshold=success_distance[2],
            passed=cond3,
            operator="<=",
            points=(1, 5),
        ),
        "condition_4": _make_condition_detail(
            description=f"dist(p[0], p[1]) = {dist_0_1:.2f} >= {success_distance[3]}",
            value=dist_0_1,
            threshold=success_distance[3],
            passed=cond4,
            operator=">=",
            points=(0, 1),
        ),
        "condition_5": _make_condition_detail(
            description=f"dist(p[4], p[5]) = {dist_4_5:.2f} >= {success_distance[4]}",
            value=dist_4_5,
            threshold=success_distance[4],
            passed=cond5,
            operator=">=",
            points=(4, 5),
        ),
    }
    return bool(cond1 and cond2 and cond3 and cond4 and cond5), details


def _check_pant_long_conditions(
    points_cm: list[list[float]], success_distance: list[float]
) -> tuple[bool, dict[str, dict[str, Any]]]:
    dist_0_4 = _calculate_distance(points_cm[0], points_cm[4])
    dist_0_2 = _calculate_distance(points_cm[0], points_cm[2])
    dist_1_3 = _calculate_distance(points_cm[1], points_cm[3])
    dist_1_5 = _calculate_distance(points_cm[1], points_cm[5])
    cond1 = dist_0_4 <= success_distance[0]
    cond2 = dist_0_2 >= success_distance[1]
    cond3 = dist_1_3 >= success_distance[2]
    cond4 = dist_1_5 <= success_distance[3]
    details = {
        "condition_1": _make_condition_detail(
            description=f"dist(p[0], p[4]) = {dist_0_4:.2f} <= {success_distance[0]}",
            value=dist_0_4,
            threshold=success_distance[0],
            passed=cond1,
            operator="<=",
            points=(0, 4),
        ),
        "condition_2": _make_condition_detail(
            description=f"dist(p[0], p[2]) = {dist_0_2:.2f} >= {success_distance[1]}",
            value=dist_0_2,
            threshold=success_distance[1],
            passed=cond2,
            operator=">=",
            points=(0, 2),
        ),
        "condition_3": _make_condition_detail(
            description=f"dist(p[1], p[3]) = {dist_1_3:.2f} >= {success_distance[2]}",
            value=dist_1_3,
            threshold=success_distance[2],
            passed=cond3,
            operator=">=",
            points=(1, 3),
        ),
        "condition_4": _make_condition_detail(
            description=f"dist(p[1], p[5]) = {dist_1_5:.2f} <= {success_distance[3]}",
            value=dist_1_5,
            threshold=success_distance[3],
            passed=cond4,
            operator="<=",
            points=(1, 5),
        ),
    }
    return bool(cond1 and cond2 and cond3 and cond4), details


def _check_pant_short_conditions(
    points_cm: list[list[float]], success_distance: list[float]
) -> tuple[bool, dict[str, dict[str, Any]]]:
    dist_0_1 = _calculate_distance(points_cm[0], points_cm[1])
    dist_4_5 = _calculate_distance(points_cm[4], points_cm[5])
    dist_0_4 = _calculate_distance(points_cm[0], points_cm[4])
    dist_1_5 = _calculate_distance(points_cm[1], points_cm[5])
    cond1 = dist_0_1 <= success_distance[0]
    cond2 = dist_4_5 <= success_distance[1]
    cond3 = dist_0_4 >= success_distance[2]
    cond4 = dist_1_5 >= success_distance[3]
    details = {
        "condition_1": _make_condition_detail(
            description=f"dist(p[0], p[1]) = {dist_0_1:.2f} <= {success_distance[0]}",
            value=dist_0_1,
            threshold=success_distance[0],
            passed=cond1,
            operator="<=",
            points=(0, 1),
        ),
        "condition_2": _make_condition_detail(
            description=f"dist(p[4], p[5]) = {dist_4_5:.2f} <= {success_distance[1]}",
            value=dist_4_5,
            threshold=success_distance[1],
            passed=cond2,
            operator="<=",
            points=(4, 5),
        ),
        "condition_3": _make_condition_detail(
            description=f"dist(p[0], p[4]) = {dist_0_4:.2f} >= {success_distance[2]}",
            value=dist_0_4,
            threshold=success_distance[2],
            passed=cond3,
            operator=">=",
            points=(0, 4),
        ),
        "condition_4": _make_condition_detail(
            description=f"dist(p[1], p[5]) = {dist_1_5:.2f} >= {success_distance[3]}",
            value=dist_1_5,
            threshold=success_distance[3],
            passed=cond4,
            operator=">=",
            points=(1, 5),
        ),
    }
    return bool(cond1 and cond2 and cond3 and cond4), details


def compute_garment_success_snapshot(env: Any) -> dict[str, Any] | None:
    particle_object = getattr(env, "object", None)
    if particle_object is None or not hasattr(particle_object, "_cloth_prim_view"):
        return None

    garment_type = str(env.garment_loader.get_garment_type(env.cfg.garment_name))
    check_point_indices = [int(index) for index in getattr(particle_object, "check_points", [])]
    success_distance = [float(threshold) for threshold in getattr(particle_object, "success_distance", [])]
    if not check_point_indices or not success_distance:
        return None

    points_cm = _get_object_particle_positions_cm(particle_object, check_point_indices)
    if points_cm is None:
        return None

    if garment_type in ("top-long-sleeve", "top-short-sleeve"):
        success, details = _check_top_sleeve_conditions(points_cm, success_distance)
    elif garment_type == "short-pant":
        success, details = _check_pant_short_conditions(points_cm, success_distance)
    elif garment_type == "long-pant":
        success, details = _check_pant_long_conditions(points_cm, success_distance)
    else:
        raise ValueError(f"Unknown garment_type: {garment_type}")

    return {
        "success": bool(success),
        "garment_type": garment_type,
        "thresholds": success_distance,
        "check_point_indices": check_point_indices,
        "details": details,
    }


@dataclass
class WorkerResult:
    worker_id: int
    garment_name: str
    policy_path: str
    return_code: int
    metrics_path: str
    log_path: str
    progress_path: str = ""
    gpu_id: int = -1
    seed: int | None = None
    timed_out: bool = False
    runtime_sec: float = 0.0


def dump_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, path)


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
