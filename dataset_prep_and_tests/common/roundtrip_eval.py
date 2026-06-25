#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.release_paths import OPENPI_POLICY_DIR, OPENPI_SRC, artifacts_path


DEFAULT_OPENPI_SRC = OPENPI_SRC
DEFAULT_POLICY_DATA_DIR = OPENPI_POLICY_DIR
DEFAULT_FK_JSON = DEFAULT_POLICY_DATA_DIR / "fk_from_usd_common_new_base_pose.json"
DEFAULT_CAMERA_JSON = DEFAULT_POLICY_DATA_DIR / "top_camera_config_runtime_cv_new_pose.json"
STATE_COLUMN = "observation.state"
ACTION_COLUMN_CANDIDATES = ("actions", "action")


def _prepare_import_path(openpi_src: Path) -> None:
    openpi_src = openpi_src.resolve()
    candidate_paths = [
        openpi_src,
        openpi_src.parent / "packages" / "openpi-client" / "src",
    ]
    for candidate in reversed(candidate_paths):
        candidate_str = str(candidate)
        if candidate.exists() and candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


def _parse_model_type(name: str):
    from openpi.models import model as _model

    name_l = str(name).strip().lower()
    if name_l == "pi0":
        return _model.ModelType.PI0
    if name_l == "pi05":
        return _model.ModelType.PI05
    if name_l in ("pi0_fast", "pi0-fast"):
        return _model.ModelType.PI0_FAST
    raise ValueError(f"Unsupported model_type={name!r}; expected pi0|pi05|pi0_fast")


def _summary(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {}
    return {
        "count": float(arr.size),
        "min": float(np.min(arr)),
        "p1": float(np.percentile(arr, 1)),
        "p5": float(np.percentile(arr, 5)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p85": float(np.percentile(arr, 85)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p98": float(np.percentile(arr, 98)),
        "p99": float(np.percentile(arr, 99)),
        "p99_5": float(np.percentile(arr, 99.5)),
        "p99_9": float(np.percentile(arr, 99.9)),
        "p99_99": float(np.percentile(arr, 99.99)),
        "p99_999": float(np.percentile(arr, 99.999)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "rmse": float(np.sqrt(np.mean(arr * arr))),
    }


def _quat_to_xyzw(quat: np.ndarray, quat_order: str) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    if quat_order == "xyzw":
        return q
    if quat_order == "wxyz":
        w, x, y, z = q.tolist()
        return np.asarray([x, y, z, w], dtype=np.float64)
    raise ValueError(f"Unsupported quat order: {quat_order}")


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray, quat_order: str) -> float:
    a = _quat_to_xyzw(q1, quat_order=quat_order)
    b = _quat_to_xyzw(q2, quat_order=quat_order)
    an = float(np.linalg.norm(a))
    bn = float(np.linalg.norm(b))
    if an < 1e-12 or bn < 1e-12:
        return 0.0
    a = a / an
    b = b / bn
    dot = float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))
    return float(math.degrees(2.0 * math.acos(dot)))


def _pose8_errors_deg_m(pose8_a: np.ndarray, pose8_b: np.ndarray, quat_order: str) -> tuple[float, float]:
    pa = np.asarray(pose8_a, dtype=np.float64).reshape(8)
    pb = np.asarray(pose8_b, dtype=np.float64).reshape(8)
    pos_err_m = float(np.linalg.norm(pa[:3] - pb[:3]))
    rot_err_deg = _quat_angle_deg(pa[3:7], pb[3:7], quat_order=quat_order)
    return pos_err_m, rot_err_deg


def _list_to_2d_float_array(values: Any, *, file_path: Path, column: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{file_path}: {column} is not 2D after loading; got shape {arr.shape}")
    return arr


def _find_action_column(schema_names: set[str], requested: str) -> str:
    if requested != "auto":
        if requested not in schema_names:
            raise ValueError(f"Requested action column {requested!r} not found. Available: {sorted(schema_names)}")
        return requested
    for candidate in ACTION_COLUMN_CANDIDATES:
        if candidate in schema_names:
            return candidate
    raise ValueError(f"No action column found. Tried {ACTION_COLUMN_CANDIDATES}. Available: {sorted(schema_names)}")


def _load_file_arrays(file_path: Path, *, state_column: str, action_column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parquet_file = pq.ParquetFile(file_path)
    schema_names = set(parquet_file.schema_arrow.names)
    if state_column not in schema_names:
        raise ValueError(f"{file_path}: state column {state_column!r} not found. Available: {sorted(schema_names)}")
    resolved_action_column = _find_action_column(schema_names, action_column)

    columns = [state_column, resolved_action_column]
    has_episode_index = "episode_index" in schema_names
    if has_episode_index:
        columns.append("episode_index")

    table = pq.read_table(file_path, columns=columns)
    states = _list_to_2d_float_array(table[state_column].to_pylist(), file_path=file_path, column=state_column)
    actions = _list_to_2d_float_array(
        table[resolved_action_column].to_pylist(),
        file_path=file_path,
        column=resolved_action_column,
    )
    if states.shape[0] != actions.shape[0]:
        raise ValueError(f"{file_path}: state/action row mismatch: {states.shape[0]} vs {actions.shape[0]}")

    if has_episode_index:
        episode_indices = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
    else:
        try:
            episode_id = int(file_path.stem.removeprefix("episode_"))
        except ValueError:
            episode_id = 0
        episode_indices = np.full(states.shape[0], episode_id, dtype=np.int64)

    return states, actions, episode_indices


def _evaluate_episode_arrays(
    *,
    episode_ref: str,
    states: np.ndarray,
    actions: np.ndarray,
    input_tf,
    output_tf,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    dummy_top = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy_left = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy_right = np.zeros((480, 640, 3), dtype=np.uint8)
    pose_quat_order = str(cfg["pose_quat_order"])

    ep_pos_all: list[float] = []
    ep_rot_all: list[float] = []
    ep_pos_left: list[float] = []
    ep_pos_right: list[float] = []
    ep_rot_left: list[float] = []
    ep_rot_right: list[float] = []

    frame_stride = max(int(cfg["frame_stride"]), 1)
    max_frames_per_episode = int(cfg["max_frames_per_episode"])
    frame_indices = np.arange(states.shape[0], dtype=np.int64)[::frame_stride]
    if max_frames_per_episode > 0:
        frame_indices = frame_indices[:max_frames_per_episode]

    for local_i in frame_indices:
        q_t = np.asarray(states[local_i], dtype=np.float64).reshape(-1)
        a_t = np.asarray(actions[local_i], dtype=np.float64).reshape(-1)
        if q_t.size != 12 or a_t.size != 12:
            raise ValueError(f"{episode_ref}: expected 12D state/action, got {q_t.size}/{a_t.size}")

        in_payload = {
            "observation/top_rgb": dummy_top,
            "observation/left_rgb": dummy_left,
            "observation/right_rgb": dummy_right,
            "observation/state": q_t,
            "actions": a_t,
            "prompt": "",
        }
        in_out = input_tf(in_payload)
        obs_input_16d = np.asarray(in_out["state"], dtype=np.float64).reshape(-1)
        action_input_16d = np.asarray(in_out["actions"], dtype=np.float64).reshape(-1)
        if obs_input_16d.size < 16 or action_input_16d.size < 16:
            raise ValueError(
                f"{episode_ref}: transform output dims invalid at frame {local_i}: "
                f"state={obs_input_16d.size}, actions={action_input_16d.size}"
            )

        out_payload = {
            "state": obs_input_16d,
            "state_joint": np.asarray(in_out["state_joint"], dtype=np.float64),
            "actions": action_input_16d[np.newaxis, :],
        }
        out_out = output_tf(out_payload)
        action_ik_12d = np.asarray(out_out["actions"], dtype=np.float64).reshape(-1)
        if action_ik_12d.size < 12:
            raise ValueError(f"{episode_ref}: output transform returned invalid action dim {action_ik_12d.size}")
        action_ik_12d = action_ik_12d[:12]

        rt_payload = {
            "observation/top_rgb": dummy_top,
            "observation/left_rgb": dummy_left,
            "observation/right_rgb": dummy_right,
            "observation/state": q_t,
            "actions": action_ik_12d,
            "prompt": "",
        }
        rt_out = input_tf(rt_payload)
        action_roundtrip_16d = np.asarray(rt_out["actions"], dtype=np.float64).reshape(-1)
        if action_roundtrip_16d.size < 16:
            raise ValueError(f"{episode_ref}: roundtrip action dim invalid: {action_roundtrip_16d.size}")

        lp, lr = _pose8_errors_deg_m(action_input_16d[:8], action_roundtrip_16d[:8], pose_quat_order)
        rp, rr = _pose8_errors_deg_m(action_input_16d[8:16], action_roundtrip_16d[8:16], pose_quat_order)
        ep_pos_left.append(lp)
        ep_pos_right.append(rp)
        ep_rot_left.append(lr)
        ep_rot_right.append(rr)
        ep_pos_all.extend((lp, rp))
        ep_rot_all.extend((lr, rr))

    return {
        "episode_ref": episode_ref,
        "frames": int(frame_indices.size),
        "pos_all": ep_pos_all,
        "pos_left": ep_pos_left,
        "pos_right": ep_pos_right,
        "rot_all": ep_rot_all,
        "rot_left": ep_rot_left,
        "rot_right": ep_rot_right,
        "ee_position_error_m": {
            "all_arms": _summary(ep_pos_all),
            "left": _summary(ep_pos_left),
            "right": _summary(ep_pos_right),
        },
        "ee_orientation_error_deg": {
            "all_arms": _summary(ep_rot_all),
            "left": _summary(ep_rot_left),
            "right": _summary(ep_rot_right),
        },
    }


def _evaluate_parquet_worker(file_path_str: str, root_str: str, cfg: dict[str, Any]) -> dict[str, Any]:
    _prepare_import_path(Path(str(cfg["openpi_src"])))

    from openpi.policies.lehome_camera_cv_policy import LehomeCameraCVInputs, LehomeCameraCVOutputs
    from openpi.training.config import LeRobotLehomeCameraCVDataConfig

    data_cfg = LeRobotLehomeCameraCVDataConfig()
    model_type = _parse_model_type(str(cfg["model_type"]))
    input_tf = LehomeCameraCVInputs(
        model_type=model_type,
        fk_json_path=str(cfg["fk_json"]),
        camera_config_json_path=str(cfg["camera_json"]),
        state_unit=str(cfg["state_unit"]),
        dataset_joint_order_csv=str(cfg["dataset_joint_order"]),
        pose_quat_order=str(cfg["pose_quat_order"]),
    )
    output_tf = LehomeCameraCVOutputs(
        model_action_dim=int(data_cfg.action_dim),
        output_action_dim=int(data_cfg.output_action_dim),
        fk_json_path=str(cfg["fk_json"]),
        camera_config_json_path=str(cfg["camera_json"]),
        state_unit=str(cfg["state_unit"]),
        dataset_joint_order_csv=str(cfg["dataset_joint_order"]),
        pose_quat_order=str(cfg["pose_quat_order"]),
        damping=float(cfg["damping"]),
        alpha=float(cfg["alpha"]),
        line_search_alphas_csv=str(cfg["line_search_alphas"]),
        fallback_tol_factor=float(cfg["fallback_tol_factor"]),
        pos_weight=float(cfg["pos_weight"]),
        rot_weight=float(cfg["rot_weight"]),
        max_iters=int(cfg["max_iters"]),
        tol_pos_m=float(cfg["tol_pos_m"]),
        tol_rot_deg=float(cfg["tol_rot_deg"]),
        max_step_norm=float(cfg["max_step_norm"]),
        enforce_limits=bool(cfg["enforce_limits"]),
    )

    file_path = Path(file_path_str)
    root = Path(root_str)
    try:
        states, actions, episode_indices = _load_file_arrays(
            file_path,
            state_column=str(cfg["state_column"]),
            action_column=str(cfg["action_column"]),
        )
        records = []
        pos_all: list[float] = []
        rot_all: list[float] = []
        pos_left: list[float] = []
        pos_right: list[float] = []
        rot_left: list[float] = []
        rot_right: list[float] = []
        frames_total = 0

        unique_episode_indices = np.unique(episode_indices)
        for episode_index in unique_episode_indices:
            mask = episode_indices == episode_index
            episode_ref = f"{file_path.relative_to(root)}::episode_index={int(episode_index)}"
            rec = _evaluate_episode_arrays(
                episode_ref=episode_ref,
                states=states[mask],
                actions=actions[mask],
                input_tf=input_tf,
                output_tf=output_tf,
                cfg=cfg,
            )
            frames_total += int(rec["frames"])
            pos_all.extend(rec["pos_all"])
            rot_all.extend(rec["rot_all"])
            pos_left.extend(rec["pos_left"])
            pos_right.extend(rec["pos_right"])
            rot_left.extend(rec["rot_left"])
            rot_right.extend(rec["rot_right"])
            records.append(
                {
                    "episode_ref": rec["episode_ref"],
                    "frames": int(rec["frames"]),
                    "ee_position_error_m": rec["ee_position_error_m"],
                    "ee_orientation_error_deg": rec["ee_orientation_error_deg"],
                }
            )

        return {
            "ok": True,
            "file": str(file_path),
            "episodes": records,
            "frames": frames_total,
            "pos_all": pos_all,
            "pos_left": pos_left,
            "pos_right": pos_right,
            "rot_all": rot_all,
            "rot_left": rot_left,
            "rot_right": rot_right,
        }
    except Exception as exc:
        return {"ok": False, "file": str(file_path), "error": repr(exc)}


def main() -> None:
    _prepare_import_path(DEFAULT_OPENPI_SRC)
    from openpi.training.config import LeRobotLehomeCameraCVDataConfig

    data_cfg = LeRobotLehomeCameraCVDataConfig()

    parser = argparse.ArgumentParser(
        description="Evaluate LeHome camera-CV policy FK/IK roundtrip error on LeRobot parquet files."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--glob", type=str, default="data/**/*.parquet")
    parser.add_argument("--state-column", type=str, default=STATE_COLUMN)
    parser.add_argument("--action-column", type=str, default="auto", help="auto, actions, or action")
    parser.add_argument("--openpi-src", type=Path, default=DEFAULT_OPENPI_SRC)
    parser.add_argument("--fk-json", type=Path, default=DEFAULT_FK_JSON)
    parser.add_argument("--camera-json", type=Path, default=DEFAULT_CAMERA_JSON)
    parser.add_argument("--state-unit", type=str, choices=("rad", "deg"), default=data_cfg.state_unit)
    parser.add_argument("--dataset-joint-order", type=str, default=data_cfg.dataset_joint_order_csv)
    parser.add_argument("--pose-quat-order", type=str, choices=("wxyz", "xyzw"), default=data_cfg.pose_quat_order)
    parser.add_argument("--model-type", type=str, default="pi05", help="pi0 | pi05 | pi0_fast")
    parser.add_argument("--damping", type=float, default=data_cfg.damping)
    parser.add_argument("--alpha", type=float, default=data_cfg.alpha)
    parser.add_argument("--line-search-alphas", type=str, default=data_cfg.line_search_alphas_csv)
    parser.add_argument("--fallback-tol-factor", type=float, default=data_cfg.fallback_tol_factor)
    parser.add_argument("--pos-weight", type=float, default=data_cfg.pos_weight)
    parser.add_argument("--rot-weight", type=float, default=data_cfg.rot_weight)
    parser.add_argument("--max-iters", type=int, default=data_cfg.max_iters)
    parser.add_argument("--tol-pos-m", type=float, default=data_cfg.tol_pos_m)
    parser.add_argument("--tol-rot-deg", type=float, default=data_cfg.tol_rot_deg)
    parser.add_argument("--max-step-norm", type=float, default=data_cfg.max_step_norm)
    parser.add_argument("--enforce-limits", dest="enforce_limits", action="store_true", default=data_cfg.enforce_limits)
    parser.add_argument("--no-enforce-limits", dest="enforce_limits", action="store_false")
    parser.add_argument("--workers", type=int, default=8, help="Parquet-file parallel workers.")
    parser.add_argument("--max-files", type=int, default=0, help="0 means all matching parquet files.")
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames-per-episode", type=int, default=0, help="0 means all frames.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=artifacts_path("common", "roundtrip_parquet_stats.json"),
    )
    parser.add_argument("--fail-fast", action="store_true", default=False)
    args = parser.parse_args()

    root = args.root.resolve()
    openpi_src = args.openpi_src.resolve()
    fk_json = args.fk_json.resolve()
    camera_json = args.camera_json.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")
    if not openpi_src.exists():
        raise FileNotFoundError(f"OpenPI src not found: {openpi_src}")
    if not fk_json.exists():
        raise FileNotFoundError(f"FK JSON not found: {fk_json}")
    if not camera_json.exists():
        raise FileNotFoundError(f"Camera JSON not found: {camera_json}")

    parquet_files = sorted(root.glob(args.glob))
    if args.max_files > 0:
        parquet_files = parquet_files[: args.max_files]
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {root} with glob {args.glob!r}")

    line_search_alphas = tuple(float(v.strip()) for v in str(args.line_search_alphas).split(",") if v.strip())
    if not line_search_alphas or any(v <= 0.0 for v in line_search_alphas):
        raise ValueError("--line-search-alphas must contain positive comma-separated values")

    cfg = {
        "openpi_src": str(openpi_src),
        "state_column": str(args.state_column),
        "action_column": str(args.action_column),
        "fk_json": str(fk_json),
        "camera_json": str(camera_json),
        "state_unit": str(args.state_unit),
        "dataset_joint_order": str(args.dataset_joint_order),
        "pose_quat_order": str(args.pose_quat_order),
        "model_type": str(args.model_type),
        "damping": float(args.damping),
        "alpha": float(args.alpha),
        "line_search_alphas": str(args.line_search_alphas),
        "fallback_tol_factor": float(args.fallback_tol_factor),
        "pos_weight": float(args.pos_weight),
        "rot_weight": float(args.rot_weight),
        "max_iters": int(args.max_iters),
        "tol_pos_m": float(args.tol_pos_m),
        "tol_rot_deg": float(args.tol_rot_deg),
        "max_step_norm": float(args.max_step_norm),
        "enforce_limits": bool(args.enforce_limits),
        "frame_stride": max(int(args.frame_stride), 1),
        "max_frames_per_episode": max(int(args.max_frames_per_episode), 0),
    }

    workers = max(int(args.workers), 1)
    pos_err_all: list[float] = []
    rot_err_all: list[float] = []
    pos_err_left: list[float] = []
    pos_err_right: list[float] = []
    rot_err_left: list[float] = []
    rot_err_right: list[float] = []
    episode_records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    frames_total = 0

    print(f"root: {root}")
    print(f"parquet files: {len(parquet_files)}")
    print(f"fk json: {fk_json}")
    print(f"camera json: {camera_json}")
    print(f"workers: {workers}")

    if workers == 1:
        iterator = (
            _evaluate_parquet_worker(str(file_path), str(root), cfg)
            for file_path in tqdm(parquet_files, desc="Evaluating parquet files", unit="file")
        )
        for result in iterator:
            if result["ok"]:
                frames_total += int(result["frames"])
                pos_err_all.extend(result["pos_all"])
                pos_err_left.extend(result["pos_left"])
                pos_err_right.extend(result["pos_right"])
                rot_err_all.extend(result["rot_all"])
                rot_err_left.extend(result["rot_left"])
                rot_err_right.extend(result["rot_right"])
                episode_records.extend(result["episodes"])
            else:
                failures.append({"file": result["file"], "error": result["error"]})
                if args.fail_fast:
                    raise RuntimeError(f"File failed: {result['file']}\n{result['error']}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_evaluate_parquet_worker, str(file_path), str(root), cfg): file_path
                for file_path in parquet_files
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating parquet files", unit="file"):
                result = future.result()
                if result["ok"]:
                    frames_total += int(result["frames"])
                    pos_err_all.extend(result["pos_all"])
                    pos_err_left.extend(result["pos_left"])
                    pos_err_right.extend(result["pos_right"])
                    rot_err_all.extend(result["rot_all"])
                    rot_err_left.extend(result["rot_left"])
                    rot_err_right.extend(result["rot_right"])
                    episode_records.extend(result["episodes"])
                else:
                    failures.append({"file": result["file"], "error": result["error"]})
                    if args.fail_fast:
                        for pending in futures:
                            pending.cancel()
                        raise RuntimeError(f"File failed: {result['file']}\n{result['error']}")

    report = {
        "metadata": {
            "root": str(root),
            "glob": args.glob,
            "parquet_files": int(len(parquet_files)),
            "files_failed": int(len(failures)),
            "episodes_processed": int(len(episode_records)),
            "workers": int(workers),
            "frames_processed": int(frames_total),
            "frame_stride": int(cfg["frame_stride"]),
            "max_frames_per_episode": int(cfg["max_frames_per_episode"]),
            "state_column": args.state_column,
            "action_column": args.action_column,
            "openpi_src": str(openpi_src),
            "fk_json": str(fk_json),
            "camera_json": str(camera_json),
            "state_unit": args.state_unit,
            "dataset_joint_order": args.dataset_joint_order,
            "pose_quat_order": args.pose_quat_order,
            "model_type": args.model_type,
            "policy_transform_classes_tested": [
                "LehomeCameraCVInputs",
                "LehomeCameraCVOutputs",
            ],
            "ik_params": {
                "damping": float(args.damping),
                "alpha": float(args.alpha),
                "line_search_alphas": [float(v) for v in line_search_alphas],
                "fallback_tol_factor": float(args.fallback_tol_factor),
                "pos_weight": float(args.pos_weight),
                "rot_weight": float(args.rot_weight),
                "max_iters": int(args.max_iters),
                "tol_pos_m": float(args.tol_pos_m),
                "tol_rot_deg": float(args.tol_rot_deg),
                "max_step_norm": float(args.max_step_norm),
                "enforce_limits": bool(args.enforce_limits),
            },
        },
        "global_summary": {
            "ee_position_error_m": {
                "all_arms": _summary(pos_err_all),
                "left": _summary(pos_err_left),
                "right": _summary(pos_err_right),
            },
            "ee_orientation_error_deg": {
                "all_arms": _summary(rot_err_all),
                "left": _summary(rot_err_left),
                "right": _summary(rot_err_right),
            },
        },
        "failures": failures,
        "episodes": episode_records,
    }

    out_json = args.out_json.resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved stats JSON: {out_json}")
    print(
        "Done: "
        f"files={len(parquet_files)}, failed={len(failures)}, "
        f"episodes={len(episode_records)}, frames_processed={frames_total}, "
        f"arm_frame_samples={len(pos_err_all)}"
    )
    g_pos = report["global_summary"]["ee_position_error_m"]["all_arms"]
    g_rot = report["global_summary"]["ee_orientation_error_deg"]["all_arms"]
    if g_pos and g_rot:
        print(
            "Global all-arms position stats: "
            f"min={g_pos['min']:.6g}, p5={g_pos['p5']:.6g}, median={g_pos['median']:.6g}, "
            f"p75={g_pos['p75']:.6g}, p85={g_pos['p85']:.6g}, p90={g_pos['p90']:.6g}, "
            f"p95={g_pos['p95']:.6g}, p98={g_pos['p98']:.6g}, "
            f"p99={g_pos['p99']:.6g}, p99.5={g_pos['p99_5']:.6g}, p99.9={g_pos['p99_9']:.6g}, "
            f"p99.99={g_pos['p99_99']:.6g}, "
            f"p99.999={g_pos['p99_999']:.6g}, "
            f"max={g_pos['max']:.6g}"
        )
        print(
            "Global all-arms orientation stats: "
            f"min={g_rot['min']:.6g}, p5={g_rot['p5']:.6g}, median={g_rot['median']:.6g}, "
            f"p75={g_rot['p75']:.6g}, p85={g_rot['p85']:.6g}, p90={g_rot['p90']:.6g}, "
            f"p95={g_rot['p95']:.6g}, p98={g_rot['p98']:.6g}, "
            f"p99={g_rot['p99']:.6g}, p99.5={g_rot['p99_5']:.6g}, p99.9={g_rot['p99_9']:.6g}, "
            f"p99.99={g_rot['p99_99']:.6g}, "
            f"p99.999={g_rot['p99_999']:.6g}, "
            f"max={g_rot['max']:.6g}"
        )


if __name__ == "__main__":
    main()
