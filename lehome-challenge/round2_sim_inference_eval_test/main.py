"""Sequential LeHome sim eval against one final Round 2 gRPC Docker server."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from isaaclab.app import AppLauncher

from parallel_eval.common import dump_json
from parallel_eval.common import load_eval_garments
from parallel_eval.common import load_json
from parallel_eval.common import sanitize_name
from parallel_eval.common import summarize_metrics


_SINGLE_GPU_RENDER_KIT_ARGS = [
    "--/renderer/multiGpu/enabled=false",
    "--/renderer/multiGpu/autoEnable=false",
    "--/renderer/multiGpu/maxGpuCount=1",
]


def _ensure_repo_pythonpath(env: dict[str, str], repo_root: Path) -> None:
    required = [str(repo_root), str(repo_root / "source" / "lehome")]
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    merged: list[str] = []
    for p in required + existing:
        if p and p not in merged:
            merged.append(p)
    env["PYTHONPATH"] = os.pathsep.join(merged)


def _merge_kit_args(existing_kit_args: str | None, force_single_gpu_render: bool) -> str:
    tokens = [token for token in str(existing_kit_args or "").split() if token]
    if force_single_gpu_render:
        for token in _SINGLE_GPU_RENDER_KIT_ARGS:
            if token not in tokens:
                tokens.append(token)
    return " ".join(tokens)


def _prepend_isaac_warp_core() -> None:
    """Prefer Isaac's bundled Warp over an incompatible site-packages warp.

    Isaac Sim 5.1 extensions expect the Warp API bundled with omni.warp.core.
    IsaacLab's unpinned `warp-lang` dependency, or the unrelated `warp` package,
    can shadow that bundle in normal Python site-packages.
    """

    isaacsim_spec = importlib.util.find_spec("isaacsim")
    if isaacsim_spec is None or not isaacsim_spec.submodule_search_locations:
        return

    isaacsim_dir = Path(next(iter(isaacsim_spec.submodule_search_locations))).resolve()
    candidates = sorted(
        (isaacsim_dir / "extscache").glob("omni.warp.core-*"),
        key=lambda path: path.name,
        reverse=True,
    )
    for candidate in candidates:
        if (candidate / "warp" / "__init__.py").exists():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            for module_name in list(sys.modules):
                if module_name == "warp" or module_name.startswith("warp."):
                    sys.modules.pop(module_name, None)
            return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sequential sim eval against a single Round 2 gRPC policy server."
    )
    parser.add_argument("--mode", type=str, default="master", choices=["master", "worker"])

    parser.add_argument("--task", type=str, default="LeHome-BiSO101-Direct-Garment-v2")
    parser.add_argument("--max_steps", type=int, default=600)
    parser.add_argument("--num_episodes", type=int, default=5)
    parser.add_argument("--step_hz", type=int, default=30)
    parser.add_argument(
        "--worker_timeout_sec",
        type=int,
        default=None,
        help="Per-garment worker timeout. If omitted, a conservative timeout is auto-derived.",
    )

    parser.add_argument(
        "--garment_type",
        type=str,
        default="top_long",
        choices=["top_long", "top_short", "pant_long", "pant_short", "custom"],
    )
    parser.add_argument(
        "--garments_csv",
        type=str,
        default=None,
        help="Comma-separated garment names override. If set, skips --garment_type list loading.",
    )
    parser.add_argument("--allow_duplicate_garments", action="store_true", default=False)
    parser.add_argument("--garment_version", type=str, default="Release")
    parser.add_argument("--garment_cfg_base_path", type=str, default="Assets/objects/Challenge_Garment")
    parser.add_argument(
        "--particle_cfg_path",
        type=str,
        default="source/lehome/lehome/tasks/bedroom/config_file/particle_garment_cfg.yaml",
    )
    parser.add_argument("--task_description", type=str, default="fold the garment on the table")
    parser.add_argument("--use_random_seed", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stabilize_steps", type=int, default=20)
    parser.add_argument("--sim_device", type=str, default="cpu")
    parser.add_argument(
        "--gpu_ids",
        type=str,
        default=None,
        help=(
            "Optional comma-separated physical GPU ids eligible for the single worker, e.g. '0' or '2'. "
            "By default the first detected GPU is used, matching parallel_eval worker pinning."
        ),
    )
    parser.add_argument(
        "--force_single_gpu_render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Force worker Kit renderer settings to single-GPU mode "
            "(disable renderer.multiGpu.*), matching parallel_eval."
        ),
    )

    parser.add_argument("--policy_server_addr", type=str, default="localhost:8080")
    parser.add_argument("--actions_per_chunk", type=int, default=5)
    parser.add_argument("--grpc_timeout_sec", type=float, default=30.0)
    parser.add_argument(
        "--convert_sim_rad_to_docker_deg",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Convert sim rad state/actions to the final Docker degree boundary and back.",
    )

    parser.add_argument("--use_ee_pose", action="store_true", default=False)
    parser.add_argument("--ee_urdf_path", type=str, default="Assets/robots/so101_new_calib.urdf")

    parser.add_argument("--output_root", type=str, default="outputs/round2_sim_inference_eval_test")
    parser.add_argument("--record_episodes", action="store_true", default=False)
    parser.add_argument("--record_video", action="store_true", default=False)
    parser.add_argument("--record_all_episodes", action="store_true", default=False)
    parser.add_argument("--record_fps", type=int, default=30)
    parser.add_argument("--record_output_root", type=str, default=None)
    parser.add_argument("--record_garmet_type", type=str, default="four_types_merged")
    parser.add_argument("--record_export_garment_name", type=str, default="chunk-000__file-000")
    parser.add_argument("--record_keep_frame_images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record_inbuilt_step_rewards", action="store_true", default=False)
    parser.add_argument(
        "--time-analytics",
        dest="time_analytics",
        action="store_true",
        default=False,
        help="Record timing breakdowns in worker metrics.",
    )

    # Unsupported parallel/latent options kept as explicit errors for command parity.
    parser.add_argument("--record_policy_latent", action="store_true", default=False)
    parser.add_argument("--record_for_ppo_rollout", action="store_true", default=False)

    # Worker-internal args.
    parser.add_argument("--garment_name", type=str, default=None)
    parser.add_argument("--worker_id", type=int, default=-1)
    parser.add_argument("--worker_metrics_path", type=str, default=None)
    parser.add_argument("--worker_progress_path", type=str, default=None)
    parser.add_argument("--worker_record_dir", type=str, default=None)

    AppLauncher.add_app_launcher_args(parser)
    return parser


def _resolve_garments(args: argparse.Namespace) -> list[str]:
    if args.garments_csv:
        raw = [g.strip() for g in str(args.garments_csv).split(",") if g.strip()]
        if args.allow_duplicate_garments:
            return raw
        seen: set[str] = set()
        unique: list[str] = []
        for garment in raw:
            if garment not in seen:
                seen.add(garment)
                unique.append(garment)
        return unique

    return load_eval_garments(
        garment_type=args.garment_type,
        garment_cfg_base_path=args.garment_cfg_base_path,
        garment_version=args.garment_version,
        preserve_duplicates=bool(args.allow_duplicate_garments),
    )


def _worker_timeout(args: argparse.Namespace) -> int:
    if args.worker_timeout_sec is not None:
        if args.worker_timeout_sec <= 0:
            raise ValueError("--worker_timeout_sec must be > 0 when provided.")
        return int(args.worker_timeout_sec)
    est_episode_sec = (args.max_steps / max(args.step_hz, 1)) + 30.0
    return int(max(600.0, 180.0 + 1.5 * args.num_episodes * est_episode_sec))


def _resolve_worker_gpu_ids(args: argparse.Namespace) -> tuple[int, list[int]]:
    detected_gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not args.gpu_ids:
        return detected_gpu_count, ([0] if detected_gpu_count > 0 else [])

    if detected_gpu_count <= 0:
        raise ValueError("--gpu_ids was provided but no CUDA GPUs were detected.")

    parsed_gpu_ids: list[int] = []
    for token in str(args.gpu_ids).split(","):
        token = token.strip()
        if not token:
            continue
        gpu_id = int(token)
        if gpu_id < 0 or gpu_id >= detected_gpu_count:
            raise ValueError(f"Invalid gpu id {gpu_id}. Detected GPU ids are 0..{detected_gpu_count - 1}.")
        parsed_gpu_ids.append(gpu_id)
    if not parsed_gpu_ids:
        raise ValueError("--gpu_ids did not contain any valid ids.")
    return detected_gpu_count, sorted(set(parsed_gpu_ids))


def _worker_cmd(
    args: argparse.Namespace,
    worker_id: int,
    garment: str,
    run_dir: Path,
    record_root: Path,
    worker_device: str,
) -> list[str]:
    workers_dir = run_dir / "workers"
    safe = sanitize_name(garment)
    metrics_path = workers_dir / f"worker_{worker_id:03d}_{safe}.json"
    progress_path = workers_dir / f"worker_{worker_id:03d}_{safe}.progress.json"
    record_dir = record_root / f"worker_{worker_id:03d}_{safe}"

    cmd = [
        sys.executable,
        "-m",
        "round2_sim_inference_eval_test",
        "--mode",
        "worker",
        "--headless",
        "--device",
        str(worker_device),
        "--sim_device",
        str(args.sim_device),
        "--task",
        args.task,
        "--max_steps",
        str(args.max_steps),
        "--num_episodes",
        str(args.num_episodes),
        "--step_hz",
        str(args.step_hz),
        "--garment_cfg_base_path",
        args.garment_cfg_base_path,
        "--particle_cfg_path",
        args.particle_cfg_path,
        "--task_description",
        args.task_description,
        "--garment_name",
        garment,
        "--garment_version",
        args.garment_version,
        "--policy_server_addr",
        args.policy_server_addr,
        "--actions_per_chunk",
        str(args.actions_per_chunk),
        "--grpc_timeout_sec",
        str(args.grpc_timeout_sec),
        "--worker_id",
        str(worker_id),
        "--worker_metrics_path",
        str(metrics_path),
        "--worker_progress_path",
        str(progress_path),
        "--output_root",
        str(run_dir),
        "--record_garmet_type",
        str(args.record_garmet_type),
        "--record_export_garment_name",
        str(args.record_export_garment_name),
        "--record_fps",
        str(args.record_fps),
        "--worker_record_dir",
        str(record_dir),
        "--stabilize_steps",
        str(args.stabilize_steps),
        "--seed",
        str(args.seed),
    ]
    if getattr(args, "enable_cameras", False):
        cmd.append("--enable_cameras")
    if getattr(args, "use_random_seed", False):
        cmd.append("--use_random_seed")
    if getattr(args, "use_ee_pose", False):
        cmd.extend(["--use_ee_pose", "--ee_urdf_path", str(args.ee_urdf_path)])
    if getattr(args, "record_episodes", False):
        cmd.append("--record_episodes")
    if getattr(args, "record_video", False):
        cmd.append("--record_video")
    if getattr(args, "record_all_episodes", False):
        cmd.append("--record_all_episodes")
    if getattr(args, "record_inbuilt_step_rewards", False):
        cmd.append("--record_inbuilt_step_rewards")
    if not bool(getattr(args, "record_keep_frame_images", True)):
        cmd.append("--no-record_keep_frame_images")
    if getattr(args, "time_analytics", False):
        cmd.append("--time-analytics")
    if not bool(getattr(args, "convert_sim_rad_to_docker_deg", True)):
        cmd.append("--no-convert_sim_rad_to_docker_deg")
    worker_kit_args = _merge_kit_args(
        existing_kit_args=getattr(args, "kit_args", ""),
        force_single_gpu_render=bool(getattr(args, "force_single_gpu_render", True)),
    )
    if worker_kit_args:
        cmd.extend(["--kit_args", worker_kit_args])
    return cmd


def _terminate_process(proc: subprocess.Popen[Any], grace_sec: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
    except Exception:
        pass

    deadline = time.time() + grace_sec
    while proc.poll() is None and time.time() < deadline:
        time.sleep(0.1)

    if proc.poll() is None:
        try:
            if os.name == "nt":
                proc.kill()
            else:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
        except Exception:
            pass


def _run_worker_process(cmd: list[str], repo_root: Path, log_path: Path, timeout_sec: int) -> tuple[int, bool, float]:
    env = os.environ.copy()
    _ensure_repo_pythonpath(env, repo_root)
    started = time.time()
    timed_out = False
    with open(log_path, "w", encoding="utf-8") as log_f:
        log_f.write("COMMAND: " + " ".join(cmd) + "\n\n")
        log_f.flush()
        popen_kwargs: dict[str, Any] = {
            "cwd": str(repo_root),
            "env": env,
            "stdout": log_f,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["preexec_fn"] = os.setsid

        proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            while True:
                return_code = proc.poll()
                if return_code is not None:
                    break
                if timeout_sec > 0 and time.time() - started > timeout_sec:
                    timed_out = True
                    log_f.write(f"\nTIMEOUT after {timeout_sec}s\n")
                    log_f.flush()
                    _terminate_process(proc)
                    return_code = proc.poll()
                    if return_code is None:
                        return_code = -1
                    break
                time.sleep(0.25)
        except KeyboardInterrupt:
            log_f.write("\nINTERRUPTED by user\n")
            log_f.flush()
            _terminate_process(proc, grace_sec=2.0)
            return_code = proc.poll()
            if return_code is None:
                return_code = -2
            raise

    return int(return_code), bool(timed_out), float(time.time() - started)


def _merge_outputs(args: argparse.Namespace, run_dir: Path, worker_payloads: list[dict[str, Any]]) -> dict[str, Any]:
    per_garment: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for payload in worker_payloads:
        metrics = list(payload.get("metrics", []))
        garment = str(payload.get("garment_name", "unknown"))
        summary = summarize_metrics(metrics)
        summary.update(
            {
                "garment_name": garment,
                "worker_id": int(payload.get("worker_id", -1)),
                "gpu_id": int(payload.get("gpu_id", -1)),
                "worker_device": str(payload.get("worker_device", "unknown")),
                "status": payload.get("status", "unknown"),
                "error": payload.get("error"),
                "return_code": int(payload.get("return_code", 0)),
                "timed_out": bool(payload.get("timed_out", False)),
                "runtime_sec": float(payload.get("runtime_sec", 0.0)),
            }
        )
        status_ok = payload.get("status") == "ok" and int(payload.get("return_code", 0)) == 0
        per_garment.append(summary)
        if not status_ok:
            failures.append(
                {
                    "worker_id": payload.get("worker_id"),
                    "gpu_id": payload.get("gpu_id", -1),
                    "garment_name": garment,
                    "error": payload.get("error") or "worker reported failure",
                    "return_code": int(payload.get("return_code", 0)),
                    "timed_out": bool(payload.get("timed_out", False)),
                    "runtime_sec": float(payload.get("runtime_sec", 0.0)),
                    "log_path": payload.get("log_path"),
                }
            )
        for metric in metrics:
            merged = dict(metric)
            merged["garment_name"] = garment
            merged["worker_id"] = int(payload.get("worker_id", -1))
            all_metrics.append(merged)

    overall = summarize_metrics(all_metrics)
    result = {
        "mode": "single_round2_grpc_sequential",
        "headless_only": True,
        "policy_server_addr": args.policy_server_addr,
        "actions_per_chunk": int(args.actions_per_chunk),
        "convert_sim_rad_to_docker_deg": bool(args.convert_sim_rad_to_docker_deg),
        "max_workers": 1,
        "detected_gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_ids_arg": args.gpu_ids,
        "force_single_gpu_render": bool(getattr(args, "force_single_gpu_render", True)),
        "garment_type": args.garment_type,
        "garments_csv": args.garments_csv,
        "garment_version": args.garment_version,
        "num_garments": len(per_garment),
        "num_episodes_per_garment": int(args.num_episodes),
        "overall": overall,
        "per_garment": per_garment,
        "failures": failures,
        "episodes": all_metrics,
    }
    dump_json(run_dir / "summary.json", result)
    return result


def run_worker_mode(args: argparse.Namespace) -> int:
    _prepend_isaac_warp_core()
    import round2_sim_inference_eval_test.round2_grpc_policy  # noqa: F401
    from parallel_eval.main import run_worker

    os.environ["ROUND2_POLICY_SERVER_ADDR"] = str(args.policy_server_addr)
    os.environ["ROUND2_ACTIONS_PER_CHUNK"] = str(args.actions_per_chunk)
    os.environ["ROUND2_GRPC_TIMEOUT_SEC"] = str(args.grpc_timeout_sec)
    os.environ["ROUND2_CONVERT_SIM_RAD_TO_DOCKER_DEG"] = "1" if args.convert_sim_rad_to_docker_deg else "0"

    args.policy_type = "round2_grpc"
    args.policy_path = str(args.policy_server_addr)
    args.worker_policy_path = str(args.policy_server_addr)
    args.dataset_root = None
    args.record_policy_latent = False
    args.record_for_ppo_rollout = False
    return run_worker(args)


def run_master(args: argparse.Namespace) -> int:
    if not getattr(args, "headless", False):
        raise ValueError("round2_sim_inference_eval_test supports --headless only.")
    if str(args.sim_device).lower() != "cpu":
        print(f"[round2_sim_inference_eval_test] Forcing sim_device to cpu (received '{args.sim_device}').")
    args.sim_device = "cpu"
    if str(args.device).lower() != "cpu":
        print(f"[round2_sim_inference_eval_test] Forcing device to cpu (received '{args.device}').")
    args.device = "cpu"

    if args.record_policy_latent:
        raise ValueError("Round 2 gRPC Docker server does not return policy_latent; omit --record_policy_latent.")
    if args.record_for_ppo_rollout:
        raise ValueError("Round 2 gRPC Docker server does not return PPO metadata; omit --record_for_ppo_rollout.")
    if args.record_video and not args.record_episodes:
        raise ValueError("--record_video requires --record_episodes.")
    if args.record_inbuilt_step_rewards and not args.record_episodes:
        raise ValueError("--record_inbuilt_step_rewards requires --record_episodes.")
    if args.record_episodes and not getattr(args, "enable_cameras", False):
        raise ValueError("--record_episodes requires --enable_cameras.")
    if int(args.actions_per_chunk) <= 0:
        raise ValueError("--actions_per_chunk must be > 0.")

    garments = _resolve_garments(args)
    if not garments:
        raise ValueError("No garments resolved for evaluation.")

    detected_gpu_count, gpu_ids_for_workers = _resolve_worker_gpu_ids(args)
    worker_gpu_id = gpu_ids_for_workers[0] if gpu_ids_for_workers else -1
    worker_device = f"cuda:{worker_gpu_id}" if worker_gpu_id >= 0 else "cpu"
    worker_kit_args = _merge_kit_args(
        existing_kit_args=getattr(args, "kit_args", ""),
        force_single_gpu_render=bool(args.force_single_gpu_render),
    )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / f"run_{stamp}_{sanitize_name(args.garment_type)}"
    workers_dir = run_dir / "workers"
    workers_dir.mkdir(parents=True, exist_ok=True)
    record_root = Path(args.record_output_root) if args.record_output_root else run_dir / "recorded_episodes"
    if args.record_episodes:
        record_root.mkdir(parents=True, exist_ok=True)

    config = {
        "mode": "master",
        "task": args.task,
        "device": args.device,
        "sim_device": args.sim_device,
        "worker_device": worker_device,
        "max_workers": 1,
        "detected_gpu_count": detected_gpu_count,
        "gpu_ids_arg": args.gpu_ids,
        "gpu_ids_for_workers": gpu_ids_for_workers,
        "force_single_gpu_render": bool(args.force_single_gpu_render),
        "kit_args_base": getattr(args, "kit_args", ""),
        "kit_args_worker_injected": worker_kit_args,
        "policy_server_addr": args.policy_server_addr,
        "actions_per_chunk": int(args.actions_per_chunk),
        "grpc_timeout_sec": float(args.grpc_timeout_sec),
        "convert_sim_rad_to_docker_deg": bool(args.convert_sim_rad_to_docker_deg),
        "garment_type": args.garment_type,
        "garments_csv": args.garments_csv,
        "garment_version": args.garment_version,
        "garments": garments,
        "num_episodes": int(args.num_episodes),
        "max_steps": int(args.max_steps),
        "step_hz": int(args.step_hz),
        "record_episodes": bool(args.record_episodes),
        "record_video": bool(args.record_video),
        "record_all_episodes": bool(args.record_all_episodes),
        "record_inbuilt_step_rewards": bool(args.record_inbuilt_step_rewards),
        "record_output_root": str(record_root),
    }
    dump_json(run_dir / "config.json", config)
    print(f"[round2_sim_inference_eval_test] Run dir: {run_dir}")
    print(f"[round2_sim_inference_eval_test] Garments: {len(garments)}")
    print(f"[round2_sim_inference_eval_test] Simulation device: {args.sim_device} (forced)")
    print("[round2_sim_inference_eval_test] Max concurrent workers: 1")
    if worker_gpu_id >= 0:
        print(
            "[round2_sim_inference_eval_test] GPU pinning: enabled "
            f"(worker uses --device {worker_device}; detected={detected_gpu_count}, pool={gpu_ids_for_workers})."
        )
    else:
        print(
            "[round2_sim_inference_eval_test] GPU pinning: disabled "
            f"(detected={detected_gpu_count}; worker uses --device cpu)."
        )
    if args.force_single_gpu_render:
        print(
            "[round2_sim_inference_eval_test] Worker renderer MGPU: forced OFF "
            "(renderer.multiGpu.enabled/autoEnable=false, maxGpuCount=1)."
        )
    else:
        print("[round2_sim_inference_eval_test] Worker renderer MGPU: unchanged (not forced off).")
    print(f"[round2_sim_inference_eval_test] Policy server: {args.policy_server_addr}")

    repo_root = Path(__file__).resolve().parents[1]
    timeout_sec = _worker_timeout(args)
    worker_payloads: list[dict[str, Any]] = []

    for worker_id, garment in enumerate(garments):
        safe = sanitize_name(garment)
        log_path = workers_dir / f"worker_{worker_id:03d}_{safe}.log"
        metrics_path = workers_dir / f"worker_{worker_id:03d}_{safe}.json"
        cmd = _worker_cmd(args, worker_id, garment, run_dir, record_root, worker_device)
        print(f"[round2_sim_inference_eval_test] Evaluating {worker_id + 1}/{len(garments)}: {garment}")
        return_code, timed_out, runtime_sec = _run_worker_process(
            cmd=cmd,
            repo_root=repo_root,
            log_path=log_path,
            timeout_sec=timeout_sec,
        )

        if metrics_path.exists():
            payload = load_json(metrics_path)
        else:
            payload = {
                "worker_id": worker_id,
                "garment_name": garment,
                "status": "failed",
                "metrics": [],
                "error": "worker metrics file missing",
            }
        payload["return_code"] = int(return_code)
        payload["timed_out"] = bool(timed_out)
        payload["runtime_sec"] = float(runtime_sec)
        payload["log_path"] = str(log_path)
        payload["gpu_id"] = int(worker_gpu_id)
        payload["worker_device"] = str(worker_device)
        if timed_out:
            payload["status"] = "failed"
            payload["error"] = f"timed out after {timeout_sec}s"
        worker_payloads.append(payload)

    dump_json(run_dir / "worker_index.json", {"workers": worker_payloads})
    summary = _merge_outputs(args, run_dir, worker_payloads)
    print("[round2_sim_inference_eval_test] Overall:")
    print(json.dumps(summary["overall"], indent=2))
    print(f"[round2_sim_inference_eval_test] Summary: {run_dir / 'summary.json'}")
    return 0 if not summary["failures"] else 1


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.mode == "worker":
        raise SystemExit(run_worker_mode(args))
    raise SystemExit(run_master(args))
