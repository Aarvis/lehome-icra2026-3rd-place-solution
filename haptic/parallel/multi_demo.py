from __future__ import annotations

import os
import os.path as osp
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import torch
import yaml
from hydra import main
from omegaconf import OmegaConf

from nnutils.det_utils import discover_sequence_entries


CAMERA_POSE_DIRS = ("camera_pose", "camera_pose_plots")


def parse_visible_gpu_ids():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        gpu_ids = [token.strip() for token in visible.split(",") if token.strip()]
        return gpu_ids
    return [str(idx) for idx in range(torch.cuda.device_count())]


def load_video_entries(data_cfg):
    paths = discover_sequence_entries(data_cfg)
    root = Path(str(data_cfg.video_dir)).resolve()
    entries = []
    for path in paths:
        path_obj = Path(path).resolve()
        if root.is_dir():
            try:
                entries.append(str(path_obj.relative_to(root)))
                continue
            except ValueError:
                pass
        entries.append(str(path_obj))
    return entries


def estimate_entry_frames(video_dir, entry):
    entry_path = Path(str(entry))
    if not entry_path.is_absolute():
        entry_path = Path(video_dir) / entry_path

    if entry_path.is_file():
        cap = cv2.VideoCapture(str(entry_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        return frame_count if frame_count > 0 else 1

    seq_dir = entry_path
    frame_paths = []
    for pattern in ("*.jpg", "*.png"):
        frame_paths.extend(seq_dir.glob(pattern))
    if frame_paths:
        return len(frame_paths)

    for pattern in ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.avi", "*.AVI", "*.webm", "*.WEBM"):
        videos = sorted(seq_dir.glob(pattern))
        if not videos:
            continue
        cap = cv2.VideoCapture(str(videos[0]))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if frame_count > 0:
            return frame_count
    return 1


def shard_entries(entries, video_dir, shard_count):
    weighted_entries = [
        (entry, estimate_entry_frames(video_dir, entry)) for entry in entries
    ]
    weighted_entries.sort(key=lambda item: item[1], reverse=True)

    shards = [[] for _ in range(shard_count)]
    shard_loads = [0 for _ in range(shard_count)]
    for entry, frame_count in weighted_entries:
        shard_index = min(range(shard_count), key=lambda idx: shard_loads[idx])
        shards[shard_index].append(entry)
        shard_loads[shard_index] += frame_count
    return shards, shard_loads


def write_yaml_list(path, entries):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(entries, f, sort_keys=False)


def collect_output_files(output_dir):
    if not output_dir.is_dir():
        return []
    return sorted(path for path in output_dir.rglob("*") if path.is_file())


def merge_outputs(worker_exp_dirs, output_dir):
    output_path = Path(output_dir)
    if output_path.exists():
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    seen_names = set()
    for worker_exp_dir in worker_exp_dirs:
        for output_name in CAMERA_POSE_DIRS:
            worker_output_dir = Path(worker_exp_dir) / output_name
            if not worker_output_dir.is_dir():
                continue
            for src in collect_output_files(worker_output_dir):
                rel_path = src.relative_to(worker_output_dir)
                target = output_path / output_name / rel_path
                dedupe_key = str(Path(output_name) / rel_path)
                if dedupe_key in seen_names:
                    raise RuntimeError(
                        f"Duplicate output artifact '{dedupe_key}' while merging multi-GPU outputs."
                    )
                seen_names.add(dedupe_key)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)


def get_shared_output_dirs(cfg):
    json_root = OmegaConf.select(
        cfg,
        "camera_pose_json_dir",
        default=osp.join(cfg.exp_dir, "camera_pose"),
    )
    plot_root = OmegaConf.select(
        cfg,
        "camera_pose_plot_dir",
        default=osp.join(cfg.exp_dir, "camera_pose_plots"),
    )
    return str(json_root), str(plot_root)


def prepare_shared_output_dirs(cfg):
    json_root, plot_root = get_shared_output_dirs(cfg)
    for output_dir in (json_root, plot_root):
        output_path = Path(output_dir)
        if output_path.exists():
            shutil.rmtree(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
    return json_root, plot_root


def prepare_visual_output_dir(cfg):
    vis_root = Path(cfg.exp_dir) / f"{cfg.eval_folder}_vis"
    if vis_root.exists():
        shutil.rmtree(vis_root)
    vis_root.mkdir(parents=True, exist_ok=True)
    return vis_root


def merge_worker_visual_outputs(worker_exp_dirs, output_dir, eval_folder):
    output_path = Path(output_dir)
    vis_folder = f"{eval_folder}_vis"
    seen_names = set()
    for worker_exp_dir in worker_exp_dirs:
        worker_vis_dir = Path(worker_exp_dir) / vis_folder
        if not worker_vis_dir.is_dir():
            continue
        for src in collect_output_files(worker_vis_dir):
            rel_path = src.relative_to(worker_vis_dir)
            target = output_path / rel_path
            dedupe_key = str(rel_path)
            if dedupe_key in seen_names:
                raise RuntimeError(
                    f"Duplicate visualization artifact '{dedupe_key}' while merging multi-GPU outputs."
                )
            seen_names.add(dedupe_key)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)


def build_worker_command(cfg, shard_file, worker_expname, json_root, plot_root):
    return [
        sys.executable,
        "-m",
        "parallel.demo_parallel",
        "-m",
        f"expname={worker_expname}",
        f"ckpt={cfg.ckpt}",
        f"data.video_dir={cfg.data.video_dir}",
        f"data.video_list={shard_file}",
        f"box_mode={cfg.box_mode}",
        f"depth_mode={cfg.depth_mode}",
        f"dry={str(bool(cfg.dry)).lower()}",
        f"export_pose={str(bool(cfg.export_pose)).lower()}",
        f"save_crop={str(bool(cfg.save_crop)).lower()}",
        f"run_vis={str(bool(cfg.run_vis)).lower()}",
        f"fig_fig={str(bool(cfg.fig_fig)).lower()}",
        f"fig_gif={str(bool(cfg.fig_gif)).lower()}",
        f"fig_mp4={str(bool(OmegaConf.select(cfg, 'fig_mp4', default=True))).lower()}",
        f"fig_crop={str(bool(cfg.fig_crop)).lower()}",
        f"camera_pose_json_dir={json_root}",
        f"camera_pose_plot_dir={plot_root}",
        "camera_pose_clear_existing=false",
        f"+parallel.det_batch_frames={int(OmegaConf.select(cfg, 'parallel.det_batch_frames', default=8))}",
        f"+parallel.batch_videos={int(OmegaConf.select(cfg, 'parallel.batch_videos', default=2))}",
        f"+parallel.loader_workers={int(OmegaConf.select(cfg, 'parallel.loader_workers', default=2))}",
        f"+parallel.prefetch_factor={int(OmegaConf.select(cfg, 'parallel.prefetch_factor', default=1))}",
        f"+parallel.pin_memory={str(bool(OmegaConf.select(cfg, 'parallel.pin_memory', default=False))).lower()}",
        f"+parallel.persistent_workers={str(bool(OmegaConf.select(cfg, 'parallel.persistent_workers', default=False))).lower()}",
        f"+parallel.reuse_det_cache={str(bool(OmegaConf.select(cfg, 'parallel.reuse_det_cache', default=False))).lower()}",
    ]


def stream_process_output(process, log_handle):
    while True:
        chunk = process.stdout.read(4096)
        if not chunk:
            break
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        log_handle.write(chunk)
        log_handle.flush()


@main(config_path="../haptic/configs_hydra", config_name="demo", version_base=None)
def multi_demo(cfg):
    gpu_ids = parse_visible_gpu_ids()
    if not gpu_ids:
        raise RuntimeError("No visible GPUs found for multi_demo.")

    entries = load_video_entries(cfg.data)
    if cfg.num > 0:
        entries = entries[: cfg.num]
    if not entries:
        raise RuntimeError("No videos found for multi_demo.")

    shard_count = min(len(gpu_ids), len(entries))
    gpu_ids = gpu_ids[:shard_count]
    shards, shard_loads = shard_entries(entries, cfg.data.video_dir, shard_count)

    final_output_dir = OmegaConf.select(
        cfg,
        "multi.output_dir",
        default=osp.join(cfg.exp_dir, "multi_demo"),
    )
    keep_worker_outputs = bool(
        OmegaConf.select(cfg, "multi.keep_worker_outputs", default=False)
    )
    launcher_dir = Path(final_output_dir).parent / ".multi_demo_tmp"
    json_root, plot_root = prepare_shared_output_dirs(cfg)
    vis_root = prepare_visual_output_dir(cfg) if bool(cfg.run_vis) else None
    if launcher_dir.exists():
        shutil.rmtree(launcher_dir)
    launcher_dir.mkdir(parents=True, exist_ok=True)

    print("Launching multi_demo")
    print(f"  Visible GPUs: {gpu_ids}")
    print(f"  Total videos: {len(entries)}")
    print(f"  Final output: {final_output_dir}")
    print(f"  JSON output: {json_root}")
    print(f"  Plot output: {plot_root}")
    if vis_root is not None:
        print(f"  Visual output: {vis_root}")
    for idx, (gpu_id, shard, frame_load) in enumerate(zip(gpu_ids, shards, shard_loads)):
        print(f"  Worker {idx}: gpu={gpu_id}, videos={len(shard)}, est_frames={frame_load}")

    worker_processes = []
    worker_exp_dirs = []
    worker_logs = []
    success = False
    try:
        for idx, (gpu_id, shard) in enumerate(zip(gpu_ids, shards)):
            if not shard:
                continue
            shard_file = launcher_dir / f"videos_gpu{idx:02d}.yaml"
            write_yaml_list(shard_file, shard)

            worker_expname = f"{cfg.expname}__gpu{idx:02d}"
            worker_exp_dir = Path("output") / worker_expname
            worker_exp_dirs.append(worker_exp_dir)

            log_file = launcher_dir / f"gpu{idx:02d}.log"
            worker_logs.append(log_file)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            env["MULTI_DEMO_WORKER_INDEX"] = str(idx)
            env["MULTI_DEMO_GPU_ID"] = str(gpu_id)
            env["PYTHONUNBUFFERED"] = "1"
            command = build_worker_command(
                cfg, str(shard_file), worker_expname, json_root, plot_root
            )

            print(f"  Starting worker {idx} on GPU {gpu_id}, log={log_file}")
            log_handle = open(log_file, "wb")
            process = subprocess.Popen(
                command,
                cwd=os.getcwd(),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=False,
                bufsize=0,
            )
            reader = threading.Thread(
                target=stream_process_output,
                args=(process, log_handle),
                daemon=True,
            )
            reader.start()
            worker_processes.append((idx, process, log_handle, reader))

        failures = []
        for idx, process, log_handle, reader in worker_processes:
            return_code = process.wait()
            reader.join(timeout=5)
            log_handle.close()
            if return_code != 0:
                failures.append((idx, return_code))

        if failures:
            raise RuntimeError(
                "multi_demo worker failure(s): "
                + ", ".join(f"worker {idx} exit {code}" for idx, code in failures)
            )

        print(f"Shared JSON outputs available in: {json_root}")
        print(f"Shared plot outputs available in: {plot_root}")
        if vis_root is not None:
            merge_worker_visual_outputs(worker_exp_dirs, vis_root, cfg.eval_folder)
            print(f"Shared visual outputs available in: {vis_root}")
        success = True

    finally:
        for _, process, log_handle, reader in worker_processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
            reader.join(timeout=5)
            if not log_handle.closed:
                log_handle.close()

        if success and not keep_worker_outputs:
            for worker_exp_dir in worker_exp_dirs:
                if worker_exp_dir.exists():
                    shutil.rmtree(worker_exp_dir)

        if success and launcher_dir.exists():
            shutil.rmtree(launcher_dir)


if __name__ == "__main__":
    multi_demo()
