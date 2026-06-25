from __future__ import annotations

import os
import os.path as osp
import time
from collections import deque
from dataclasses import dataclass

import torch
from hydra import main
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

import demo as demo_module
from haptic.datasets.seq2clip import Seq2Clip
from nnutils import geom_utils, mesh_utils, model_utils
from nnutils.hand_utils import ManopthWrapper
from parallel.batching import (
    extract_temporal_strings,
    merge_loader_batches,
    slice_loader_batch,
    slice_prediction,
)


DEFAULT_BATCH_VIDEOS = 4
DEFAULT_LOADER_WORKERS = 10
DEFAULT_PREFETCH_FACTOR = 1
DEFAULT_DET_BATCH_FRAMES = 8


@dataclass
class SequenceRunner:
    seq: dict
    dataloader: DataLoader
    iterator: object
    depth0: torch.Tensor | int | float = 0
    clip_index: int = 0
    initialized_depth: bool = False
    total_clips: int = 0
    total_frames: int = 0
    started_at: float | None = None
    clip_span: int = 0


def worker_progress_position():
    return int(os.environ.get("MULTI_DEMO_WORKER_INDEX", "0"))


def worker_progress_desc(desc):
    worker_index = os.environ.get("MULTI_DEMO_WORKER_INDEX")
    gpu_id = os.environ.get("MULTI_DEMO_GPU_ID")
    if worker_index is None:
        return desc
    if gpu_id is None:
        return f"[w{worker_index}] {desc}"
    return f"[w{worker_index}|gpu{gpu_id}] {desc}"


def worker_log(message, progress=None):
    line = f"{worker_progress_desc('status')} {message}"
    if progress is None:
        print(line, flush=True)
    else:
        progress.write(line)


def short_seq_name(seq_name, max_len=48):
    if len(seq_name) <= max_len:
        return seq_name
    return "..." + seq_name[-(max_len - 3) :]


def estimate_processed_frames(runner, overlap):
    if runner.total_clips <= 0 or runner.clip_span <= 0:
        return 0
    if runner.clip_index <= 0:
        return 0
    stride = max(1, runner.clip_span - overlap)
    return min(
        runner.total_frames,
        runner.clip_span + max(0, runner.clip_index - 1) * stride,
    )


def format_runner_status(runner, overlap):
    seq_name = short_seq_name(runner.seq["seq"])
    clip_total = max(1, runner.total_clips)
    clip_done = min(runner.clip_index, clip_total)
    frame_done = estimate_processed_frames(runner, overlap)
    return f"{seq_name} c{clip_done}/{clip_total} f~{frame_done}/{runner.total_frames}"


def format_active_group_status(current_group, overlap, max_items=2):
    parts = [format_runner_status(runner, overlap) for runner, _ in current_group[:max_items]]
    if len(current_group) > max_items:
        parts.append(f"+{len(current_group) - max_items} more")
    return " | ".join(parts)


@main(config_path="../haptic/configs_hydra", config_name="demo", version_base=None)
def demo_parallel(cfg):
    timing = {
        "total_seconds": 0.0,
        "preprocess_total_seconds": 0.0,
        "decode_seconds": 0.0,
        "detection_seconds": 0.0,
        "detector_forward_seconds": 0.0,
        "keypoint_seconds": 0.0,
        "smoothing_seconds": 0.0,
        "haptic_inference_seconds": 0.0,
        "clip_load_seconds": 0.0,
        "model_forward_seconds": 0.0,
        "postprocess_seconds": 0.0,
        "export_seconds": 0.0,
        "frame_count": 0,
        "sequence_count": 0,
        "decoded_video_count": 0,
    }
    run_start = time.perf_counter()
    if not cfg.dry:
        infer_seq_parallel(cfg, timing=timing)
    if bool(OmegaConf.select(cfg, "run_vis", default=False)) and not cfg.dry:
        print("rendering visualizations...")
        demo_module.vis_seq(cfg)
    if cfg.export_pose:
        print("exporting camera-frame pose...")
        demo_module.export_camera_pose(cfg, timing=timing)
    timing["total_seconds"] = time.perf_counter() - run_start
    print_timing_summary(timing)


@torch.no_grad()
def infer_seq_parallel(cfg, timing=None):
    hand_wrapper = ManopthWrapper(cfg.paths.mano_dir).to(demo_module.device)
    model = demo_module.load_haptic_model(
        cfg.ckpt, demo_module.device, mano_dir=cfg.paths.mano_dir
    )
    preprocess_start = time.perf_counter()
    seq_list, _ = get_seq_list_parallel(cfg, timing=timing)
    preprocess_seconds = time.perf_counter() - preprocess_start
    if timing is not None:
        timing["preprocess_total_seconds"] += preprocess_seconds

    if cfg.num > 0:
        seq_list = seq_list[: cfg.num]

    overlap = 1 if model.cfg.MODEL.NUM_FRAMES > 1 else 0
    max_videos = int(
        OmegaConf.select(cfg, "parallel.batch_videos", default=DEFAULT_BATCH_VIDEOS)
    )
    loader_workers_cfg = OmegaConf.select(cfg, "parallel.loader_workers", default=None)
    num_workers = (
        int(loader_workers_cfg)
        if loader_workers_cfg is not None
        else choose_loader_workers(max_videos)
    )
    prefetch_factor = int(
        OmegaConf.select(
            cfg, "parallel.prefetch_factor", default=DEFAULT_PREFETCH_FACTOR
        )
    )
    pin_memory = bool(
        OmegaConf.select(cfg, "parallel.pin_memory", default=False)
    )
    persistent_workers = bool(
        OmegaConf.select(cfg, "parallel.persistent_workers", default=False)
    )
    status_interval_seconds = float(
        OmegaConf.select(cfg, "parallel.status_interval_seconds", default=30.0)
    )

    runners = deque(
        SequenceRunner(
            seq=seq,
            dataloader=build_seq_loader(
                model.cfg,
                seq,
                model.cfg.MODEL.NUM_FRAMES,
                overlap=overlap,
                box_mode=cfg.box_mode,
                load_depth=cfg.depth_mode == "zoe",
                rescale_factor=2,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
            ),
            iterator=None,
            total_frames=len(seq.get("imgname", [])),
            clip_span=model.cfg.MODEL.NUM_FRAMES,
        )
        for seq in seq_list
    )
    for runner in runners:
        runner.total_clips = len(runner.dataloader)

    total_sequences = len(runners)
    progress = tqdm(
        total=total_sequences,
        desc=worker_progress_desc("seq"),
        position=worker_progress_position(),
        leave=True,
    )
    inference_start = time.perf_counter()
    last_status_at = inference_start
    worker_log(
        (
            f"starting inference: sequences={total_sequences}, "
            f"batch_videos={max_videos}, loader_workers={num_workers}"
        ),
        progress=progress,
    )
    while runners:
        current_group = []
        rounds = min(max_videos, len(runners))
        clip_load_start = time.perf_counter()
        for _ in range(rounds):
            runner = runners.popleft()
            if runner.iterator is None:
                runner.iterator = iter(runner.dataloader)
                runner.started_at = time.perf_counter()
                worker_log(
                    (
                        f"start seq {runner.seq['seq']} "
                        f"(clips={runner.total_clips}, frames={runner.total_frames})"
                    ),
                    progress=progress,
                )
            try:
                batch = next(runner.iterator)
            except StopIteration:
                progress.update(1)
                elapsed = (
                    time.perf_counter() - runner.started_at
                    if runner.started_at is not None
                    else 0.0
                )
                worker_log(
                    (
                        f"done seq {runner.seq['seq']} "
                        f"(clips={runner.total_clips}, frames={runner.total_frames}, "
                        f"elapsed={format_seconds(elapsed)})"
                    ),
                    progress=progress,
                )
                continue

            current_group.append((runner, batch))
            runners.append(runner)

        if not current_group:
            continue
        if timing is not None:
            timing["clip_load_seconds"] += time.perf_counter() - clip_load_start
        progress.set_postfix_str(format_active_group_status(current_group, overlap))

        merged_batch = merge_loader_batches([batch for _, batch in current_group])
        total_samples = len(current_group)
        frames_per_clip = int(merged_batch["img"].shape[1])
        merged_batch = model_utils.to_cuda(merged_batch, demo_module.device)
        model_forward_start = time.perf_counter()
        prediction = model(merged_batch)
        if timing is not None:
            timing["model_forward_seconds"] += time.perf_counter() - model_forward_start

        postprocess_start = time.perf_counter()
        for sample_idx, (runner, _) in enumerate(current_group):
            sample_batch = slice_loader_batch(merged_batch, sample_idx)
            sample_prediction = slice_prediction(
                prediction, sample_idx, total_samples, frames_per_clip
            )

            if not runner.initialized_depth:
                runner.depth0 = demo_module.get_depth_by_weak2full(
                    sample_prediction["pred_cam"][0:1],
                    sample_batch["intr"][0, 0:1],
                    sample_batch["img_size"][0, 0:1],
                    sample_batch["box_center"][0, 0:1],
                    sample_batch["box_size"][0, 0:1],
                )
                runner.initialized_depth = True

            runner.depth0, sample_prediction["pred_depth"] = demo_module.integrate_depth(
                runner.depth0, sample_prediction
            )

            c_hands_pred, c_joints_pred, cam_full = demo_module.cvt2camera_space(
                sample_prediction, sample_batch, hand_wrapper, cfg.depth_mode
            )
            cTw = sample_batch["cTw"][0]
            wTc = geom_utils.inverse_rt_v2(cTw)
            w_hands_pred = mesh_utils.apply_transform(c_hands_pred, wTc)
            w_joints_pred = mesh_utils.apply_transform(c_joints_pred, wTc)

            t0 = 0 if runner.clip_index == 0 else overlap
            name_list = [osp.basename(name) for name in extract_temporal_strings(sample_batch["name"], 0)]
            img_file_list = extract_temporal_strings(sample_batch["img_file"], 0)

            to_save = {
                "right": sample_batch["right"],
                "intr": sample_batch["intr"][0],
                "img_file": img_file_list,
                "img_size": sample_batch["img_size"][0],
                "wHands": w_hands_pred.verts_padded(),
                "wJoints": w_joints_pred,
                "cHands": c_hands_pred.verts_padded(),
                "cJoints": c_joints_pred,
                "cam_full": cam_full,
                "hand_pose": sample_prediction["pred_mano_params"]["hand_pose"],
                "global_orient": sample_prediction["pred_mano_params"]["global_orient"],
                "betas": sample_prediction["pred_mano_params"]["betas"],
            }
            demo_module.save_as_frames(
                to_save,
                name_list,
                t0,
                osp.join(cfg.exp_dir, cfg.eval_folder, runner.seq["seq"]),
            )
            if bool(cfg.save_crop) or bool(cfg.fig_crop):
                c_hands_crop = demo_module.get_cHands_crop(sample_prediction, hand_wrapper)
                cameras_crop = demo_module.get_camera_crop(sample_prediction, sample_batch)
                to_save_crop = {
                    "cHands_crop": c_hands_crop.verts_padded(),
                    "focal_crop": cameras_crop.focal_length,
                    "img_crop": sample_batch["img"][0],
                    "right": sample_batch["right"],
                }
                demo_module.save_as_frames(
                    to_save_crop,
                    name_list,
                    t0,
                    osp.join(cfg.exp_dir, cfg.eval_folder + "_crop", runner.seq["seq"]),
                )
            runner.clip_index += 1
        if timing is not None:
            timing["postprocess_seconds"] += time.perf_counter() - postprocess_start

        now = time.perf_counter()
        if now - last_status_at >= status_interval_seconds:
            elapsed = now - inference_start
            seq_done = int(progress.n)
            worker_log(
                (
                    f"heartbeat: done={seq_done}/{total_sequences} "
                    f"elapsed={format_seconds(elapsed)} "
                    f"active={format_active_group_status(current_group, overlap)}"
                ),
                progress=progress,
            )
            last_status_at = now

    progress.close()
    if timing is not None:
        timing["haptic_inference_seconds"] += time.perf_counter() - inference_start


def build_seq_loader(
    model_cfg,
    seq,
    num_frames,
    overlap=1,
    pad=True,
    down=1,
    box_mode="box_size_vary",
    load_image=True,
    load_depth=False,
    rescale_factor=2,
    num_workers=DEFAULT_LOADER_WORKERS,
    prefetch_factor=DEFAULT_PREFETCH_FACTOR,
    pin_memory=False,
    persistent_workers=False,
):
    dataset = Seq2Clip(
        model_cfg,
        seq,
        num_frames,
        overlap,
        pad,
        down,
        box_mode,
        rescale_factor=rescale_factor,
        load_image=load_image,
        load_depth=load_depth,
    )
    loader_kwargs = {
        "batch_size": 1,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
        loader_kwargs["persistent_workers"] = persistent_workers
    return DataLoader(dataset, **loader_kwargs)


def choose_loader_workers(max_videos):
    target_total_workers = DEFAULT_LOADER_WORKERS
    return max(2, (target_total_workers + max_videos - 1) // max_videos)


def get_seq_list_parallel(cfg, timing=None):
    if cfg.data.name == "custom":
        from parallel.det_utils_parallel import get_last_parse_timing, parse_det_seq_parallel

        seq_list = parse_det_seq_parallel(
            cfg.data,
            cfg,
            skip=bool(OmegaConf.select(cfg, "parallel.reuse_det_cache", default=True)),
            det_batch_frames=int(
                OmegaConf.select(
                    cfg, "parallel.det_batch_frames", default=DEFAULT_DET_BATCH_FRAMES
                )
            ),
            max_sequences=cfg.num if cfg.num > 0 else None,
        )
        if timing is not None:
            parse_timing = get_last_parse_timing()
            timing["decode_seconds"] += parse_timing.get("decode_seconds", 0.0)
            timing["detection_seconds"] += parse_timing.get("detection_seconds", 0.0)
            timing["detector_forward_seconds"] += parse_timing.get(
                "detector_forward_seconds", 0.0
            )
            timing["keypoint_seconds"] += parse_timing.get("keypoint_seconds", 0.0)
            timing["smoothing_seconds"] += parse_timing.get("smoothing_seconds", 0.0)
            timing["frame_count"] += parse_timing.get("frame_count", 0)
            timing["sequence_count"] += parse_timing.get("sequence_count", 0)
            timing["decoded_video_count"] += parse_timing.get(
                "decoded_video_count", 0
            )
        return seq_list, ""
    return demo_module.get_seq_list(cfg)


def format_seconds(seconds):
    minutes, secs = divmod(float(seconds), 60.0)
    if minutes >= 1:
        return f"{int(minutes)}m {secs:04.1f}s"
    return f"{secs:.1f}s"


def print_timing_summary(timing):
    print("\nTiming summary:")
    print(f"  Total run: {format_seconds(timing['total_seconds'])}")
    if timing["preprocess_total_seconds"] > 0:
        print(
            f"  Preprocess total (decode + detection + smoothing): "
            f"{format_seconds(timing['preprocess_total_seconds'])}"
        )
    if timing["decode_seconds"] > 0:
        print(
            f"  Decode videos to frames: {format_seconds(timing['decode_seconds'])} "
            f"across {timing['decoded_video_count']} video(s)"
        )
    if timing["detection_seconds"] > 0:
        print(
            f"  Detection / keypoints: {format_seconds(timing['detection_seconds'])} "
            f"for {timing['frame_count']} frame(s)"
        )
    if timing["detector_forward_seconds"] > 0:
        print(
            f"  Detectron2 forward only: "
            f"{format_seconds(timing['detector_forward_seconds'])}"
        )
    if timing["keypoint_seconds"] > 0:
        print(f"  ViTPose keypoints only: {format_seconds(timing['keypoint_seconds'])}")
    if timing["smoothing_seconds"] > 0:
        print(f"  Box smoothing: {format_seconds(timing['smoothing_seconds'])}")
    if timing["haptic_inference_seconds"] > 0:
        print(f"  HAPTIC inference: {format_seconds(timing['haptic_inference_seconds'])}")
    if timing["clip_load_seconds"] > 0:
        print(f"  Clip loading: {format_seconds(timing['clip_load_seconds'])}")
    if timing["model_forward_seconds"] > 0:
        print(f"  HAPTIC model forward only: {format_seconds(timing['model_forward_seconds'])}")
    if timing["postprocess_seconds"] > 0:
        print(f"  Postprocess + save: {format_seconds(timing['postprocess_seconds'])}")
    if timing["export_seconds"] > 0:
        print(f"  Export: {format_seconds(timing['export_seconds'])}")


if __name__ == "__main__":
    demo_parallel()
