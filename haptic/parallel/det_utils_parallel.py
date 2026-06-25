from __future__ import annotations

import os
import os.path as osp
import pickle
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm
from vitpose_model import ViTPoseModel

from nnutils.det_utils import (
    build_sequence_inputs,
    choose_decode_workers,
    det_th,
    infill_seq_info,
    kpt2d_th,
    prepare_sequence_inputs,
    roi_th,
    smooth_bbox,
)
from parallel.detectron_batch import BatchedPredictorLazy


device = "cuda:0"

LAST_PARSE_TIMING = {
    "parse_total_seconds": 0.0,
    "decode_seconds": 0.0,
    "detection_seconds": 0.0,
    "detector_forward_seconds": 0.0,
    "keypoint_seconds": 0.0,
    "smoothing_seconds": 0.0,
    "frame_count": 0,
    "sequence_count": 0,
    "decoded_video_count": 0,
}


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


def load_detector_parallel():
    import haptic
    from detectron2.config import LazyConfig

    cfg_path = (
        Path(haptic.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"
    )
    detectron2_cfg = LazyConfig.load(str(cfg_path))
    detectron2_cfg.train.init_checkpoint = (
        "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/"
        "cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
    )
    for i in range(3):
        detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = roi_th
    detector = BatchedPredictorLazy(detectron2_cfg)
    cpm = ViTPoseModel(device)
    return detector, cpm


def get_last_parse_timing():
    return dict(LAST_PARSE_TIMING)


def chunked(items, chunk_size):
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]

def parse_det_seq_parallel(
    data_cfg,
    cfg,
    skip=True,
    det_batch_frames=8,
    max_sequences=None,
):
    parse_start = time.perf_counter()
    timing = {
        "parse_total_seconds": 0.0,
        "decode_seconds": 0.0,
        "detection_seconds": 0.0,
        "detector_forward_seconds": 0.0,
        "keypoint_seconds": 0.0,
        "smoothing_seconds": 0.0,
        "frame_count": 0,
        "sequence_count": 0,
        "decoded_video_count": 0,
    }

    seq_list = build_sequence_inputs(data_cfg, cfg.exp_dir, max_sequences=max_sequences)
    decode_workers = choose_decode_workers(
        OmegaConf.select(cfg, "parallel.decode_workers", default=None)
    )
    prepared_sequences = prepare_sequence_inputs(
        seq_list,
        decode_workers=decode_workers,
        desc=worker_progress_desc("decode"),
    )
    parsed_data = []
    pending_sequences = []

    for seq_meta, img_paths, load_stats in tqdm(
        prepared_sequences,
        desc=worker_progress_desc("seq"),
        position=worker_progress_position(),
        leave=True,
    ):
        seq_dir = seq_meta["input_path"]
        timing["decode_seconds"] += load_stats["decode_seconds"]
        timing["decoded_video_count"] += int(load_stats["decoded_video"])
        timing["frame_count"] += len(img_paths)
        timing["sequence_count"] += 1

        if len(img_paths) == 0:
            raise FileNotFoundError(
                f"No decoded frames or supported video file found in '{seq_dir}'. "
                "Expected *.jpg/*.png frames or a video such as *.mp4, *.mov, *.avi, or *.webm."
            )

        pkl_vid_file = seq_meta["det_pkl_file"]
        if skip and osp.exists(pkl_vid_file):
            with open(pkl_vid_file, "rb") as f:
                parsed_data.extend(pickle.load(f))
            continue

        pending_sequences.append(
            {
                "seq_input": seq_meta,
                "seq_dir": seq_dir,
                "img_paths": img_paths,
                "pkl_vid_file": pkl_vid_file,
                "bboxes": defaultdict(list),
                "is_right": defaultdict(list),
                "all_k2d": defaultdict(list),
                "valid_list": defaultdict(list),
            }
        )

    if pending_sequences:
        detector, cpm = load_detector_parallel()
        frame_tasks = []
        for seq_idx, seq_meta in enumerate(pending_sequences):
            for img_path in seq_meta["img_paths"]:
                frame_tasks.append((seq_idx, img_path))

        task_progress = tqdm(
            total=len(frame_tasks),
            desc=worker_progress_desc("detect"),
            unit="frame",
            position=worker_progress_position() + 1,
            leave=True,
        )
        detection_start = time.perf_counter()
        for batch in chunked(frame_tasks, det_batch_frames):
            batch_start = time.perf_counter()
            batch_images = []
            batch_rgbs = []
            for _, img_path in batch:
                img_cv2 = cv2.imread(str(img_path))
                batch_images.append(img_cv2)
                batch_rgbs.append(img_cv2[:, :, ::-1])

            detector_start = time.perf_counter()
            det_outs = detector(batch_images)
            timing["detector_forward_seconds"] += (
                time.perf_counter() - detector_start
            )

            for (seq_idx, _), img_cv2, img_rgb, det_out in zip(
                batch, batch_images, batch_rgbs, det_outs
            ):
                seq_meta = pending_sequences[seq_idx]
                det_instances = det_out["instances"]
                valid_idx = (det_instances.pred_classes == 0) & (
                    det_instances.scores > det_th
                )
                pred_bboxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
                pred_scores = det_instances.scores[valid_idx].cpu().numpy()

                pose_start = time.perf_counter()
                vitposes_out = cpm.predict_pose(
                    img_rgb,
                    [np.concatenate([pred_bboxes, pred_scores[:, None]], axis=1)],
                )
                timing["keypoint_seconds"] += time.perf_counter() - pose_start

                if len(vitposes_out) == 0:
                    for side in ["left", "right"]:
                        seq_meta["bboxes"][side].append([0, 0, 0, 0])
                        seq_meta["is_right"][side].append(0 if side == "left" else 1)
                        seq_meta["all_k2d"][side].append(np.zeros((21, 3)))
                        seq_meta["valid_list"][side].append(0)
                    continue

                vitposes = vitposes_out[0]
                left_hand_keyp = vitposes["keypoints"][-42:-21]
                right_hand_keyp = vitposes["keypoints"][-21:]

                for side, keyp, right_value in [
                    ("left", left_hand_keyp, 0),
                    ("right", right_hand_keyp, 1),
                ]:
                    valid = keyp[:, 2] > kpt2d_th
                    if sum(valid) > 3:
                        bbox = [
                            keyp[valid, 0].min(),
                            keyp[valid, 1].min(),
                            keyp[valid, 0].max(),
                            keyp[valid, 1].max(),
                        ]
                        seq_meta["bboxes"][side].append(bbox)
                        seq_meta["is_right"][side].append(right_value)
                        seq_meta["all_k2d"][side].append(keyp)
                        seq_meta["valid_list"][side].append(1)
                    else:
                        seq_meta["bboxes"][side].append([0, 0, 0, 0])
                        seq_meta["is_right"][side].append(right_value)
                        seq_meta["all_k2d"][side].append(np.zeros((21, 3)))
                        seq_meta["valid_list"][side].append(0)
            batch_seconds = time.perf_counter() - batch_start
            batch_size = len(batch)
            total_elapsed = time.perf_counter() - detection_start
            batch_fps = batch_size / batch_seconds if batch_seconds > 0 else 0.0
            avg_fps = task_progress.n / total_elapsed if total_elapsed > 0 else 0.0
            task_progress.update(batch_size)
            task_progress.set_postfix(
                batch=batch_size,
                batch_s=f"{batch_seconds:.1f}",
                batch_fps=f"{batch_fps:.2f}",
                avg_fps=f"{avg_fps:.2f}",
            )

        task_progress.close()
        timing["detection_seconds"] += time.perf_counter() - detection_start

    for seq_meta in pending_sequences:
        seq_dir = seq_meta["seq_dir"]
        img_paths = seq_meta["img_paths"]
        img_cv2 = cv2.imread(str(img_paths[0]))
        all_hand_info = []

        for side in ["left", "right"]:
            valid_array = np.array(seq_meta["valid_list"][side])
            print(f"valid {valid_array.shape}, {valid_array.mean()}")
            if valid_array.mean() < 0.5:
                print(f"Skipping {side} {seq_dir} due to low valid frames")
                continue

            T = len(seq_meta["bboxes"][side])
            seq_info = defaultdict(list)
            seq_info["hand_pose"] = np.zeros([T, 45])
            seq_info["hand_tsl"] = np.zeros([T, 3])
            seq_info["cTw"] = np.tile(np.eye(4)[None], [T, 1, 1])
            seq_info["is_right"] = np.array(seq_meta["is_right"][side])
            H, W = img_cv2.shape[:2]
            focal = (W**2 + H**2) ** 0.5
            intr = np.array([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]])

            x1, y1, x2, y2 = np.split(np.array(seq_meta["bboxes"][side]), [1, 2, 3], -1)
            c_x = (x1 + x2) / 2
            c_y = (y1 + y2) / 2
            w = x2 - x1
            h = y2 - y1
            scale = np.concatenate([w, h], axis=1)
            scale = scale / 100 * 1.5

            seq_info["focal"] = np.tile(intr, [T, 1, 1])[:, None]
            seq_info["center"] = np.concatenate([c_x, c_y], axis=1)
            seq_info["scale"] = scale
            seq_info["img_dir"] = seq_meta["seq_input"]["img_dir"]
            seq_info["imgname"] = [
                osp.join(seq_meta["seq_input"]["img_rel_dir"], osp.basename(p))
                for p in img_paths
            ]
            seq_info["valid"] = valid_array
            seq_info["seq"] = seq_meta["seq_input"]["seq_name"] + f"_{side}"

            smoothing_start = time.perf_counter()
            infill_seq_info(seq_info)
            smooth_bbox(seq_info)
            timing["smoothing_seconds"] += time.perf_counter() - smoothing_start
            all_hand_info.append(seq_info)

        with open(seq_meta["pkl_vid_file"], "wb") as f:
            pickle.dump(all_hand_info, f)
        parsed_data.extend(all_hand_info)

    timing["parse_total_seconds"] = time.perf_counter() - parse_start
    LAST_PARSE_TIMING.update(timing)
    return parsed_data
