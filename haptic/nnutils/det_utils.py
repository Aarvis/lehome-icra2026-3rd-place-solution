import os
import os.path as osp
import pickle
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from hydra import main
from tqdm import tqdm
from vitpose_model import ViTPoseModel

LIGHT_BLUE=(0.65098039,  0.74117647,  0.85882353)

device = "cuda:0"
kpt2d_th = 0.5
det_th = 0.1 # 0.5
roi_th = 0.25 # 0.25
VIDEO_PATTERNS = ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.avi", "*.AVI", "*.webm", "*.WEBM")
IMAGE_PATTERNS = ("*.jpg", "*.png")

LAST_PARSE_TIMING = {
    "parse_total_seconds": 0.0,
    "decode_seconds": 0.0,
    "detection_seconds": 0.0,
    "smoothing_seconds": 0.0,
    "frame_count": 0,
    "sequence_count": 0,
    "decoded_video_count": 0,
}

def load_detector():
    # Load detector
    import haptic
    from detectron2.config import LazyConfig
    from haptic.utils.utils_detectron2 import DefaultPredictor_Lazy
    cfg_path = Path(haptic.__file__).parent/'configs'/'cascade_mask_rcnn_vitdet_h_75ep.py'
    detectron2_cfg = LazyConfig.load(str(cfg_path))
    detectron2_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
    for i in range(3):
        detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = roi_th
    detector = DefaultPredictor_Lazy(detectron2_cfg)

    # keypoint detector
    cpm = ViTPoseModel(device)
    return detector, cpm


def get_last_parse_timing():
    return dict(LAST_PARSE_TIMING)


def choose_decode_workers(requested=None):
    if requested is not None:
        return max(1, int(requested))
    cpu_count = os.cpu_count() or 1
    return max(1, min(8, cpu_count))


def has_glob_pattern(path_value):
    return any(token in str(path_value) for token in ("*", "?", "["))


def list_frame_paths(frame_dir):
    frame_dir = Path(frame_dir)
    return sorted(
        [img for pattern in IMAGE_PATTERNS for img in frame_dir.glob(pattern)]
    )


def list_video_paths(path_obj, recursive=False):
    path_obj = Path(path_obj)
    matcher = path_obj.rglob if recursive else path_obj.glob
    return sorted(
        [video for pattern in VIDEO_PATTERNS for video in matcher(pattern)]
    )


def discover_frame_dirs(root_dir, recursive=True):
    root_dir = Path(root_dir)
    if not root_dir.is_dir():
        return []
    candidate_dirs = {img.parent for pattern in IMAGE_PATTERNS for img in root_dir.rglob(pattern)}
    if list_frame_paths(root_dir):
        candidate_dirs.add(root_dir)
    results = sorted(candidate_dirs)
    if not recursive:
        results = [path for path in results if path.parent == root_dir or path == root_dir]
    return results


def resolve_sequence_entry(base_dir, entry):
    entry_path = Path(str(entry))
    if entry_path.is_absolute():
        return entry_path.resolve()
    return (Path(base_dir) / entry_path).resolve()


def discover_sequence_entries(data_cfg, max_sequences=None):
    recursive = bool(getattr(data_cfg, "recursive", True))
    if data_cfg.video_list is not None:
        with open(data_cfg.video_list, "r", encoding="utf-8") as f:
            entries = yaml.load(f, Loader=yaml.FullLoader) or []
        seq_paths = [resolve_sequence_entry(data_cfg.video_dir, entry) for entry in entries]
    else:
        video_dir = str(data_cfg.video_dir)
        root_path = Path(video_dir)
        if has_glob_pattern(video_dir):
            seq_paths = [Path(path).resolve() for path in glob(video_dir, recursive=recursive)]
        elif root_path.is_file():
            seq_paths = [root_path.resolve()]
        elif root_path.is_dir():
            seq_paths = list_video_paths(root_path, recursive=recursive)
            if not seq_paths:
                seq_paths = discover_frame_dirs(root_path, recursive=recursive)
        else:
            seq_paths = [Path(path).resolve() for path in glob(video_dir, recursive=recursive)]

    seq_paths = [Path(path) for path in seq_paths]
    if max_sequences is not None:
        seq_paths = seq_paths[:max_sequences]
    return seq_paths


def build_sequence_inputs(data_cfg, exp_dir, max_sequences=None):
    seq_paths = discover_sequence_entries(data_cfg, max_sequences=max_sequences)
    base_dir = Path(str(data_cfg.video_dir)).resolve()
    decoded_root = Path(exp_dir) / "decoded_inputs"
    sequence_inputs = []

    for seq_path in seq_paths:
        try:
            rel_path = seq_path.relative_to(base_dir)
        except ValueError:
            rel_path = Path(seq_path.name)

        if seq_path.is_file():
            seq_rel = Path(seq_path.stem) if rel_path == Path(".") else rel_path.with_suffix("")
            frame_dir = decoded_root / seq_rel
            source_dir = seq_path.parent
        else:
            seq_rel = rel_path
            frame_dir = seq_path
            source_dir = seq_path.parent

        sequence_inputs.append(
            {
                "input_path": str(seq_path),
                "source_dir": str(source_dir),
                "frame_dir": str(frame_dir),
                "det_dir": str(Path(frame_dir) / "det"),
                "det_pkl_file": str(Path(frame_dir) / "det.pkl"),
                "img_dir": str(Path(frame_dir).parent),
                "img_rel_dir": Path(frame_dir).name,
                "seq_name": str(seq_rel),
            }
        )

    return sequence_inputs


def decode_video_to_frames(video_path, frame_dir):
    video_path = Path(video_path)
    frame_dir = Path(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    decode_start = time.perf_counter()

    if ffmpeg_bin is not None:
        output_pattern = str(frame_dir / "%05d.jpg")
        command = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            output_pattern,
        ]
        subprocess.run(command, check=True)
    else:
        cap = cv2.VideoCapture(str(video_path))
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            img_path = frame_dir / f"{frame_count:05d}.jpg"
            cv2.imwrite(str(img_path), frame)
            frame_count += 1
        cap.release()

    img_paths = list_frame_paths(frame_dir)
    return img_paths, time.perf_counter() - decode_start


def ensure_sequence_frames(seq_meta):
    img_paths = list_frame_paths(seq_meta["frame_dir"])
    stats = {
        "decode_seconds": 0.0,
        "decoded_video": False,
    }
    if img_paths:
        return seq_meta, img_paths, stats

    seq_path = Path(seq_meta["input_path"])
    if seq_path.is_file():
        print(f"decoding video to *.jpg: {seq_path}")
        img_paths, decode_seconds = decode_video_to_frames(seq_path, seq_meta["frame_dir"])
        stats["decode_seconds"] = decode_seconds
        stats["decoded_video"] = True
        print(f"decoded {len(img_paths)} images from {seq_path} to {seq_meta['frame_dir']}")
        return seq_meta, img_paths, stats

    video_paths = list_video_paths(seq_path, recursive=False)
    if not video_paths:
        return seq_meta, [], stats

    print(f"decoding video to *.jpg: {video_paths[0]}")
    img_paths, decode_seconds = decode_video_to_frames(video_paths[0], seq_meta["frame_dir"])
    stats["decode_seconds"] = decode_seconds
    stats["decoded_video"] = True
    print(f"decoded {len(img_paths)} images from {video_paths[0]} to {seq_meta['frame_dir']}")
    return seq_meta, img_paths, stats


def prepare_sequence_inputs(seq_list, decode_workers=1, desc="decode"):
    if decode_workers <= 1:
        prepared = []
        for seq_meta in tqdm(seq_list, desc=desc):
            prepared.append(ensure_sequence_frames(seq_meta))
        return prepared

    prepared = []
    with ThreadPoolExecutor(max_workers=decode_workers) as executor:
        futures = [executor.submit(ensure_sequence_frames, seq_meta) for seq_meta in seq_list]
        progress = tqdm(total=len(futures), desc=desc)
        for future in as_completed(futures):
            prepared.append(future.result())
            progress.update(1)
        progress.close()

    prepared.sort(key=lambda item: item[0]["seq_name"])
    return prepared


def load_all_imgs(seq_path, frame_dir, out_folder):
    os.makedirs(out_folder, exist_ok=True)
    frame_dir = Path(frame_dir)
    seq_path = Path(seq_path)
    img_paths = list_frame_paths(frame_dir)
    stats = {
        "decode_seconds": 0.0,
        "decoded_video": False,
    }
    if len(img_paths) == 0:
        # try decode mp4 first
        print('decoding video to *.jpg')
        if seq_path.is_file():
            video_paths = [seq_path]
        else:
            video_paths = list_video_paths(seq_path, recursive=False)

        if not len(video_paths):
            print(f"video files not found in {seq_path}")
            return [], [], stats
        mp4_path = str(video_paths[0])
        os.makedirs(frame_dir, exist_ok=True)
        # use opencv to decode video
        decode_start = time.perf_counter()
        cap = cv2.VideoCapture(mp4_path)
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            img_path = os.path.join(frame_dir, f'{frame_count:05d}.jpg')
            cv2.imwrite(img_path, frame)
            frame_count += 1            
        cap.release()
        img_paths = list_frame_paths(frame_dir)
        stats["decode_seconds"] = time.perf_counter() - decode_start
        stats["decoded_video"] = True
        print(f"decoded {len(img_paths)} images from {mp4_path} to {frame_dir}")


    pkl_paths = []
    for img_path in img_paths:
        img_fn, _ = os.path.splitext(os.path.basename(img_path))
        pkl_file = os.path.join(out_folder, f'{img_fn}.pkl')
        pkl_paths.append(pkl_file)
    return img_paths, pkl_paths, stats


def parse_det_seq(data_cfg, cfg, t0=0, skip=True):
    parse_start = time.perf_counter()
    timing = {
        "parse_total_seconds": 0.0,
        "decode_seconds": 0.0,
        "detection_seconds": 0.0,
        "smoothing_seconds": 0.0,
        "frame_count": 0,
        "sequence_count": 0,
        "decoded_video_count": 0,
    }
    # TODO: lazy
    detector, cpm = None, None
    seq_list = build_sequence_inputs(data_cfg, cfg.exp_dir)
    decode_workers = choose_decode_workers(
        getattr(getattr(cfg, "parallel", {}), "decode_workers", None)
    )
    prepared_sequences = prepare_sequence_inputs(
        seq_list, decode_workers=decode_workers, desc="decode"
    )

    # list all seq
    parsed_data = []
    for seq_meta, img_paths, load_stats in tqdm(prepared_sequences, desc='seq'):
        seq_dir = seq_meta["input_path"]
        pkl_paths = [
            os.path.join(seq_meta["det_dir"], f"{Path(img_path).stem}.pkl")
            for img_path in img_paths
        ]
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
        if skip and os.path.exists(pkl_vid_file):
            with open(pkl_vid_file, 'rb') as f:
                parsed_data.extend(pickle.load(f))
                continue
        # iterate all images and fire detection. 
        # Iterate over all images in folder
        if detector is None:
            # lazy load
            detector, cpm = load_detector()

        bboxes = defaultdict(list)
        is_right = defaultdict(list)
        all_k2d = defaultdict(list)
        valid_list = defaultdict(list)

        detection_start = time.perf_counter()
        for img_path, pkl_file in tqdm(zip(img_paths, pkl_paths), total=len(img_paths), desc=f'img for {seq_dir}'):
            img_cv2 = cv2.imread(str(img_path))
            img_fn, _ = os.path.splitext(os.path.basename(img_path))
            
            # Detect humans in image
            det_out = detector(img_cv2)
            img = img_cv2.copy()[:, :, ::-1]

            det_instances = det_out['instances'] # this only detects people
            valid_idx = (det_instances.pred_classes==0) & (det_instances.scores > det_th)
            pred_bboxes=det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
            pred_scores=det_instances.scores[valid_idx].cpu().numpy()

            # Detect human keypoints for each person
            # multiple hands event
            vitposes_out = cpm.predict_pose(
                img,
                [np.concatenate([pred_bboxes, pred_scores[:, None]], axis=1)],
            )
            if len(vitposes_out) == 0:
                for side in ['left', 'right']:
                    bboxes[side].append([0,0,0,0])
                    is_right[side].append(0)
                    all_k2d[side].append(np.zeros((21,3)))
                    valid_list[side].append(0)

            # Use hands based on hand keypoint detections
            # TODO: jsut support one person
            for vitposes in vitposes_out[:1]:  
                left_hand_keyp = vitposes['keypoints'][-42:-21]
                right_hand_keyp = vitposes['keypoints'][-21:]

                # Rejecting not confident detections
                keyp = left_hand_keyp
                valid = keyp[:,2] > kpt2d_th
                if sum(valid) > 3:
                    bbox = [keyp[valid,0].min(), keyp[valid,1].min(), keyp[valid,0].max(), keyp[valid,1].max()]
                    bboxes['left'].append(bbox)
                    is_right['left'].append(0)
                    all_k2d['left'].append(keyp)
                    valid_list['left'].append(1)
                else:
                    bboxes['left'].append([0,0,0,0])
                    is_right['left'].append(0)
                    all_k2d['left'].append(np.zeros((21,3)))
                    valid_list['left'].append(0)

                keyp = right_hand_keyp
                valid = keyp[:,2] > kpt2d_th
                if sum(valid) > 3:
                    bbox = [keyp[valid,0].min(), keyp[valid,1].min(), keyp[valid,0].max(), keyp[valid,1].max()]
                    bboxes['right'].append(bbox)    
                    is_right['right'].append(1)
                    all_k2d['right'].append(keyp)
                    valid_list['right'].append(1)
                else:
                    bboxes['right'].append([0,0,0,0])
                    is_right['right'].append(1)
                    all_k2d['right'].append(np.zeros((21,3)))
                    valid_list['right'].append(0)
        timing["detection_seconds"] += time.perf_counter() - detection_start
            
        # > 0.9 frame is valid
        all_hand_info = []
        for side in ['left', 'right']:
            valid_list[side] = np.array(valid_list[side])
            print(f"valid {valid_list[side].shape}, {valid_list[side].mean()}")
            if valid_list[side].mean() < 0.5:
                print(f"Skipping {side} {seq_dir} due to low valid frames")
                continue
        
            T = len(bboxes[side])
            # convert output to our data
            seq_info = defaultdict(list)
            seq_info['hand_pose'] = np.zeros([T, 45])  # null 
            seq_info['hand_tsl'] = np.zeros([T, 3])  # null 
            seq_info['cTw'] = np.tile(np.eye(4)[None], [T, 1, 1]) # null 
            seq_info['is_right'] = np.array(is_right[side]) # (T,)
            H, W = img_cv2.shape[:2]
            focal = (W**2 + H**2)**0.5
            intr = np.array([[focal, 0, W/2], [0, focal, H/2], [0, 0, 1]])

            x1, y1, x2, y2 = np.split(np.array(bboxes[side]), [1, 2, 3], -1)
            c_x = (x1 + x2) / 2
            c_y = (y1 + y2) / 2
            w = x2 - x1
            h = y2 - y1
            scale = np.concatenate([w, h], axis=1)  # (T, 2)
            scale = scale / 100 * 1.5  # empirically the same size of other datasets

            seq_info['focal'] = np.tile(intr, [T, 1, 1])[:, None]
            seq_info['center'] = np.concatenate([c_x, c_y], axis=1)
            seq_info['scale'] = scale
                        
            seq_info['img_dir'] = seq_meta["img_dir"]
            seq_info['imgname'] = [
                osp.join(seq_meta["img_rel_dir"], osp.basename(p)) for p in img_paths
            ]
            seq_info['valid'] = np.array(valid_list[side])
            seq_info['seq'] = seq_meta["seq_name"] + f"_{side}"
            # do infill
            smoothing_start = time.perf_counter()
            infill_seq_info(seq_info)
            smooth_bbox(seq_info)
            timing["smoothing_seconds"] += time.perf_counter() - smoothing_start
            all_hand_info.append(seq_info)

        # save to pkl
        with open(pkl_vid_file, 'wb') as f:
            pickle.dump(all_hand_info, f)
        parsed_data.extend(all_hand_info)

    timing["parse_total_seconds"] = time.perf_counter() - parse_start
    LAST_PARSE_TIMING.update(timing)
    return parsed_data


@torch.enable_grad()
def smooth_bbox(seq_info,device = 'cuda:0', T=1000, w=0.05, w_c=0.02, w_s=10):
    # SGD scale and center
    
    center = torch.FloatTensor(seq_info['center']).to(device)
    scale = torch.FloatTensor(seq_info['scale']).to(device)
    dcenter = nn.Parameter(torch.zeros_like(center))
    dscale = nn.Parameter(torch.zeros_like(scale))
    optimizer = torch.optim.AdamW([dcenter, dscale], lr=1e-3)

    for t in range(T):
        cur_center = center + dcenter
        cur_scale = scale + dscale

        # acceleration
        center_diff = cur_center[1:] - cur_center[:-1]
        scale_diff = cur_scale[1:] - cur_scale[:-1]
        center_acc = center_diff[1:] - center_diff[:-1]
        scale_acc = scale_diff[1:] - scale_diff[:-1]  # (T-2, 2)
        # print(scale_diff.shape, scale_acc, cur_scale)

        loss_acc = w_c * center_acc.norm() + w_s * scale_acc.norm()
        # loss_vel = w * (w_c * center_diff.norm() + w_s * scale_diff.norm())
        loss_reg = w * (w_c * dcenter.norm() + w_s * dscale.norm())
        loss = loss_acc + loss_reg 
        if t % 10 == 0:
            print(f"smoothing box t={t}, loss={loss.item()}, loss_acc={loss_acc.item()}, loss_reg={loss_reg.item()}, center_acc={center_acc.norm().item()}, scale_acc={scale_acc.norm().item()}")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    seq_info['center'] = (center + dcenter).cpu().detach().numpy()
    seq_info['scale'] = (scale + dscale).cpu().detach().numpy()
        
    return seq_info



def infill_seq_info(seq_info):
    # interpolate frames
    T = len(seq_info['is_right'])
    # use NN nearest neighbor to fill 
    for key in ['center', 'scale']:
        for i in range(1, T):
            if seq_info['valid'][i]:
                continue
            seq_info[key][i] = seq_info[key][i-1]
        for i in range(T-2, -1, -1):
            if seq_info['valid'][i]:
                continue
            seq_info[key][i] = seq_info[key][i+1]
    
    # valid: non-continuous valid [0, 0, 1, 1, 0, 0, 1, 0, 1] 
    # if 0, find the nearerst left valid frame and nearest right valid frame, do linear interpolateion 
    # use two passes to find the left and value indices, then do linear interpolation
    valid = seq_info['valid']
    left = np.zeros_like(valid)
    right = np.zeros_like(valid) + T - 1
    for i in range(1, T):
        left[i] = left[i-1] if not valid[i] else i
    for i in range(T-2, -1, -1):
        right[i] = right[i+1] if not valid[i] else i    
    for key in ['center', 'scale']:
        # use two passes to find the left and value indices, then do linear interpolation
        for i in range(T):
            if valid[i]:
                continue
            l, r = left[i], right[i]
            print(f"filling {key} {i} with {l} {r}")
            seq_info[key][i] = (seq_info[key][l] * (r-i) + seq_info[key][r] * (i-l)) / (r-l)
    
    return seq_info
