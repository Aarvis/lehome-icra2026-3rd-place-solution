
import imageio
import json
import os
import os.path as osp
import pickle
import shutil
import time
from collections import defaultdict
from glob import glob
from pathlib import Path

import matplotlib
import torch
from haptic.datasets.seq2clip import split_to_list_dl
from hydra import main
from omegaconf import OmegaConf
from pytorch3d.renderer.cameras import PerspectiveCameras
from pytorch3d.structures import Meshes
from pytorch3d.transforms.rotation_conversions import (
    matrix_to_axis_angle,
    matrix_to_euler_angles,
    matrix_to_quaternion,
)
from tqdm import tqdm

import haptic.models.haptic as haptic_module
from haptic.utils.renderer import (
    cam_crop_to_full_w_depth,
    cam_crop_to_full_w_pp,
)
from nnutils import geom_utils, image_utils, mesh_utils, model_utils
from nnutils.hand_utils import ManopthWrapper
from nnutils.visualizer import (
    draw_world,
    Visualizer,
    vis_in_cam,
    vis_in_world,
    vis_quad,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = "cuda:0"
MIRROR_X = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float32))


def load_haptic_model(ckpt_path, device, mano_dir=None, load_weight=True):
    cfg_path = ckpt_path.split("/checkpoints")[0] + "/config.yaml"
    cfg = OmegaConf.load(cfg_path)

    if "PRETRAINED_WEIGHTS" in cfg.MODEL.BACKBONE:
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
    if mano_dir is not None:
        cfg.MANO.MODEL_PATH = mano_dir
    class_ = getattr(haptic_module, cfg.MODEL.get("TARGET", "HAPTIC"))
    # Demo / inference paths do not use the training visualizers, so avoid
    # initializing pyrender/EGL in headless environments.
    model = class_(cfg, init_renderer=False)
    if load_weight:
        model.load_state_dict(torch.load(ckpt_path)["state_dict"], strict=False)
    model = model.to(device)
    model.eval()
    return model


@main(config_path="haptic/configs_hydra", config_name="demo", version_base=None)
def demo(cfg):
    timing = {
        "total_seconds": 0.0,
        "preprocess_total_seconds": 0.0,
        "decode_seconds": 0.0,
        "detection_seconds": 0.0,
        "smoothing_seconds": 0.0,
        "haptic_inference_seconds": 0.0,
        "export_seconds": 0.0,
        "frame_count": 0,
        "sequence_count": 0,
        "decoded_video_count": 0,
    }
    run_start = time.perf_counter()
    if not cfg.dry:
        infer_seq(cfg, timing=timing)
    if bool(OmegaConf.select(cfg, "run_vis", default=False)) and not cfg.dry:
        print("rendering visualizations...")
        vis_seq(cfg)
    if cfg.export_pose:
        print("exporting camera-frame pose...")
        export_camera_pose(cfg, timing=timing)
    timing["total_seconds"] = time.perf_counter() - run_start
    print_timing_summary(timing)


@torch.no_grad()
def infer_seq(cfg, timing=None):
    hand_wrapper = ManopthWrapper(cfg.paths.mano_dir).to(device)
    model = load_haptic_model(cfg.ckpt, device, mano_dir=cfg.paths.mano_dir)
    preprocess_start = time.perf_counter()
    seq_list, _ = get_seq_list(cfg)
    preprocess_seconds = time.perf_counter() - preprocess_start
    if timing is not None:
        timing["preprocess_total_seconds"] += preprocess_seconds
        if cfg.data.name == "custom":
            from nnutils.det_utils import get_last_parse_timing

            parse_timing = get_last_parse_timing()
            timing["decode_seconds"] += parse_timing.get("decode_seconds", 0.0)
            timing["detection_seconds"] += parse_timing.get("detection_seconds", 0.0)
            timing["smoothing_seconds"] += parse_timing.get("smoothing_seconds", 0.0)
            timing["frame_count"] += parse_timing.get("frame_count", 0)
            timing["sequence_count"] += parse_timing.get("sequence_count", 0)
            timing["decoded_video_count"] += parse_timing.get("decoded_video_count", 0)

    overlap = 1 if model.cfg.MODEL.NUM_FRAMES > 1 else 0

    depth0 = 0
    rescale_factor = 2
    inference_start = time.perf_counter()
    for s, seq in enumerate(tqdm(seq_list, desc="seq")):
        seq_dl = split_to_list_dl(
            model.cfg,
            seq,
            model.cfg.MODEL.NUM_FRAMES,
            overlap,
            box_mode=cfg.box_mode,
            load_depth=cfg.depth_mode == "zoe",
            rescale_factor=rescale_factor,
        )
        if cfg.num > 0 and s >= cfg.num:
            break
        for b, bs in enumerate(tqdm(seq_dl, desc="within seq")):
            bs = model_utils.to_cuda(bs, device)
            pred = model(bs)

            if b == 0:
                depth0 = get_depth_by_weak2full(
                    pred["pred_cam"][0:1],
                    bs["intr"][0, 0:1],
                    bs["img_size"][0, 0:1],
                    bs["box_center"][0, 0:1],
                    bs["box_size"][0, 0:1],
                )

            depth0, pred["pred_depth"] = integrate_depth(depth0, pred)

            cHands_pred, cJoints_pred, cam_full = cvt2camera_space(
                pred, bs, hand_wrapper, cfg.depth_mode
            )
            # cTw (world2camera) is identity, it could also come from camera estimation (MegaSAM) / on-device SLAM
            cTw = bs["cTw"][0]
            wTc = geom_utils.inverse_rt_v2(cTw)
            wHands_pred = mesh_utils.apply_transform(cHands_pred, wTc)
            wJoints_pred = mesh_utils.apply_transform(cJoints_pred, wTc)

            t0 = 0 if b == 0 else overlap

            # save
            to_save = {
                "right": bs["right"],
                "intr": bs["intr"][0],
                "img_file": [e[0] for e in bs["img_file"]],
                "img_size": bs["img_size"][0],
                "wHands": wHands_pred.verts_padded(),
                "wJoints": wJoints_pred,
                "cHands": cHands_pred.verts_padded(),
                "cJoints": cJoints_pred,
                "cam_full": cam_full,
                "hand_pose": pred["pred_mano_params"]["hand_pose"],
                "global_orient": pred["pred_mano_params"]["global_orient"],
                "betas": pred["pred_mano_params"]["betas"],
            }
            save_as_frames(
                to_save,
                [osp.basename(e[0]) for e in bs["name"]],
                t0,
                osp.join(cfg.exp_dir, cfg.eval_folder, seq["seq"]),
            )

            if bool(cfg.save_crop) or bool(cfg.fig_crop):
                cHands_crop = get_cHands_crop(pred, hand_wrapper)
                cameras_crop = get_camera_crop(pred, bs)
                to_save_crop = {
                    "cHands_crop": cHands_crop.verts_padded(),
                    "focal_crop": cameras_crop.focal_length,
                    "img_crop": bs["img"][0],
                    "right": bs["right"],
                }
                save_as_frames(
                    to_save_crop,
                    [osp.basename(e[0]) for e in bs["name"]],
                    t0,
                    osp.join(cfg.exp_dir, cfg.eval_folder + "_crop", seq["seq"]),
                )
    if timing is not None:
        timing["haptic_inference_seconds"] += time.perf_counter() - inference_start

@torch.no_grad()
def vis_seq(cfg):
    wrapper = ManopthWrapper(cfg.paths.mano_dir).to(device)
    print("todo")

    # wrapper = ManopthWrapper(cfg.mano_dir).to(device)
    vis = Visualizer()
    seq_list, _ = get_seq_list(cfg)
    for s, seq in enumerate(tqdm(seq_list, desc="seq")):
        if cfg.num > 0 and s >= cfg.num:
            break

        vis_dir = osp.join(
            cfg.exp_dir, cfg.eval_folder + "_vis", f"{seq['seq']}", "{0}"
        )

        query_pattern = osp.join(seq["seq"], "*.pkl")
        pred_dir = osp.join(cfg.exp_dir, cfg.eval_folder)

        pred_list = sorted(glob(osp.join(pred_dir, query_pattern)))
        print(osp.join(pred_dir, query_pattern))

        if cfg.eval_T < 0:
            cfg.eval_T = 100000000
        img_size_fix = None

        jts_pred_list = []
        hand_pred_list = []
        intr_list = []
        img_size_list = []
        img_file_list = []

        crop_list = defaultdict(list)
        for pp in range(0, len(pred_list)):
            p = pred_list[pp]

            with open(p, "rb") as f:
                pred = pickle.load(f)
            right = pred.get("right", [True])[0]
            flip = not right

            jts_pred_list.append(pred["cJoints"])
            hand_pred_list.append(pred["cHands"])

            intr_list.append(pred["intr"].cpu())

            # for homogenous on wham
            if pred["img_size"].shape[0] == 0:
                pred["img_size"] = img_size_fix
            elif pred["img_size"].ndim >= 2 and pred["img_size"].shape[1] > 2:
                pred["img_size"] = img_size_fix = pred["img_size"][:, :2]

            pred["img_size"] = pred["img_size"].reshape(1, 2).cpu()
            img_size_list.append(pred["img_size"])
            img_file_list.append(osp.join(seq["img_dir"], pred["img_file"][0]))

            if cfg.fig_crop:
                rel_pred_file = osp.relpath(p, pred_dir)
                crop_file = osp.join(
                    cfg.exp_dir, cfg.eval_folder + "_crop", rel_pred_file
                )
                if not osp.exists(crop_file):
                    print(f"skip missing crop render data: {crop_file}")
                    continue
                with open(crop_file, "rb") as f:
                    crop = pickle.load(f)
                crop_list["cHands_crop"].append(crop["cHands_crop"])
                crop_list["focal_crop"].append(crop["focal_crop"])
                crop_list["img_crop"].append(crop["img_crop"])
                crop_list["right"].append(crop["right"])

        jts_pred = torch.cat(jts_pred_list, 0)
        hand_pred = torch.cat(hand_pred_list, 0)
        intr = torch.cat(intr_list, 0)
        img_size = torch.cat(img_size_list, 0)
        for k, v in crop_list.items():
            if v:
                crop_list[k] = torch.cat(v, 0)
        if cfg.fig_crop and "cHands_crop" in crop_list and len(crop_list["cHands_crop"]) > 0:
            tt = len(crop_list["cHands_crop"])
            cHands_crop = Meshes(
                crop_list["cHands_crop"].to(device),
                faces=wrapper.hand_faces.repeat(tt, 1, 1),
            ).to(device)
            cHands_crop.textures = mesh_utils.pad_texture(cHands_crop, "blue")
            img_crop = crop_list["img_crop"]
            cameras = PerspectiveCameras(focal_length=crop_list["focal_crop"]).to(
                device
            )
            vis_quad(
                cHands_crop,
                img_crop,
                cameras,
                vis_dir.format("crop"),
                crop_list["right"],
                write_mp4=bool(OmegaConf.select(cfg, "fig_mp4", default=True)),
                write_gif=bool(cfg.fig_gif),
            )

        max_img_size = img_size.max(0)[0]
        down = (max_img_size.max() / 512).ceil().int().item()
        if down > 1:
            img_size = img_size // down
            intr[..., :2, :] /= down

        W, H = img_size.split([1, 1], -1)
        W, H = W.squeeze(-1), H.squeeze(-1)
        cameras = Visualizer.get_cameras(intr, H, W)

        h_pred = hand_pred - jts_pred[0:1, 0:1]
        h_jts_pred = jts_pred - jts_pred[0:1, 0:1]

        if bool(OmegaConf.select(cfg, "vis_trail", default=True)):
            print(f"render trail: {seq['seq']}", flush=True)
            video_np = draw_world(pred_list, wrapper)
            if cfg.fig_gif:
                save_file = osp.join(vis_dir.format('trail') + '.gif')
                imageio.mimwrite(save_file, video_np, fps=10, loop=0)
            if bool(OmegaConf.select(cfg, "fig_mp4", default=True)):
                image_utils.write_video(list(video_np), vis_dir.format('trail'), fps=10)

        if bool(OmegaConf.select(cfg, "vis_world", default=True)):
            print(f"render world: {seq['seq']}", flush=True)
            vis_in_world(
                None,
                h_pred,
                wrapper,
                vis_dir.format("side1"),
                cfg=cfg,
                root=h_jts_pred[..., 0:1, :],
                az=60,
                el=0,
                flip=flip,
            )
        if bool(OmegaConf.select(cfg, "vis_cam", default=True)):
            print(f"render camera overlay: {seq['seq']}", flush=True)
            vis_in_cam(
                None,
                hand_pred,
                cameras,
                img_size,
                img_file_list,
                wrapper,
                vis_dir.format('cam'),
                cfg=cfg,
                flip=flip,
                root=jts_pred[..., 0:1, :],
            )


def export_camera_pose(cfg, timing=None):
    export_start = time.perf_counter()
    pred_root = osp.join(cfg.exp_dir, cfg.eval_folder)
    json_root = get_camera_pose_json_dir(cfg)
    plot_root = get_camera_pose_plot_dir(cfg)
    clear_existing = bool(
        OmegaConf.select(cfg, "camera_pose_clear_existing", default=True)
    )
    for output_dir in {json_root, plot_root}:
        if clear_existing and osp.isdir(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir, exist_ok=True)

    video_frames = defaultdict(lambda: defaultdict(dict))
    for pred_file in sorted(Path(pred_root).rglob("*.pkl")):
        seq_name = osp.relpath(pred_file.parent, pred_root)
        if seq_name.endswith("_left"):
            video_name = seq_name[:-5]
            side = "left"
        elif seq_name.endswith("_right"):
            video_name = seq_name[:-6]
            side = "right"
        else:
            continue
        frame_name = pred_file.stem
        with open(pred_file, "rb") as f:
            pred = pickle.load(f)
        video_frames[video_name][frame_name][side] = extract_camera_pose(pred, side)

    for video_name, frame_dict in sorted(video_frames.items()):
        frames = []
        for frame_name in sorted(frame_dict.keys()):
            frame_data = frame_dict[frame_name]
            frames.append(
                {
                    "frame": frame_name,
                    "left": frame_data.get("left"),
                    "right": frame_data.get("right"),
                }
            )

        for side in ("left", "right"):
            make_quaternions_continuous(frames, side)

        video_path = Path(video_name)
        episode_file = osp.join(
            json_root,
            str(video_path.parent),
            f"episode_{video_path.name}.json",
        )
        os.makedirs(osp.dirname(episode_file), exist_ok=True)
        with open(episode_file, "w", encoding="utf-8") as f:
            json.dump(build_episode_export(video_name, frames), f, indent=2)

        plot_dir = osp.join(plot_root, str(video_path.parent))
        plot_camera_pose(
            frames,
            osp.join(plot_dir, f"{video_path.name}_wrist_translation_cam.png"),
            field="wrist_translation_cam",
            ylabel="meters",
            titles=["x", "y", "z"],
        )
        plot_camera_pose(
            frames,
            osp.join(plot_dir, f"{video_path.name}_wrist_orientation_cam_quat_wxyz.png"),
            field="global_orient_cam_quat_wxyz",
            ylabel="quaternion",
            titles=["qw", "qx", "qy", "qz"],
        )

    cleanup_demo_outputs(cfg)
    if timing is not None:
        timing["export_seconds"] += time.perf_counter() - export_start


def extract_camera_pose(pred, side):
    wrist = pred["cJoints"][0, 0].detach().cpu()
    mano_root = pred["cam_full"][0].detach().cpu()
    orient = pred["global_orient"][0, 0].detach().cpu()
    if side == "left":
        mirror = MIRROR_X.to(dtype=orient.dtype)
        orient = mirror @ orient @ mirror

    axis_angle = matrix_to_axis_angle(orient.unsqueeze(0))[0]
    euler_deg = matrix_to_euler_angles(orient.unsqueeze(0), "XYZ")[0] * (180.0 / torch.pi)
    quat_wxyz = matrix_to_quaternion(orient.unsqueeze(0))[0]

    return {
        "image_file": pred["img_file"][0],
        "wrist_translation_cam": wrist.tolist(),
        "mano_root_translation_cam": mano_root.tolist(),
        "global_orient_cam_matrix": orient.tolist(),
        "global_orient_cam_axis_angle": axis_angle.tolist(),
        "global_orient_cam_euler_xyz_deg": euler_deg.tolist(),
        "global_orient_cam_quat_wxyz": quat_wxyz.tolist(),
    }


def build_episode_export(video_name, frames):
    frames = [
        {
            "frame": frame["frame"],
            "left": None if frame.get("left") is None else dict(frame["left"]),
            "right": None if frame.get("right") is None else dict(frame["right"]),
        }
        for frame in frames
    ]
    episode = []
    for fallback_index, frame in enumerate(frames):
        frame_name = frame["frame"]
        try:
            frame_index = int(frame_name)
        except ValueError:
            frame_index = fallback_index

        state = build_episode_state(frame)
        next_frame = frames[min(fallback_index + 1, len(frames) - 1)]
        action = build_episode_state(next_frame)
        episode.append(
            {
                "garment_name": video_name,
                "garment_type": video_name,
                "dataset_name": video_name,
                "dataset_part": "chunk-000__file-000",
                "data_source_file": f"{video_name}.json",
                "prompt": "fold the garment on the table",
                "observation.state": state,
                "action": action,
                "timestamp": frame_index / 30.0,
                "index": frame_index,
                "episode_index": 0,
                "frame_index": frame_index,
                "task_index": 0,
                "observation.image.top_rgb": None,
                "observation.image.right_rgb": None,
                "observation.image.left_rgb": None,
                "weight": None,
            }
        )
    return episode


def get_camera_pose_json_dir(cfg):
    return OmegaConf.select(
        cfg,
        "camera_pose_json_dir",
        default=osp.join(cfg.exp_dir, "camera_pose"),
    )


def get_camera_pose_plot_dir(cfg):
    return OmegaConf.select(
        cfg,
        "camera_pose_plot_dir",
        default=osp.join(cfg.exp_dir, "camera_pose_plots"),
    )


def make_quaternions_continuous(frames, side):
    prev_quat = None
    for frame in frames:
        side_data = frame.get(side)
        if side_data is None:
            continue
        quat = torch.tensor(side_data["global_orient_cam_quat_wxyz"], dtype=torch.float32)
        if prev_quat is not None and torch.dot(prev_quat, quat).item() < 0:
            quat = -quat
        side_data["global_orient_cam_quat_wxyz"] = quat.tolist()
        prev_quat = quat


def build_episode_state(frame):
    left = build_side_state(frame.get("left"))
    right = build_side_state(frame.get("right"))
    return left + right


def build_side_state(side_data):
    if side_data is None:
        return [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]

    wrist = side_data["wrist_translation_cam"]
    quat = side_data["global_orient_cam_quat_wxyz"]
    return [
        float(wrist[0]),
        float(wrist[1]),
        float(wrist[2]),
        float(quat[0]),
        float(quat[1]),
        float(quat[2]),
        float(quat[3]),
        0.0,
    ]


def cleanup_demo_outputs(cfg):
    for folder in (
        osp.join(cfg.exp_dir, cfg.eval_folder),
        osp.join(cfg.exp_dir, cfg.eval_folder + "_crop"),
    ):
        if osp.isdir(folder):
            shutil.rmtree(folder)


def plot_camera_pose(frames, save_file, field, ylabel, titles):
    xs = list(range(len(frames)))
    fig, axes = plt.subplots(len(titles), 1, figsize=(12, 2.6 * len(titles)), sharex=True)
    if len(titles) == 1:
        axes = [axes]

    for dim, title in enumerate(titles):
        for side, color in [("left", "tab:blue"), ("right", "tab:orange")]:
            ys = []
            for frame in frames:
                data = frame.get(side)
                if data is None:
                    ys.append(float("nan"))
                else:
                    ys.append(data[field][dim])
            axes[dim].plot(xs, ys, label=side, color=color, linewidth=1.5)
        axes[dim].set_ylabel(f"{title}\n{ylabel}")
        axes[dim].grid(True, alpha=0.3)

    axes[0].legend()
    axes[-1].set_xlabel("frame index")
    fig.tight_layout()
    os.makedirs(osp.dirname(save_file), exist_ok=True)
    fig.savefig(save_file, dpi=150)
    plt.close(fig)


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
    if timing["smoothing_seconds"] > 0:
        print(f"  Box smoothing: {format_seconds(timing['smoothing_seconds'])}")
    if timing["haptic_inference_seconds"] > 0:
        print(f"  HAPTIC inference: {format_seconds(timing['haptic_inference_seconds'])}")
    if timing["export_seconds"] > 0:
        print(f"  Export: {format_seconds(timing['export_seconds'])}")


def get_seq_list(cfg):
    if cfg.data.name == "custom":
        from nnutils.det_utils import parse_det_seq

        seq_list = parse_det_seq(cfg.data, cfg)
        gt_dir = ""
    else:
        raise NotImplementedError(
            "Public release supports `data=custom` for video or frame-folder inference."
        )

    return seq_list, gt_dir


def save_as_frames(data, name_list, t0, save_dir):
    data = model_utils.to_cuda(data, "cpu")
    for t in range(t0, len(name_list)):
        d = {k: v[t : t + 1] for k, v in data.items()}
        save_file = osp.join(save_dir, f"{name_list[t]}.pkl")
        os.makedirs(osp.dirname(save_file), exist_ok=True)
        with open(save_file, "wb") as f:
            pickle.dump(d, f)


def get_depth_by_weak2full(pred_cam, intr, img_size, box_center, box_size):
    """
    :param pred_cam: (B, 3)
    :param intr: (N, 4, 4? )
    :param img_size: (N, 2) in WH!! (Not HW!!!)
    :param box_center: _description_
    :param box_size: _description_
    :returns: (N, )
    """
    W, H = img_size[..., 0], img_size[..., 1]
    cam_full = cam_crop_to_full_w_pp(pred_cam, intr, H, W, box_center, box_size)
    return cam_full[..., 2]  # z


def integrate_depth(depth0, pred):
    offset = pred["pred_depth"][0:1]
    pred["pred_depth"] = pred["pred_depth"] - offset + depth0
    depth0 = pred["pred_depth"][-1:]  # (BT=1, )
    return depth0, pred["pred_depth"]


def cvt2camera_space(result_list, bs, wrapper, depth_mode="pred"):
    pHand_pred, pJoint_pred = wrapper(
        None,
        geom_utils.matrix_to_axis_angle(
            result_list["pred_mano_params"]["hand_pose"]
        ).reshape(-1, 45),
        geom_utils.matrix_to_axis_angle(
            result_list["pred_mano_params"]["global_orient"]
        ).reshape(-1, 3),
        th_betas=result_list["pred_mano_params"]["betas"],
    )
    W, H = bs["img_size"][0].split([1, 1], -1)
    W, H = W.squeeze(-1), H.squeeze(-1)

    box_center = bs["box_center"][0].clone()
    flip = not bs["right"][0]
    if flip:
        box_center[..., 0] = W - box_center[..., 0]
    if depth_mode == "pred":
        cam_full = cam_crop_to_full_w_depth(
            result_list["pred_cam"],
            bs["intr"][0],
            H,
            W,
            box_center,
            bs["box_size"][0],
            result_list["pred_depth"].squeeze(1),
        )

    elif depth_mode == "weak2full":
        cam_full = cam_crop_to_full_w_pp(
            result_list["pred_cam"],
            bs["intr"][0],
            H,
            W,
            box_center,
            bs["box_size"][0],
        )
    else:
        raise NotImplementedError(f"depth_mode {depth_mode} not implemented")

    cTp = geom_utils.axis_angle_t_to_matrix(torch.zeros_like(cam_full), cam_full)
    cHand_pred = mesh_utils.apply_transform(pHand_pred, cTp)
    cJoint_pred = mesh_utils.apply_transform(pJoint_pred, cTp)

    if flip:
        verts = cHand_pred.verts_padded()
        verts[..., 0] = -verts[..., 0]
        faces = cHand_pred.faces_padded()
        faces = torch.flip(faces, [-1])
        cHand_pred = Meshes(verts, faces)
        cJoint_pred[..., 0] = -cJoint_pred[..., 0]
    return cHand_pred, cJoint_pred, cam_full


def get_camera_crop(out, batch):
    size = batch["img"].shape[-1]
    focal_length = out["focal_length"]
    focal_length = focal_length / size * 2
    cameras = PerspectiveCameras(focal_length, device=device)
    return cameras


def get_cHands_crop(out, hand_wrapper):
    tsl = out["pred_cam_t"]
    cTp = geom_utils.axis_angle_t_to_matrix(torch.zeros_like(tsl), tsl)
    pHands = Meshes(
        out["pred_vertices"], hand_wrapper.hand_faces.repeat(len(tsl), 1, 1)
    ).to(device)
    pHands.textures = mesh_utils.pad_texture(pHands, "blue")
    cHands = mesh_utils.apply_transform(pHands, cTp)
    return cHands


if __name__ == "__main__":
    demo()
