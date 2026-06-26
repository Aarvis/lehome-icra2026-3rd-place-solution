# HaPTIC for LeHome

This repository contains the HaPTIC-based hand-trajectory estimation code used in the LeHome production pipeline to extract camera-frame wrist trajectories from monocular garment-folding videos. In the [implementation report](https://aarvis.github.io/lehome2026/), these trajectories are part of the data-unification step that converts human demonstrations into the same end-effector pose convention used by the downstream policy stack.

This release focuses on the perception component only:

- training the HaPTIC model
- running single-video inference
- running higher-throughput parallel inference
- exporting LeHome-style episode JSON files and camera-pose plots

This repository does not contain the OpenPI policy stack, critic reranking code, or future-latent policy code. Those are companion components described in the [implementation report](https://aarvis.github.io/lehome2026/) and maintained separately.

## Competition Release Links

- Parent repository overview: [LeHome Challenge ICRA 2026 release](../README.md)
- Implementation report: [Future-Conditioned Co-Training for Robotic Garment Folding](https://aarvis.github.io/lehome2026/)
- Hugging Face datasets and model weights: [LeHome 2026 3rd place release collection](https://huggingface.co/collections/aarvis/dum-e-lehome2026-3rd-place-datasets-and-weights)
- Contact: [aakashjarvis1@gmail.com](mailto:aakashjarvis1@gmail.com)

## Relation to the Implementation Report

The [implementation report](https://aarvis.github.io/lehome2026/) describes this repository as the hand-trajectory extraction stage of the broader LeHome pipeline. In that pipeline, this repository is used to:

1. estimate left and right hand pose trajectories from monocular videos
2. export per-frame camera-frame wrist translation and orientation
3. convert those trajectories into the 16D dual-arm pose convention used by downstream LeHome policy training

If you only need the perception stage that turns videos into hand/wrist trajectories, this repository is the relevant release artifact.

## What Is Included

- source code for training and inference
- Hydra/YACS configs used by the released codepaths
- scripts for environment setup and training-data download
- documentation for expected input and output formats

## What Is Not Included

- raw datasets
- MANO licensed assets
- pretrained checkpoints
- private development notes
- checkpoints, logs, caches, object-store credentials, or local machine paths
- the companion OpenPI policy-serving repository

## Repository Layout

```text
.
|-- haptic/
|   |-- configs/                     # YACS dataset definitions
|   |-- configs_hydra/               # Hydra entrypoint configs
|   |-- datasets/                    # training dataset loaders
|   |-- models/                      # HaPTIC model components
|   `-- utils/                       # rendering, geometry, logging, helpers
|-- nnutils/                         # detection, geometry, visualization helpers
|-- parallel/                        # higher-throughput inference entrypoints
|-- scripts/
|   |-- install.sh                   # environment setup
|   |-- dl_training_data.sh          # published label/data download helper
|   |-- dl_model.sh                  # generic checkpoint extraction helper
|   `-- one_click.sh                 # install + optional checkpoint setup
|-- assets/
|   `-- examples/                    # placeholders only; no demo videos are bundled
|-- docs/
|   `-- episode_export_format.md     # exported JSON schema notes
|-- demo.py                          # single-process inference/export entrypoint
|-- train.py                         # training entrypoint
`-- vitpose_model.py                 # ViTPose wrapper used during detection
```

## Installation

Base installation is close to the original HaPTIC/OpenPI-era workflow, but this repo is a standalone perception release.

```bash
conda create -n haptic python=3.10 -y
conda activate haptic
bash scripts/install.sh
```

The installer will:

- install PyTorch, PyTorch3D, Detectron2, and Python dependencies
- clone `third-party/ViTPose`
- install ViTPose in editable mode

### Required External Assets

1. MANO assets

Download the MANO files from the official MANO site and place them under:

```text
assets/
  mano/
    MANO_RIGHT.pkl
    MANO_LEFT.pkl
    MANO_UV_right.obj
    MANO_UV_left.obj
    ...
```

2. Training-time extras

Some training configs expect additional HaMeR-era assets such as:

- `_DATA/data/mano_mean_params.npz`
- `_DATA/hamer_ckpts/checkpoints/hamer.ckpt` if you want to warm start from a HaMeR checkpoint
- `hamer_training_data/vitpose_backbone.pth`

These files are not distributed in this release. See `scripts/dl_training_data.sh` and the config notes below.

3. Pretrained HaPTIC checkpoint for inference

No pretrained checkpoint is bundled here. If you already have a release archive or checkpoint directory, you can extract it with:

```bash
HAPTIC_RELEASE_ARCHIVE=/path/to/release.tar.gz bash scripts/dl_model.sh
```

or

```bash
HAPTIC_RELEASE_URL=https://example.com/release.tar.gz bash scripts/dl_model.sh
```

## Dataset Preparation

### Inference Input Format

The inference code accepts either:

- a directory tree of videos such as `.mp4`, `.mov`, `.avi`, `.webm`
- a directory tree of pre-extracted image frames such as `.jpg` or `.png`

Recommended layout:

```text
data/videos/
  garment_run_001.mp4
  garment_run_002.mp4
  nested/
    garment_run_003.mp4
```

or

```text
data/frames/
  garment_run_001/
    00000.jpg
    00001.jpg
    ...
```

If you want to enumerate specific inputs instead of scanning recursively, copy `assets/examples/video_list.example.yaml` and point `data.video_list` to your YAML file.

### Training Data

`scripts/dl_training_data.sh` downloads the published label bundles and single-image training tarballs referenced by the original HaPTIC release.

```bash
bash scripts/dl_training_data.sh
```

You must still download the raw RGB image trees for the supported datasets yourself and then edit `haptic/configs/datasets_tar.yaml` so each `img_dir` points to your local copy.

The released training config currently assumes these families:

- ARCTIC ego/exo
- DexYCB
- HO3D
- H2O
- InterHand2.6M
- the single-image HaMeR training tarballs

### Expected Export Format

`demo.py` writes LeHome-style episode exports under:

```text
output/<expname>/camera_pose/
```

and pose plots under:

```text
output/<expname>/camera_pose_plots/
```

Each exported frame stores left/right wrist translation and quaternion orientation in the camera frame. A concise schema is documented in [docs/episode_export_format.md](/E:/LeHome-Challenge/final_repos/haptic/docs/episode_export_format.md).

## Training

The main entrypoint is:

```bash
python train.py
```

Recommended single-GPU run:

```bash
python train.py \
  expname=reproduce/my_run \
  log=none \
  trainer=gpu
```

Recommended multi-GPU run:

```bash
python train.py \
  expname=reproduce/my_run \
  log=none \
  trainer=ddp
```

Important notes:

- `haptic/configs_hydra/train.yaml` now defaults to `ckpt_path=null`. Set `ckpt_path=/path/to/hamer.ckpt` if you want to warm start from HaMeR.
- `haptic/configs_hydra/experiment/haptic_vit_transformer.yaml` expects `hamer_training_data/vitpose_backbone.pth`.
- Raw dataset roots are configured in `haptic/configs/datasets_tar.yaml`.
- The default logger is local console logging. Use `log=wandb` only if you explicitly want Weights & Biases logging.

## Evaluation and Inference

### Standard Single-Process Inference

Run recursively over a directory tree of videos:

```bash
python -m demo -m \
  ckpt=/path/to/last.ckpt \
  expname=release/my_eval \
  data.video_dir=/path/to/videos \
  data.video_list=null \
  data.recursive=true
```

This will:

- decode videos to frames if needed
- run person detection and ViTPose keypoints
- run HaPTIC inference
- export LeHome-style episode JSON files
- export translation/quaternion plots
- optionally render visualization videos and GIFs

### Higher-Throughput Parallel Inference

Use the batched single-GPU parallel entrypoint when one process should handle multiple videos concurrently:

```bash
python -m parallel.demo_parallel -m \
  ckpt=/path/to/last.ckpt \
  expname=release/parallel_eval \
  data.video_dir=/path/to/videos \
  data.video_list=null \
  data.recursive=true \
  +parallel.det_batch_frames=2 \
  +parallel.batch_videos=2 \
  +parallel.loader_workers=0 \
  +parallel.prefetch_factor=1 \
  +parallel.pin_memory=false \
  +parallel.persistent_workers=false \
  +parallel.reuse_det_cache=true
```

### Multi-GPU Inference

`parallel.multi_demo` shards discovered inputs across visible GPUs and merges exported JSON, plots, and visualization outputs:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m parallel.multi_demo -m \
  ckpt=/path/to/last.ckpt \
  expname=release/multi_gpu_eval \
  data.video_dir=/path/to/videos \
  data.video_list=null \
  data.recursive=true \
  +parallel.det_batch_frames=2 \
  +parallel.batch_videos=1 \
  +parallel.loader_workers=0 \
  +parallel.prefetch_factor=1 \
  +parallel.pin_memory=false \
  +parallel.persistent_workers=false \
  +parallel.reuse_det_cache=true
```

## Visualization and Export Notes

The demo config exposes the following toggles:

- `run_vis=true|false`
- `fig_gif=true|false`
- `fig_mp4=true|false`
- `fig_crop=true|false`
- `vis_trail=true|false`
- `vis_world=true|false`
- `vis_cam=true|false`

For long directory sweeps, it is often useful to disable some render paths:

```bash
python -m demo -m \
  ckpt=/path/to/last.ckpt \
  data.video_dir=/path/to/videos \
  data.video_list=null \
  data.recursive=true \
  run_vis=true \
  fig_gif=false \
  fig_mp4=true \
  vis_trail=false
```

## Configuration Guide

The most important config files are:

- `haptic/configs_hydra/train.yaml`: top-level training entrypoint
- `haptic/configs_hydra/demo.yaml`: top-level inference/export entrypoint
- `haptic/configs_hydra/experiment/haptic_vit_transformer.yaml`: released model hyperparameters
- `haptic/configs/datasets_tar.yaml`: dataset file definitions and raw image roots
- `haptic/configs_hydra/paths/default.yaml`: output and MANO locations for demo/inference

## Reproducibility Notes

- This release removes private checkpoints, dataset dumps, object-store credentials, and local development artifacts.
- Reproducing the exact released model requires access to the same training labels, raw RGB datasets, MANO assets, and warm-start weights used during development.
- The LeHome production pipeline uses this repository only for trajectory extraction. Downstream policy training, critic reranking, and future-latent experiments live in the companion OpenPI codebase.

## Companion OpenPI Policy Stack

The [implementation report](https://aarvis.github.io/lehome2026/) also discusses policy serving modes that are not implemented in this repository. Those belong to the companion OpenPI-based LeHome policy repo.

Sanitized command patterns from the development notes are:

### Standard Policy Serving

```bash
uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config <policy_config_name> \
  --policy.dir /path/to/local/checkpoint_dir
```

### Critic Reranking Serving

The implementation report's critic reranking experiment was an offline simulation reranker layered on top of policy samples. It is not part of this repo and should be documented and served from the companion policy codebase only.

### Future Latent Predictor Serving

```bash
uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config <future_latent_policy_config> \
  --policy.dir /path/to/local/future_latent_checkpoint
```

### Multi-Serving Setup

```bash
uv run scripts/multi_serve_policy.py \
  --num-servers 4 \
  --start-port 8000 \
  --gpu-id 0 \
  --total-gpu-fraction 0.95 \
  --xla-preallocate \
  --log-dir logs/multi_serve_policy \
  -- \
  policy:checkpoint \
  --policy.config <policy_config_name> \
  --policy.dir /path/to/local/checkpoint_dir
```

These commands are included here only as sanitized workflow notes because they are referenced by the [implementation report](https://aarvis.github.io/lehome2026/). They are not runnable in this repository.

## Citation

If you use this code, cite the original HaPTIC paper:

```bibtex
@article{ye2025predicting,
  title   = {Predicting 4D Hand Trajectory from Monocular Videos},
  author  = {Ye, Yufei and Feng, Yao and Taheri, Omid and Feng, Haiwen and Tulsiani, Shubham and Black, Michael J.},
  journal = {arXiv:2501.08329},
  year    = {2025}
}
```

You may also want to cite the LeHome [implementation report](https://aarvis.github.io/lehome2026/) separately.
