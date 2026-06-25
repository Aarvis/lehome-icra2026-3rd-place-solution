# Command Reference

This file converts the original development notes into public, reusable commands. Paths are intentionally generic.

## Dataset Preparation

Split the merged real dataset into one parquet per episode:

```bash
python scripts/split_real_lehome_one_parquet_per_episode.py \
  --src-root datasets/real_dataset/robot_real_ft_lehome_all_garment_data \
  --out-root datasets/real_dataset/robot_real_ft_lehome_all_garment_data_episode_parquets \
  --copy-meta \
  --overwrite
```

Rename real dataset fields for OpenPI:

```bash
python real_dataset/rename_real_dataset_fields_for_openpi.py \
  --dataset-root datasets/real_dataset/robot_real_ft_lehome_all_garment_data_episode_parquets \
  --apply
```

Rotate sim top-camera images into the `z180` version:

```bash
python scripts/flip_sim_top_z180.py \
  --root datasets/sim_dataset/robot_sim_ft_lehome_all_garment_data \
  --out-root datasets/sim_dataset/robot_sim_ft_lehome_all_garment_data_z180 \
  --overwrite
```

Rotate pretrain top-camera images and matching 16D poses:

```bash
python scripts/flip_pretrain_top_z180.py apply \
  --root datasets/pretrain_dataset/pretrain_lehome_all_garment_data \
  --out-root datasets/pretrain_dataset/pretrain_lehome_all_garment_data_z180 \
  --workers 8
```

Generate missing pretrain metadata:

```bash
python pretrain_dataset/generate_lerobot_meta_from_reference.py \
  --target-root datasets/pretrain_dataset/pretrain_lehome_all_garment_data_z180 \
  --reference-root datasets/pretrain_dataset/pretrain_lehome_all_garment_data
```

Convert real video-backed data into image-in-parquet format:

```bash
python real_dataset/convert_real_dataset_to_sim_structure.py \
  --src-root datasets/real_dataset/robot_real_ft_lehome_all_garment_data_episode_parquets \
  --dst-root datasets/real_dataset/robot_real_ft_lehome_all_garment_data_with_images \
  --overwrite \
  --workers 8
```

Resize real top-camera images and rebuild metadata:

```bash
python real_dataset/resize_top_rgb_and_rebuild_sim_meta.py \
  --dataset-root datasets/real_dataset/robot_real_ft_lehome_all_garment_data_with_images \
  --workers 8
```

Scale pretrain `z` dimensions to real-data p1/p99 anchors:

```bash
python scripts/scale_pretrain_z_to_real_p1p99.py \
  --root datasets/pretrain_dataset/pretrain_lehome_all_garment_data_z180 \
  --pretrain-stats artifacts/pretrain_dataset/check_1/pretrain_16d_global_stats.csv \
  --real-stats artifacts/real_dataset/check_1/real_fk_16d_global_stats.csv
```

Canonicalize pretrain quaternion signs:

```bash
python scripts/canonicalize_pretrain_quaternion_signs.py \
  --root datasets/pretrain_dataset/pretrain_lehome_all_garment_data_z180
```

## Dataset Validation

Simulation checks:

```bash
python sim_dataset/check_1_summarize_sim_fk_16d_dimension_stats.py --workers 8
python sim_dataset/check_2_lehome_camera_cv_policy_roundtrip_accuracy.py --workers 8 --model-type pi05
python sim_dataset/check_3_sim_fk_16d_quaternion_continuity.py --workers 8 --model-type pi05 --action-horizon 5
python sim_dataset/check_4_generate_random_episode_videos.py --samples 5 --seed 42 --model-type pi05
```

Pretrain checks:

```bash
python pretrain_dataset/check_1_summarize_pretrain_16d_dimension_stats.py --workers 8
python pretrain_dataset/check_2_pretrain_16d_pose_integrity.py --workers 8 --action-horizon 5
python pretrain_dataset/check_4_generate_random_episode_videos.py --samples 5 --seed 42
```

Real checks:

```bash
python real_dataset/check_1_summarize_real_fk_16d_dimension_stats.py --workers 8
python real_dataset/check_2_lehome_camera_cv_policy_roundtrip_accuracy.py --workers 8 --model-type pi05
python real_dataset/check_3_real_fk_16d_quaternion_continuity.py --workers 8 --model-type pi05 --action-horizon 5
python real_dataset/check_4_generate_random_episode_videos.py --samples 5 --seed 42 --model-type pi05
python real_dataset/scan_real_dik_estimated_action_ranges.py --workers 8
```

## Companion OpenPI Setup

Examples below are sanitized and assume the OpenPI checkout lives adjacent to this repository.

```bash
git clone --recurse-submodules <openpi-repo-url> openpi
cd openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv pip install -e packages/openpi-client
```

Suggested environment variables:

```bash
export OPENPI_DATA_HOME=/path/to/cache/openpi
export HF_HOME=/path/to/cache/hf
export HUGGINGFACE_HUB_CACHE=/path/to/cache/hf/hub
export HF_LEROBOT_HOME=/path/to/cache/lerobot
export HF_DATASETS_CACHE=/path/to/cache/datasets
export TMPDIR=/path/to/tmp
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.96
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
unset TRANSFORMERS_CACHE
```

## Companion OpenPI Training

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_lehome_precomputed_16d_pretrain
uv run scripts/compute_norm_stats.py --config-name pi05_lehome_camera_cv_robot_finetune
uv run scripts/train.py pi05_lehome_precomputed_16d_pretrain --exp-name lehome_pretrain_base --overwrite --fsdp-devices 1
uv run scripts/train.py pi05_lehome_camera_cv_robot_finetune --exp-name lehome_robot_finetune --overwrite --fsdp-devices 1
uv run scripts/train_weighted.py pi05_lehome_camera_cv_multi_cotrain_robot_finetune --exp-name lehome_multi_cotrain --overwrite --fsdp-devices 1
```

## Companion OpenPI Serving

Standard serving:

```bash
uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_robot_finetune \
  --policy.dir /path/to/checkpoint_dir
```

Multi-serving:

```bash
uv run scripts/multi_serve_policy.py \
  --num-servers 4 \
  --start-port 8000 \
  --gpu-id 0 \
  --total-gpu-fraction 0.95 \
  --xla-preallocate \
  --stagger-seconds 2.0 \
  --log-dir logs/multi_serve_policy \
  -- \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_robot_finetune \
  --policy.dir /path/to/checkpoint_dir
```

Critic reranking:

```bash
uv run scripts/multi_best_sample_serve_policy.py \
  --num-servers 4 \
  --start-port 8000 \
  --gpu-id 0 \
  --total-gpu-fraction 0.96 \
  --critic-gpu-fraction 0.05 \
  --critic-port 7998 \
  --num-samples 50 \
  --noise-scale 0.5 \
  --xla-preallocate \
  --stagger-seconds 2.0 \
  --log-dir logs/multi_best_sample_serve_policy \
  --critic-checkpoint /path/to/critic/best.pt \
  --critic-repo-root /path/to/lehome-challenge \
  --critic-device cuda \
  --critic-amp-dtype auto \
  -- \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_robot_finetune \
  --policy.dir /path/to/checkpoint_dir
```

Future latent serving:

```bash
uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_robot_finetune_future_latent \
  --policy.dir /path/to/future_latent_checkpoint
```

## Companion Future Latent Workflow

```bash
uv run python "future_latent_predictor/Dataset creation/generate_future_latent_dataset.py" \
  --config-name pi05_lehome_camera_cv_multi_cotrain_robot_finetune_future_latent \
  --params-path /path/to/policy/params \
  --output-dir /path/to/future_latent_dataset \
  --future-offset 5 \
  --batch-size 8 \
  --shard-size 128

uv run torchrun --standalone --nproc_per_node=4 \
  future_latent_predictor/resampler_autoencoder/train_resampler_autoencoder.py \
  --config future_latent_predictor/resampler_autoencoder/configs/v100s_4gpu_resampler_autoencoder.json \
  --data-root /path/to/future_latent_dataset \
  --output-dir /path/to/resampler_run

uv run torchrun --standalone --nproc_per_node=4 \
  future_latent_predictor/future_predictor/train_future_predictor.py \
  --config future_latent_predictor/future_predictor/configs/v100s_4gpu_future_predictor.json \
  --data-root /path/to/future_latent_dataset \
  --resampler-checkpoint /path/to/resampler_encoder_latest.pt \
  --output-dir /path/to/future_predictor_run
```

