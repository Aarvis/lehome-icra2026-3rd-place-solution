# LeHome Round 2 Dataset Preparation and Validation

This repository contains the dataset preparation, normalization, restructuring, and validation utilities used to align the LeHome round 2 datasets with the [implementation report](https://aarvis.github.io/lehome2026/).

The scope of this repository is intentionally narrow:

- It prepares and validates the simulation, pretrain, and real-robot datasets.
- It does not contain the full OpenPI training or serving codebase.
- Training, policy serving, critic reranking, and future-latent experiments run from the companion OpenPI checkout after the datasets prepared here are available.

## Competition Release Links

- Parent repository overview: [LeHome Challenge ICRA 2026 release](../README.md)
- Implementation report: [Future-Conditioned Co-Training for Robotic Garment Folding](https://aarvis.github.io/lehome2026/)
- Hugging Face datasets and model weights: [LeHome 2026 3rd place release collection](https://huggingface.co/collections/aarvis/dum-e-lehome2026-3rd-place-datasets-and-weights)
- Contact: [aakashjarvis1@gmail.com](mailto:aakashjarvis1@gmail.com)

## What Is Included

- Simulation dataset checks for FK-based 12D to 16D conversion, policy roundtrip accuracy, quaternion continuity, and random episode video inspection.
- Pretrain dataset utilities for top-camera 180 degree rotation, metadata generation, quantile scaling, quaternion canonicalization, integrity checks, and sample video generation.
- Real dataset utilities for renaming fields into OpenPI-compatible schema, splitting merged parquets into one-episode files, converting video-backed datasets into image-in-parquet datasets, resizing top camera frames, rewriting row groups, DIK range scans, and validation checks.
- Shared roundtrip evaluation code used by the sim and real validation scripts.

## What Is Not Included

- Raw datasets.
- Checkpoints and model weights.
- Hugging Face upload caches.
- Generated reports, smoke outputs, debug logs, and rendered video artifacts.
- Private machine paths, credentials, and development-only notes.

## Repository Layout

```text
common/
  roundtrip_eval.py
  release_paths.py
pretrain_dataset/
  check_*.py
  generate_lerobot_meta_from_reference.py
real_dataset/
  check_*.py
  convert_real_dataset_to_sim_structure.py
  rename_real_dataset_fields_for_openpi.py
  resize_top_rgb_and_rebuild_sim_meta.py
  rewrite_parquet_row_groups.py
  scan_real_dik_estimated_action_ranges.py
scripts/
  flip_pretrain_top_z180.py
  flip_sim_top_z180.py
  scale_pretrain_z_to_real_p1p99.py
  split_real_lehome_one_parquet_per_episode.py
  canonicalize_pretrain_quaternion_signs.py
docs/
  command_reference.md
```

## Installation

Base policy training and serving still follow the OpenPI setup. This repository only needs the lightweight data-processing stack.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you also want to run the FK/DIK roundtrip checks, place a compatible OpenPI checkout next to this repository and export its source directory:

```bash
export OPENPI_SRC=/path/to/openpi/src
```

All scripts also accept `--openpi-src` explicitly.

## Expected Dataset Layout

By default, scripts look under `datasets/` inside this repository. You can override that with `LEHOME_DATASETS_ROOT` or with per-script `--root` and `--dataset-root` flags.

```text
datasets/
  sim_dataset/
    robot_sim_ft_lehome_all_garment_data/
    robot_sim_ft_lehome_all_garment_data_z180/
  pretrain_dataset/
    pretrain_lehome_all_garment_data/
    pretrain_lehome_all_garment_data_z180/
  real_dataset/
    robot_real_ft_lehome_all_garment_data/
    robot_real_ft_lehome_all_garment_data_episode_parquets/
    robot_real_ft_lehome_all_garment_data_with_images/
```

Expected formats:

- `sim_dataset`: LeRobot dataset with 12D joint `observation.state` and `actions`, plus embedded `top_rgb`, `left_rgb`, and `right_rgb` images.
- `pretrain_dataset`: LeRobot dataset already expressed in 16D camera-frame pose space, with top-view images and pose actions.
- `real_dataset`: organizer-provided real-robot data that is progressively renamed, split, converted, and resized into the same policy-facing structure used by the implementation report.

## Dataset Preparation Workflow

The implementation-report preparation order is:

1. Split the merged real dataset into one parquet per episode.
2. Rename real dataset keys into the OpenPI camera-CV field names if needed.
3. Convert the real video-backed dataset into image-in-parquet episode files.
4. Resize real top-camera images to the sim-compatible 480x640 layout and rebuild the metadata.
5. Rotate sim top-camera images by 180 degrees into the `z180` version.
6. Rotate pretrain top-camera images by 180 degrees and apply the matching 16D pose transform.
7. Generate missing pretrain LeRobot metadata from a trusted reference dataset if needed.
8. Summarize raw 16D statistics for pretrain and FK-derived 16D statistics for sim and real.
9. Quantile-scale pretrain `z` dimensions to the real-data anchor distribution.
10. Canonicalize pretrain quaternion signs.
11. Run the validation checks.

See [docs/command_reference.md](docs/command_reference.md) for sanitized commands.

## Validation and Evaluation

This repository provides four kinds of dataset-side checks:

- `check_1`: dimensional statistics.
- `check_2`: LeHome camera-CV policy FK/DIK roundtrip accuracy.
- `check_3`: quaternion continuity and sign-flip inspection.
- `check_4`: random episode visualization for manual inspection.

Artifacts are written to `artifacts/` by default.

## Training

Training does not run from this repository. After the datasets are prepared here, switch to the companion OpenPI checkout.

Typical flow:

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_lehome_precomputed_16d_pretrain
uv run scripts/compute_norm_stats.py --config-name pi05_lehome_camera_cv_robot_finetune
XLA_PYTHON_CLIENT_MEM_FRACTION=0.96 uv run scripts/train.py \
  pi05_lehome_precomputed_16d_pretrain \
  --exp-name lehome_pretrain_base \
  --overwrite \
  --fsdp-devices 1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.96 uv run scripts/train.py \
  pi05_lehome_camera_cv_robot_finetune \
  --exp-name lehome_robot_finetune \
  --overwrite \
  --fsdp-devices 1
XLA_PYTHON_CLIENT_MEM_FRACTION=0.98 uv run scripts/train_weighted.py \
  pi05_lehome_camera_cv_multi_cotrain_robot_finetune \
  --exp-name lehome_multi_cotrain \
  --overwrite \
  --fsdp-devices 1
```

## Serving and Inference

Serving also runs from the companion OpenPI checkout.

Standard policy serving:

```bash
uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_robot_finetune \
  --policy.dir /path/to/checkpoint_dir
```

Critic reranking serving:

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

## Notes on Serving Modes

- Standard policy serving uses a single checkpoint-backed websocket server.
- Critic reranking is a companion-side experiment and requires extra critic weights that are not included here.
- Future latent serving requires the future-latent policy configs and checkpoints from the companion OpenPI repo.
- Multi-serving is useful for parallel simulation evaluation and rollout collection; tune `--num-servers`, `--start-port`, and GPU fractions to your hardware.

## Future Latent Predictor Workflow

The future-latent dataset generation and model training also belong to the companion OpenPI checkout:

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

## Configuration Notes

- `OPENPI_SRC` or `--openpi-src` should point to the companion OpenPI `src/` directory.
- `LEHOME_DATASETS_ROOT` can relocate the expected dataset directory tree.
- `LEHOME_ARTIFACTS_ROOT` can relocate generated outputs.
- Sim and real roundtrip checks use FK and camera JSON files from the OpenPI LeHome camera-CV policy directory.
- The scaling script now accepts either `p1/p99` or `global_p1/global_p99` statistic column names.

## Reproducibility Notes

- This release keeps the code paths used for the implementation-report dataset contract: FK/DIK roundtrips, quaternion continuity checks, visual inspection, top-camera rotation fixes, quantile scaling, and real-data restructuring.
- Datasets, checkpoints, and remote assets are intentionally excluded.
- Some scripts rewrite datasets in place. Work on disposable copies, not on your only raw export.
- The default artifact outputs are now under `artifacts/`, so validation runs do not pollute the dataset roots.

## Citation

If you use this repository, cite the [implementation report](https://aarvis.github.io/lehome2026/) and the companion OpenPI implementation.
