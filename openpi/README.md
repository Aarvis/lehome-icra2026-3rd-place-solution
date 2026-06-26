# LeHome OpenPI Fork

This repository is a cleaned OpenPI fork used for the LeHome garment-folding experiments described in the [implementation report](https://aarvis.github.io/lehome2026/), "Future-Conditioned Co-Training for Robotic Garment Folding with Limited Teleoperation Data and No Robot Access."

It keeps the upstream OpenPI training and serving stack, then adds the LeHome-specific pieces:

- LeHome JSON-to-LeRobot dataset converters.
- Camera-frame 16D dual-arm end-effector pose policy contract.
- FK/DIK transforms between LeHome 12D joint commands and 16D pose targets.
- State-conditioned pi0.5 training configs.
- Weighted human + simulation + real-robot co-training configs.
- Future-latent embedding, resampler, predictor, and VLA sidecar tooling.
- Multi-server policy serving and optional critic best-of-N reranking support.

No model checkpoints, datasets, credentials, private endpoints, or generated rollout artifacts are included.

This release is LeHome-focused. Heavy upstream `third_party` submodules and generated benchmark assets are omitted; use the upstream OpenPI repository if you need the full unrelated ALOHA, DROID, or LIBERO example stack.

## Competition Release Links

- Parent repository overview: [LeHome Challenge ICRA 2026 release](../README.md)
- Implementation report: [Future-Conditioned Co-Training for Robotic Garment Folding](https://aarvis.github.io/lehome2026/)
- Hugging Face datasets and model weights: [LeHome 2026 3rd place release collection](https://huggingface.co/collections/aarvis/dum-e-lehome2026-3rd-place-datasets-and-weights)
- Contact: [aakashjarvis1@gmail.com](mailto:aakashjarvis1@gmail.com)

## Repository Layout

```text
examples/lehome/                         LeHome dataset conversion scripts
src/openpi/policies/lehome_*.py          LeHome policy input/output transforms
src/openpi/policies/lehome_camera_cv/    FK, camera, and robot geometry JSON assets
src/openpi/training/config.py            LeHome train/eval config definitions
src/openpi/training/multi_dataset.py     Weighted multi-dataset loader support
future_latent_predictor/                 Future-latent dataset and model utilities
scripts/serve_policy.py                  Single websocket policy server
scripts/multi_serve_policy.py            Multi-process policy serving on one GPU
scripts/multi_best_sample_serve_policy.py Optional critic reranking server stack
lehome-camera-cv-policy-tests/           FK/DIK and trajectory validation utilities
```

## Install

Use Ubuntu 22.04 with an NVIDIA GPU. The upstream OpenPI requirements still apply: inference is possible on smaller GPUs, while full pi0.5 fine-tuning generally needs high-memory GPUs or FSDP.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <this-repo-url> lehome-openpi
cd lehome-openpi

GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

Set cache locations before dataset conversion or training:

```bash
export OPENPI_DATA_HOME=$PWD/.cache/openpi
export HF_HOME=$PWD/.cache/huggingface
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export HF_LEROBOT_HOME=$PWD/.cache/lerobot
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TMPDIR=$PWD/.tmp

mkdir -p "$OPENPI_DATA_HOME" "$HF_HOME" "$HF_LEROBOT_HOME" "$HF_DATASETS_CACHE" "$TMPDIR"
unset TRANSFORMERS_CACHE
```

For private Hugging Face datasets or checkpoints, authenticate outside the repo:

```bash
hf auth login
```

Do not put tokens in checked-in files.

## Data Contract

The policy-facing LeHome representation is a 16D camera-frame dual-arm pose:

```text
left_xyz(3), left_quat_wxyz(4), left_gripper(1),
right_xyz(3), right_quat_wxyz(4), right_gripper(1)
```

Organizer simulation and real-robot logs start as 12D joint state/action values. This repo converts those values through FK into 16D camera-frame pose values for training, then uses DIK at inference time to convert predicted 16D pose chunks back to the 12D joint commands expected by the LeHome evaluation environment.

Human demonstration data is expected to be preprocessed separately into the same 16D camera-frame convention. For human rows, unavailable or noisy dimensions can be masked in the co-training config.

## Expected LeRobot Dataset Names

The checked-in configs expect local LeRobot datasets under:

```text
$HF_LEROBOT_HOME/local/lehome_pretrain_all_garment_round2_data
$HF_LEROBOT_HOME/local/lehome_robot_sim_all_garment_round2_data
$HF_LEROBOT_HOME/local/lehome_robot_real_all_garment_round2_data
$HF_LEROBOT_HOME/local/lehome_all_top_garment
$HF_LEROBOT_HOME/local/lehome_val_episodes
```

You can either create those local folders with the converters below or download equivalent datasets into those paths with `hf download --repo-type dataset --local-dir ...`.

## Convert Datasets

Robot simulation or real-robot JSON logs with images:

```bash
uv run examples/lehome/parallel_convert_all_episode_json_to_lerobot_weighted.py \
  --json-root /path/to/lehome/json_root \
  --json-glob "**/json/episode_*.json" \
  --repo-name local/lehome_robot_sim_all_garment_round2_data \
  --source-root /path/to/lehome/source_root \
  --overwrite \
  --workers 8 \
  --temp-root "$TMPDIR/lehome_convert"
```

Repeat with `--repo-name local/lehome_robot_real_all_garment_round2_data` for real-robot teleoperation logs.

Human demonstrations already converted to 16D camera-frame pose:

```bash
uv run examples/lehome/convert_all_episode_json_precomputed_16d_to_lerobot.py \
  --json-root /path/to/human_16d_json_root \
  --json-glob "**/episode_*.json" \
  --repo-name local/lehome_pretrain_all_garment_round2_data \
  --source-root /path/to/human_source_root \
  --overwrite \
  --workers 8
```

## Training Ladder

Compute normalization stats before each first training run:

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_lehome_camera_cv_robot_finetune
uv run scripts/compute_norm_stats.py --config-name pi05_lehome_camera_cv_multi_cotrain_robot_finetune
```

Simulation/robot baseline with state and FK/DIK camera-CV contract:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 uv run scripts/train.py \
  pi05_lehome_camera_cv_robot_finetune \
  --exp-name robot_state_baseline \
  --overwrite \
  --fsdp-devices 1
```

Weighted co-training over human, simulation, and real-robot datasets:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 uv run scripts/train_weighted.py \
  pi05_lehome_camera_cv_multi_cotrain_robot_finetune \
  --exp-name human_sim_real_cotrain \
  --overwrite \
  --fsdp-devices 1
```

Useful config names:

```text
pi05_lehome_robot_finetune
pi05_lehome_camera_cv_robot_finetune
pi05_lehome_camera_cv_multi_cotrain_robot_finetune
pi05_lehome_precomputed_16d_pretrain
pi05_lehome_camera_cv_robot_finetune_future_latent
pi05_lehome_camera_cv_multi_cotrain_robot_finetune_future_latent
pi05_lehome_trained_vla_with_ppo_heads
pi05_lehome_camera_cv_multi_cotrain_robot_finetune_future_latent_with_ppo_heads
```

## Configuration Notes

The main configuration surface is `src/openpi/training/config.py`.

Key LeHome settings:

```text
LeRobotLehomeCameraCVDataConfig
  Single-dataset LeHome FK/DIK camera-frame training.

LeRobotLehomeCameraCVMultiCoTrainDataConfig
  Weighted human + simulation + real-robot co-training.

LehomeCameraCVDatasetSpec
  Per-dataset repo id, sample weight, camera/FK config, image validity, masking, and resize settings.
```

For future-latent runs, keep machine-specific paths out of the config and set them with environment variables:

```bash
export LEHOME_FUTURE_LATENT_SIDECAR_ROOT=/path/to/vla_future_latent_sidecar
export LEHOME_RESAMPLER_CHECKPOINT_PATH=/path/to/resampler_encoder_latest.pt
export LEHOME_FUTURE_PREDICTOR_CHECKPOINT_PATH=/path/to/future_predictor_latest.pt
export LEHOME_COTRAIN_BASE_PARAMS=/path/to/cotrain_checkpoint/params
```

Dataset names in the checked-in configs are local LeRobot names. If you publish equivalent datasets on Hugging Face, either download them into `$HF_LEROBOT_HOME/local/...` or update the `repo_id` fields intentionally.

## Future-Latent Pipeline

The implementation-report future-latent path has four stages:

1. Generate pi0.5 image embedding rows from a trained VLA checkpoint.
2. Train a compact resampler autoencoder.
3. Train a future-latent predictor.
4. Generate a sidecar dataset and fine-tune the VLA with future-latent prefix tokens.

Generate full embedding rows:

```bash
uv run python "future_latent_predictor/Dataset creation/generate_future_latent_dataset.py" \
  --config-name pi05_lehome_camera_cv_multi_cotrain_robot_finetune_future_latent \
  --params-path checkpoints/pi05_lehome_camera_cv_multi_cotrain_robot_finetune/human_sim_real_cotrain/<step>/params \
  --output-dir data/future_latent_embeddings \
  --future-offset 5 \
  --batch-size 8 \
  --shard-size 128
```

Train the resampler:

```bash
uv run torchrun --standalone --nproc_per_node=4 \
  future_latent_predictor/resampler_autoencoder/train_resampler_autoencoder.py \
  --config future_latent_predictor/resampler_autoencoder/configs/v100s_4gpu_resampler_autoencoder.json \
  --data-root data/future_latent_embeddings \
  --output-dir runs/future_latent/resampler_autoencoder
```

Train the future predictor:

```bash
uv run torchrun --standalone --nproc_per_node=4 \
  future_latent_predictor/future_predictor/train_future_predictor.py \
  --config future_latent_predictor/future_predictor/configs/v100s_4gpu_future_predictor.json \
  --data-root data/future_latent_embeddings \
  --resampler-checkpoint runs/future_latent/resampler_autoencoder/resampler_encoder_latest.pt \
  --output-dir runs/future_latent/future_predictor
```

Generate the VLA sidecar dataset:

```bash
uv run python future_latent_predictor/future_latent_dataset_generatore/generate_vla_sidecar_dataset.py \
  --config future_latent_predictor/future_latent_dataset_generatore/configs/example_vla_sidecar_generation.json \
  --embedding-data-root data/future_latent_embeddings \
  --output-dir runs/future_latent/vla_future_latent_sidecar \
  --resampler-checkpoint runs/future_latent/resampler_autoencoder/resampler_encoder_latest.pt \
  --future-predictor-checkpoint runs/future_latent/future_predictor/future_predictor_latest.pt
```

Set these paths before future-latent VLA fine-tuning or serving:

```bash
export LEHOME_FUTURE_LATENT_SIDECAR_ROOT=$PWD/runs/future_latent/vla_future_latent_sidecar
export LEHOME_RESAMPLER_CHECKPOINT_PATH=$PWD/runs/future_latent/resampler_autoencoder/resampler_encoder_latest.pt
export LEHOME_FUTURE_PREDICTOR_CHECKPOINT_PATH=$PWD/runs/future_latent/future_predictor/future_predictor_latest.pt
export LEHOME_COTRAIN_BASE_PARAMS=$PWD/checkpoints/pi05_lehome_camera_cv_multi_cotrain_robot_finetune/human_sim_real_cotrain/<step>/params
```

Then fine-tune:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 uv run scripts/train.py \
  pi05_lehome_camera_cv_multi_cotrain_robot_finetune_future_latent \
  --exp-name cotrain_future_latent \
  --overwrite \
  --fsdp-devices 1
```

## Evaluation

Simulation evaluation is run from the LeHome Challenge environment, with this repo serving the OpenPI policy over websocket. Install the local client package in the LeHome Challenge environment:

```bash
uv pip install -e /path/to/lehome-openpi/packages/openpi-client
```

Start one or more policy servers from this repo, then point the LeHome evaluation command at the websocket URL(s). Example shape:

```bash
python -m parallel_eval \
  --headless \
  --enable_cameras \
  --garment_type custom \
  --num_episodes 50 \
  --max_workers 4 \
  --policy_type openpi_ws \
  --policy_base_ws_url ws://127.0.0.1 \
  --policy_start_port 8000 \
  --policy_port_step 1 \
  --policy_server_count 4 \
  --step_hz 30 \
  --sim_device cpu \
  --device cpu
```

Exact garment splits, episode counts, worker counts, and recording flags belong in the LeHome Challenge repository because they depend on the installed simulator, assets, and evaluation protocol.

## Serving

Single policy server:

```bash
uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_multi_cotrain_robot_finetune \
  --policy.dir checkpoints/pi05_lehome_camera_cv_multi_cotrain_robot_finetune/human_sim_real_cotrain/<step>
```

Multiple servers on one GPU:

```bash
uv run scripts/multi_serve_policy.py \
  --num-servers 4 \
  --start-port 8000 \
  --gpu-id 0 \
  --total-gpu-fraction 0.96 \
  --xla-preallocate \
  --stagger-seconds 2.0 \
  --log-dir logs/multi_serve_policy \
  -- \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_multi_cotrain_robot_finetune \
  --policy.dir checkpoints/pi05_lehome_camera_cv_multi_cotrain_robot_finetune/human_sim_real_cotrain/<step>
```

Future-latent serving uses the future-latent config and the environment variables from the previous section.

```bash
uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_multi_cotrain_robot_finetune_future_latent \
  --policy.dir checkpoints/pi05_lehome_camera_cv_multi_cotrain_robot_finetune_future_latent/cotrain_future_latent/<step>
```

## Optional Critic Reranking

The critic reranker is an offline RL-style side experiment from the implementation report. It samples multiple action chunks, scores them with a trained critic, and serves the best chunk.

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
  --critic-checkpoint /path/to/critic/best.pt \
  --critic-repo-root /path/to/lehome-challenge \
  --critic-device cuda \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_robot_finetune \
  --policy.dir checkpoints/pi05_lehome_camera_cv_robot_finetune/<exp>/<step>
```

The critic training code and rollout dataset preparation live in the LeHome Challenge repository, not this OpenPI fork.

## Reproducibility Notes

- The repository contains code and small config assets only. It does not include LeHome datasets, checkpoints, future-latent sidecars, critic checkpoints, generated rollouts, or videos.
- The expected training ladder is: state-conditioned robot baseline, weighted human/simulation/real-robot co-training, future-latent sidecar generation, and future-latent VLA fine-tuning.
- Normalization stats are checkpoint assets. Recompute them after changing dataset composition, masks, sample weights, or repo ids.
- Use fixed dataset versions and record the exact checkpoint step used for simulation evaluation.
- The implementation report describes local simulation evaluations using the organizer-provided LeHome simulation environment; real-world finals behavior depends on the organizer hardware setup and is not reproduced by this repo alone.

## Validation Utilities

Run FK/DIK round-trip validation against converted episode JSON files:

```bash
uv run lehome-camera-cv-policy-tests/evaluate_lehome_camera_cv_policy_roundtrip.py \
  --episodes-dir /path/to/lehome/json \
  --glob "episode_*.json" \
  --model-type pi05 \
  --workers 8 \
  --out-json outputs/roundtrip_stats.json
```

Plot a continuity trace:

```bash
uv run lehome-camera-cv-policy-tests/plot_test_continuity/plot_episode_continuity.py \
  --episode-json /path/to/lehome/json/episode_000200.json \
  --out-dir outputs/policy_continuity_episode_000200
```

Generated outputs should stay out of git.

## Security And Release Notes

- Keep datasets, checkpoints, rollout logs, videos, `.env` files, WandB tokens, Hugging Face tokens, cloud credentials, and private endpoints outside the repo.
- Use environment variables for paths and credentials.
- This cleaned copy intentionally excludes `.git`, local virtual environments, generated outputs, bulky sample media, and raw development command stashes.
- If you publish this repository, run a secret scan again before release.

## Citation

If you use this implementation, cite the accompanying [implementation report](https://aarvis.github.io/lehome2026/):

```bibtex
@misc{lehome_openpi_future_conditioned_cotraining,
  title = {Future-Conditioned Co-Training for Robotic Garment Folding with Limited Teleoperation Data and No Robot Access},
  author = {Author information to be added},
  year = {2026},
  note = {Implementation report: https://aarvis.github.io/lehome2026/}
}
```

Also cite the upstream OpenPI project and the LeHome Challenge papers/repositories as appropriate for your use.

## Upstream

This work is based on the Physical Intelligence OpenPI project. For the original model documentation and general OpenPI examples, see the upstream repository:

```text
https://github.com/Physical-Intelligence/openpi
```
