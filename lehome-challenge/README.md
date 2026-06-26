# LeHome Challenge Simulation, Dataset, and Evaluation Tools

This repository contains the LeHome simulation-side tooling used for the [implementation report](https://aarvis.github.io/lehome2026/):

**Future-Conditioned Co-Training for Robotic Garment Folding with Limited Teleoperation Data and No Robot Access**

It is the companion environment repository for dataset processing, FK/IK conversion, simulation evaluation, critic-data generation, and policy-server evaluation. The OpenPI/pi0.5 model training and serving code lives in the separate OpenPI release repository. This repo does not include private datasets, checkpoints, logs, generated rollouts, Hugging Face tokens, W&B credentials, or challenge submission images.

## Competition Release Links

- Parent repository overview: [LeHome Challenge ICRA 2026 release](../README.md)
- Implementation report: [Future-Conditioned Co-Training for Robotic Garment Folding](https://aarvis.github.io/lehome2026/)
- Hugging Face datasets and model weights: [LeHome 2026 3rd place release collection](https://huggingface.co/collections/aarvis/dum-e-lehome2026-3rd-place-datasets-and-weights)
- Contact: [aakashjarvis1@gmail.com](mailto:aakashjarvis1@gmail.com)

## Repository Structure

```text
configs/                         LeRobot baseline train configs
source/lehome/                   LeHome Isaac Sim environment package
scripts/                         Dataset, replay, and policy-evaluation entrypoints
scripts/eval_policy/             Policy adapters: LeRobot, OpenPI websocket, Docker/gRPC
parallel_eval/                   Multi-process simulation evaluation and rollout recording
round2_sim_inference_eval_test/  Sequential gRPC Docker-policy evaluation harness
dik_solver_workflow/             FK, DIK, camera-frame pose conversion, validation tools
Datasets/                        Dataset export, reward, critic, and rollout-processing scripts
dummy_docker_policy/             Minimal policy-server template for challenge-style serving
docs/                            Additional installation, training, dataset, and eval notes
Assets/                          Placeholder for external LeHome assets
third_party/                     Placeholder for external IsaacLab checkout
```

## What Is Not Included

Large or private artifacts are intentionally excluded:

- LeHome assets and garment USD files
- LeRobot datasets, converted episode JSONs, decoded images, videos, and point clouds
- OpenPI/pi0.5 checkpoints and future-latent predictor checkpoints
- Critic checkpoints, rollout logs, W&B runs, and generated evaluation outputs
- Any local credentials, tokens, cloud configuration, or private machine paths

Place those files under the ignored runtime directories described below when reproducing experiments.

## Installation

Recommended environment: Linux x86_64, Python 3.11, CUDA-capable NVIDIA GPU, Isaac Sim 5.1 compatible driver, and `uv`.

```bash
git clone <PUBLIC_REPOSITORY_URL> lehome-challenge
cd lehome-challenge

uv venv --python 3.11
uv sync
source .venv/bin/activate
```

Install IsaacLab into the placeholder directory, then install the local LeHome package:

```bash
cd third_party
git clone https://github.com/lehome-official/IsaacLab.git
cd ..

UV_NO_BUILD_ISOLATION=1 ./third_party/IsaacLab/isaaclab.sh -i none
uv pip install -e ./source/lehome
```

If IsaacLab pins `flatdict==4.0.1` and installation fails, patch the pin to `flatdict==4.0.0` in `third_party/IsaacLab/source/isaaclab/setup.py`, then rerun the IsaacLab install. See `docs/installation.md` for the longer setup notes.

## Assets and Data Layout

Download LeHome challenge assets and datasets from the official release locations, then keep them out of Git:

```text
Assets/objects/Challenge_Garment/...
Assets/robots/...
Datasets/example/<lerobot_dataset>/
Datasets/record/<recorded_dataset>/
Datasets/all_episode_exports/<processed_json_exports>/
outputs/<training_or_eval_outputs>/
```

Expected LeRobot dataset features for the dual-arm setup:

```text
observation.state              shape (12,)
action                         shape (12,)
observation.images.top_rgb     shape (480, 640, 3)
observation.images.left_rgb    shape (480, 640, 3)
observation.images.right_rgb   shape (480, 640, 3)
observation.top_depth          optional depth map
observation.ee_pose            optional 16D dual-arm EE pose
action.ee_pose                 optional 16D dual-arm EE action
task                           task text
```

## Dataset Processing

Inspect or replay a LeRobot dataset:

```bash
python -m scripts.dataset inspect --dataset_root Datasets/example/top_long_merged --show_stats

python -m scripts.dataset_sim replay \
  --dataset_root Datasets/example/top_long_merged \
  --num_replays 1 \
  --disable_depth \
  --enable_cameras \
  --device cpu
```

Export episode JSONs and decoded camera frames from local LeRobot datasets:

```bash
python Datasets/extract_all_episodes_with_images_ffmpeg.py
```

For weighted co-training mixtures, add inverse-frequency weights to exported episode JSONs:

```bash
python Datasets/add_dataset_weights.py \
  --parent-dir Datasets/all_episode_exports
```

## FK/IK and Camera-Frame Pose Workflow

The implementation report aligns simulation, real-robot teleoperation, and human demonstrations through a 16D dual-arm camera-frame end-effector pose contract. This repo provides the simulator-side FK/DIK tools used for that contract.

Build the FK description from the robot USD/URDF assets:

```bash
python dik_solver_workflow/compare_so101_models.py --project-root .
python dik_solver_workflow/build_fk_from_usd_common.py --project-root .
```

Add FK-derived EE fields to exported episode JSONs:

```bash
python dik_solver_workflow/augment_all_episode_jsons_with_fk_ee.py \
  --input-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json \
  --output-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_fk_ee \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --fk-quat-order wxyz \
  --overwrite
```

Validate or write DIK-reconstructed joint actions:

```bash
python dik_solver_workflow/ik/check_dls_ik_self_consistency_batch_parallel.py \
  --episodes-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_fk_ee \
  --glob "episode_*.json" \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --pose-quat-order wxyz \
  --workers 16 \
  --out-json dik_solver_workflow/output/ik_self_consistency_batch_stats.json

python dik_solver_workflow/ik/write_action_from_ik_batch_parallel.py \
  --episodes-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_fk_ee \
  --glob "episode_*.json" \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --pose-quat-order wxyz \
  --out-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_action_from_ik
```

See `dik_solver_workflow/README.md` and `dik_solver_workflow/workflow/README.md` for the full FK, DIK, camera-frame, and plotting workflow.

## Policy Training

Baseline LeRobot policies can be trained from the provided configs:

```bash
lerobot-train --config_path=configs/train_act.yaml
lerobot-train --config_path=configs/train_dp.yaml
lerobot-train --config_path=configs/train_smolvla.yaml
```

Update `dataset.root`, `dataset.repo_id`, `output_dir`, and feature definitions before running. Outputs are ignored by Git under `outputs/`.

OpenPI/pi0.5 co-training, future-latent prediction, and model serving are implemented in the companion OpenPI repository. Use this repo to prepare the data contracts and evaluate the served policy in simulation.

## Companion OpenPI Workflow

The [implementation report](https://aarvis.github.io/lehome2026/) uses this repository together with the companion OpenPI release. The OpenPI side provides:

- LeHome JSON-to-LeRobot conversion scripts under `examples/lehome/`
- LeHome input/output policy mappings
- LeHome data and training configs such as `pi05_lehome_robot_finetune` and `pi05_lehome_camera_cv_robot_finetune`
- OpenPI policy serving, multi-serving, policy-latent export, and future-latent model support

Portable conversion examples from processed LeHome episode JSONs:

```bash
cd /path/to/openpi

uv run examples/lehome/convert_all_episode_json_to_lerobot.py \
  --json-root /path/to/lehome-challenge/Datasets/all_episode_exports \
  --json-glob "**/json/episode_*.json" \
  --repo-name local/lehome_all_episodes \
  --source-root /path/to/lehome-challenge \
  --overwrite \
  --workers 1

uv run examples/lehome/parallel_convert_all_episode_json_to_lerobot_weighted.py \
  --json-root /path/to/lehome-challenge/Datasets/all_garment_type_exports \
  --json-glob "**/json/episode_*.json" \
  --repo-name local/lehome_train_episodes_weighted \
  --source-root /path/to/lehome-challenge \
  --overwrite \
  --workers 8 \
  --temp-root /tmp/lehome_convert
```

Recommended cache setup for large OpenPI conversion/training jobs:

```bash
mkdir -p /path/to/cache/openpi /path/to/cache/hf /path/to/cache/lerobot /path/to/tmp
export OPENPI_DATA_HOME=/path/to/cache/openpi
export HF_HOME=/path/to/cache/hf
export HUGGINGFACE_HUB_CACHE=/path/to/cache/hf/hub
export HF_LEROBOT_HOME=/path/to/cache/lerobot
export HF_DATASETS_CACHE=/path/to/cache/hf/datasets
export TMPDIR=/path/to/tmp
unset TRANSFORMERS_CACHE
```

OpenPI training commands are run from the companion OpenPI repository after setting the LeRobot repo/dataset path in the relevant OpenPI training config:

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_lehome_robot_finetune
uv run scripts/compute_norm_stats.py --config-name pi05_lehome_camera_cv_robot_finetune

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train.py \
  pi05_lehome_camera_cv_robot_finetune \
  --exp-name lehome_camera_cv_run \
  --overwrite
```

Serve a local OpenPI checkpoint for this repository's evaluators:

```bash
cd /path/to/openpi

uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_robot_finetune \
  --policy.dir /path/to/openpi/checkpoints/pi05_lehome_camera_cv_robot_finetune/<run>/<step>
```

For parallel LeHome evaluation, start multiple servers:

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
  --policy.config pi05_lehome_camera_cv_robot_finetune \
  --policy.dir /path/to/openpi/checkpoints/pi05_lehome_camera_cv_robot_finetune/<run>/<step>
```

Install the OpenPI client package into this LeHome environment if evaluating against OpenPI websocket policies requires it:

```bash
uv pip install -e /path/to/openpi/packages/openpi-client
```

## Critic and Rollout Processing

The offline critic side experiment scores candidate action chunks using policy latents, actions, state, and Monte Carlo return targets. A typical pipeline is:

```bash
python -m parallel_eval \
  --headless \
  --enable_cameras \
  --record_episodes \
  --record_policy_latent \
  --policy_type openpi_ws \
  --policy_base_ws_url ws://127.0.0.1 \
  --policy_start_port 8000 \
  --garment_type custom \
  --num_episodes 5 \
  --sim_device cpu \
  --device cpu

python Datasets/OnlineRL/1_extract_inbuilt_step_rewards.py \
  outputs/parallel_eval/<run_id>/recorded_episodes \
  --output-dir Datasets/all_episode_exports/critic_rewards

python Datasets/OnlineRL/2_create_monte_carlo_all_rewarded_episodes.py \
  Datasets/all_episode_exports/critic_rewards \
  --output-dir Datasets/all_episode_exports/critic_mc

python Datasets/OnlineRL/Critic/train_critic.py \
  --config Datasets/OnlineRL/Critic/critic_train_config.example.json
```

For transformer critic variants:

```bash
python Datasets/OnlineRL/TransformerCritic/train_transformer_critic.py \
  --config Datasets/OnlineRL/TransformerCritic/critic_train_config.example.json

python Datasets/OnlineRL/TemporalTransformerCritic/train_critic.py \
  --config Datasets/OnlineRL/TemporalTransformerCritic/critic_train_config.example.json
```

Copy the example JSON config, change dataset paths and `save_dir`, and keep `wandb.enabled` false unless you intentionally configure your own account.

For the full ordered workflow, including PPO rollout collection, PPO actor/value head training, critic inference, CSV export, and utility scripts, see `docs/critic_reranking_ppo.md`.

## Evaluation

Evaluate a local LeRobot checkpoint:

```bash
python -m scripts.eval \
  --policy_type lerobot \
  --policy_path outputs/train/act_top_long/checkpoints/last/pretrained_model \
  --dataset_root Datasets/example/top_long_merged \
  --garment_type top_long \
  --num_episodes 5 \
  --enable_cameras \
  --device cpu
```

Evaluate an OpenPI websocket policy server:

```bash
python -m parallel_eval \
  --headless \
  --policy_type openpi_ws \
  --policy_base_ws_url ws://127.0.0.1 \
  --policy_start_port 8000 \
  --garment_type top_long \
  --max_workers 4 \
  --num_episodes 5 \
  --step_hz 30 \
  --sim_device cpu \
  --enable_cameras \
  --device cpu
```

Evaluate a challenge-style Docker/gRPC policy server:

```bash
docker run --rm --gpus all -p 8080:8080 <your-policy-image:tag>

python -m round2_sim_inference_eval_test \
  --headless \
  --enable_cameras \
  --policy_server_addr localhost:8080 \
  --actions_per_chunk 5 \
  --garment_type top_long \
  --num_episodes 5 \
  --max_steps 600 \
  --step_hz 30 \
  --sim_device cpu \
  --device cpu
```

## Configuration Notes

- `configs/train_*.yaml` define LeRobot baseline features and output directories.
- `scripts/utils/parser.py` defines the common simulation, recording, replay, and eval CLI flags.
- `parallel_eval/main.py` adds worker sharding, OpenPI websocket endpoint assignment, optional rollout recording, resume support, and GPU pinning.
- `round2_sim_inference_eval_test/main.py` mirrors final Docker-policy evaluation and converts between simulator radians and Docker-server degrees by default.
- `Datasets/OnlineRL/*/critic_train_config.example.json` are public templates; edit them for local critic-data paths.
- `Datasets/OnlineRL/PPO_Critic/ppo_train_config.example.json` is the PPO actor/value head template.
- `Datasets/RL/Critic_Model/critic_train_config.example.json` is the legacy image-based critic template.

## Reproducibility Notes

- Run commands from the repository root unless a subdirectory README says otherwise.
- Use `--device cpu` / `--sim_device cpu` for garment simulation stability unless you have validated GPU simulation locally.
- Keep seeds fixed for comparable simulation runs; `parallel_eval` supports `--worker_seeds`.
- Record the exact OpenPI checkpoint, future-latent checkpoint, dataset mixture, normalization/masking settings, and FK/DIK config used for each run.
- Treat `outputs/`, `Datasets/all_episode_exports/`, `Datasets/record/`, and `Assets/` as local runtime state, not source code.

## Verification Commands

These commands check the public code surface without requiring datasets or Isaac assets:

```bash
python -m py_compile scripts/eval.py parallel_eval/main.py round2_sim_inference_eval_test/main.py
python -m py_compile Datasets/add_dataset_weights.py Datasets/stitch_episode_videos.py
python -m py_compile dik_solver_workflow/augment_all_episode_jsons_with_fk_ee.py
python -m py_compile Datasets/OnlineRL/Critic/train_critic.py
python -m py_compile Datasets/OnlineRL/PPO_Critic/train_ppo_heads.py
```

Commands that exercise the full pipeline require external LeHome assets, processed datasets, and a running policy server.

## Citation

If this implementation is useful, cite the [implementation report](https://aarvis.github.io/lehome2026/):

```bibtex
@misc{lehome_future_conditioned_cotraining,
  title = {Future-Conditioned Co-Training for Robotic Garment Folding with Limited Teleoperation Data and No Robot Access},
  author = {Anonymous for public release},
  year = {2026},
  note = {Implementation report: https://aarvis.github.io/lehome2026/}
}
```
