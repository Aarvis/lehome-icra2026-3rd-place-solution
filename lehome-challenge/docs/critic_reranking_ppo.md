# Critic Reranking, PPO Critic, and Dataset Creation

This guide documents the LeHome-side data and training pipeline for the critic reranking and PPO-head experiments described in the [implementation report](https://aarvis.github.io/lehome2026/). It assumes OpenPI/pi0.5 model training and serving are handled by the companion OpenPI repository, while this repository handles simulation rollout collection, reward annotation, Monte Carlo targets, critic training, PPO-head training, and evaluation utilities.

Run commands from the `lehome-challenge` repository root unless noted otherwise.

## 0. Inputs and Outputs

Required external inputs:

- LeHome assets under `Assets/`.
- A running OpenPI websocket policy server, usually from the companion OpenPI repo.
- For PPO-head rollout collection, the policy server must return PPO metadata in addition to actions.

Generated local outputs:

```text
outputs/parallel_eval/<run_id>/                         Raw simulation eval run
outputs/parallel_eval/<run_id>/recorded_episodes/       Episode JSONs and chunk JSONs
Datasets/OnlineRL/rollouts_raw/                         Optional copied rollout root
Datasets/OnlineRL/rollouts_rewarded/                    Reward-annotated chunk JSONs
Datasets/OnlineRL/rollouts_mc/                          Monte Carlo target JSONs
outputs/critic/<experiment>/                            Critic checkpoints
outputs/ppo_heads/<experiment>/                         PPO actor/value head checkpoints
```

These paths are ignored by Git.

## 1. Start an OpenPI Policy Server

From the companion OpenPI repository, serve a local checkpoint:

```bash
uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config pi05_lehome_camera_cv_robot_finetune \
  --policy.dir /path/to/openpi/checkpoints/pi05_lehome_camera_cv_robot_finetune/<run>/<step>
```

For multiple workers, serve multiple websocket endpoints:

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

If the checkpoint is hosted remotely, download it first and serve from the local directory. Avoid embedding access tokens in scripts; use `hf auth login` or environment variables managed outside the repository.

## 2. Collect Rollouts for Critic Reranking

Use `parallel_eval` to run the policy in simulation and record chunk-level JSONs with policy latents and inbuilt rewards:

```bash
python -m parallel_eval \
  --headless \
  --enable_cameras \
  --garment_type custom \
  --num_episodes 20 \
  --max_workers 4 \
  --gpu_ids 0,1,2,3 \
  --ramp_up_episode_gate 1 \
  --worker_timeout_sec 86400 \
  --policy_type openpi_ws \
  --policy_base_ws_url ws://127.0.0.1 \
  --policy_start_port 8000 \
  --policy_port_step 1 \
  --step_hz 30 \
  --sim_device cpu \
  --device cpu \
  --record_episodes \
  --record_all_episodes \
  --record_inbuilt_step_rewards \
  --record_policy_latent \
  --time-analytics
```

The chunk JSONs are written under:

```text
outputs/parallel_eval/<run_id>/recorded_episodes/**/episode_*_chunks.json
```

Use fixed seeds when you need exact reproducibility:

```bash
--worker_seeds 42,137,829,2047
```

Use `--use_random_seed` only when intentionally collecting broader stochastic coverage.

## 3. Collect Rollouts for PPO-Head Training

PPO-head training needs extra actor/value metadata from the OpenPI policy response:

```text
ppo.A_final
ppo.base_action
ppo.delta_action
ppo.delta_mean
ppo.delta_std
ppo.old_log_prob
ppo.old_value
ppo.entropy
ppo.correction_scale
ppo.value_coef
ppo.entropy_coef
ppo.delta_coef
ppo.policy_latent
```

When the OpenPI server supports those fields, collect rollouts with:

```bash
python -m parallel_eval \
  --headless \
  --enable_cameras \
  --garment_type custom \
  --num_episodes 20 \
  --max_workers 4 \
  --gpu_ids 0,1,2,3 \
  --ramp_up_episode_gate 1 \
  --worker_timeout_sec 86400 \
  --policy_type openpi_ws \
  --policy_base_ws_url ws://127.0.0.1 \
  --policy_start_port 8000 \
  --policy_port_step 1 \
  --step_hz 30 \
  --sim_device cpu \
  --device cpu \
  --record_for_ppo_rollout \
  --time-analytics
```

`--record_for_ppo_rollout` automatically enables:

```text
--record_episodes
--record_all_episodes
--record_inbuilt_step_rewards
--record_policy_latent
```

If the run fails with a missing PPO metadata error, the OpenPI server is not returning the required PPO fields.

## 4. Add Chunk Rewards

The PPO/chunk path uses `episode_*_chunks.json`. First add per-chunk rewards:

```bash
python Datasets/OnlineRL/1_frame_final_reward_per_chunk_Step.py \
  outputs/parallel_eval/<run_id>/recorded_episodes \
  --output-dir Datasets/OnlineRL/rollouts_rewarded \
  --config Datasets/OnlineRL/config.json \
  --workers 8 \
  --overwrite
```

`Datasets/OnlineRL/config.json` controls:

```json
{
  "step_penalty": -0.01,
  "terminal_success_reward": 1.0,
  "terminal_failure_reward": 0.0,
  "discount_factor": 0.99,
  "reward_key": "reward.total_reward"
}
```

For chunk JSONs, `1_frame_final_reward_per_chunk_Step.py` writes:

```text
reward.step_chunk_penalty
reward.terminal_goal_reward
reward.total_step_reward
```

## 5. Create Monte Carlo Targets

For chunk-level critic and PPO-head training:

```bash
python Datasets/OnlineRL/2_create_monte_carlo_all_rewarded_episodes.py \
  Datasets/OnlineRL/rollouts_rewarded \
  --output-dir Datasets/OnlineRL/rollouts_mc \
  --config Datasets/OnlineRL/config.json \
  --workers 8 \
  --overwrite
```

This creates files named:

```text
episode_*_chunks_with_mc.json
```

Each valid frame receives:

```text
critic.discount_factor
critic.reward_key
critic.return_stride
critic.monte_carlo_return
critic.monte_carlo_contributing_frame_indices
```

## 6. Optional 12D to 16D Camera-CV Conversion

If the critic should train on camera-frame 16D pose state/action fields, convert the chunk JSONs with the OpenPI camera-CV transform:

```bash
python Datasets/OnlineRL/convert_chunk_jsons_to_camera_cv.py \
  --input_root Datasets/OnlineRL/rollouts_mc \
  --output_root Datasets/OnlineRL/rollouts_mc_camera_cv \
  --glob "*_chunks_with_mc.json" \
  --openpi_src /path/to/openpi/src \
  --model_type pi05 \
  --num_workers 8 \
  --overwrite
```

The output adds:

```text
observation_16D_post_IT.state
action_16D_pre_OT
action_16D_pre_OT_horizon.action_<k>
```

Use this converted directory as the critic `episode_json_dir` if your critic configuration expects 16D fields.

## 7. Train the Chunk Critic

Copy and edit the config:

```bash
cp Datasets/OnlineRL/Critic/critic_train_config.example.json \
   Datasets/OnlineRL/Critic/critic_train_config.local.json
```

Set:

```json
{
  "dataset": {
    "episode_json_dir": "../rollouts_mc",
    "target_key": "critic.monte_carlo_return",
    "recursive": true
  },
  "training": {
    "save_dir": "../../../outputs/critic/chunk_mlp"
  }
}
```

Train:

```bash
python Datasets/OnlineRL/Critic/train_critic.py \
  --config Datasets/OnlineRL/Critic/critic_train_config.local.json
```

Transformer variants:

```bash
python Datasets/OnlineRL/TransformerCritic/train_transformer_critic.py \
  --config Datasets/OnlineRL/TransformerCritic/critic_train_config.example.json

python Datasets/OnlineRL/TemporalTransformerCritic/train_critic.py \
  --config Datasets/OnlineRL/TemporalTransformerCritic/critic_train_config.example.json
```

## 8. Run Critic Inference and Export Predictions

Annotate rollout JSONs with estimated returns:

```bash
python Datasets/OnlineRL/Critic/infer_critic.py \
  Datasets/OnlineRL/rollouts_mc \
  --checkpoint outputs/critic/chunk_mlp/best.pt \
  --output-dir Datasets/OnlineRL/rollouts_scored \
  --recursive \
  --overwrite
```

Export per-frame predictions to CSV:

```bash
python Datasets/OnlineRL/export_critic_predictions_csv.py \
  Datasets/OnlineRL/rollouts_mc \
  --checkpoint outputs/critic/chunk_mlp/best.pt \
  --output-csv outputs/critic/chunk_mlp/predictions.csv \
  --batch-size 2048
```

Plot Monte Carlo returns:

```bash
python Datasets/OnlineRL/utils/plot_monte_carlo_returns.py \
  Datasets/OnlineRL/rollouts_mc
```

## 9. Train PPO Actor/Value Heads

PPO heads train from `*_chunks_with_mc.json` files and require the PPO metadata recorded in step 3.

Copy and edit the config:

```bash
cp Datasets/OnlineRL/PPO_Critic/ppo_train_config.example.json \
   Datasets/OnlineRL/PPO_Critic/ppo_train_config.local.json
```

Set at minimum:

```json
{
  "dataset": {
    "episode_json_dir": "../rollouts_mc",
    "return_key": "critic.monte_carlo_return",
    "recursive": true
  },
  "training": {
    "save_dir": "../../../outputs/ppo_heads/default"
  }
}
```

Train:

```bash
python Datasets/OnlineRL/PPO_Critic/train_ppo_heads.py \
  --config Datasets/OnlineRL/PPO_Critic/ppo_train_config.local.json
```

Smoke-test saved heads:

```bash
python Datasets/OnlineRL/PPO_Critic/infer_ppo_heads.py \
  Datasets/OnlineRL/rollouts_mc \
  --checkpoint-dir outputs/ppo_heads/default \
  --max-samples 8
```

Expected checkpoint files:

```text
outputs/ppo_heads/default/actor_head.pt
outputs/ppo_heads/default/value_head.pt
outputs/ppo_heads/default/config.json
```

## 10. Episode-Level Action-Horizon Critic Dataset

For older episode-level JSON exports rather than `parallel_eval` chunk JSONs, use:

```bash
python Datasets/OnlineRL/2_augment_action_horizon_and_add_rewards.py \
  Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_rewards \
  --action-horizon 10 \
  --config Datasets/OnlineRL/config.json \
  --output-dir Datasets/OnlineRL/action_horizon_rewards \
  --overwrite

python Datasets/OnlineRL/3_create_monte_carlo_all_rewarded_episodes.py \
  Datasets/OnlineRL/action_horizon_rewards \
  --config Datasets/OnlineRL/config.json \
  --output-dir Datasets/OnlineRL/action_horizon_mc \
  --overwrite
```

This path is useful for critic experiments over already-exported episode JSONs. It is not the preferred PPO-head path because PPO training expects chunk JSONs with `ppo.*` fields.

## 11. Utility Scripts

Useful helpers:

```text
Datasets/OnlineRL/export_critic_predictions_csv.py
Datasets/OnlineRL/utils/plot_inbuilt_extracted_step_rewards.py
Datasets/OnlineRL/utils/plot_monte_carlo_returns.py
Datasets/OnlineRL/convert_chunk_jsons_to_camera_cv.py
parallel_eval/tail_log.py
```

Tail a worker log:

```bash
python -m parallel_eval.tail_log \
  --run_dir outputs/parallel_eval/<run_id> \
  --worker_id 0 \
  --follow
```

## 12. Legacy Image-Based Critic Path

`Datasets/RL/Critic_Model` is an older image-conditioned critic path. It reads three camera images, robot state, action-horizon chunks, and Monte Carlo return targets. Use it when you want a ConvNeXt image critic rather than the policy-latent OnlineRL critic.

Expected input JSON fields include:

```text
observation.image.top_rgb_frame
observation.image.left_rgb_frame
observation.image.right_rgb_frame
observation.state
action_horizon.action_<k>
critic.monte_carlo_return
```

Create action-horizon and Monte Carlo JSONs first:

```bash
python Datasets/RL/utils/augment_all_episodes_action_horizon.py \
  Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json \
  --action-horizon 10 \
  --overwrite

python Datasets/RL/utils/add_rewards_all_augmented_episodes.py \
  Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json \
  --overwrite

python Datasets/RL/utils/create_monte_carlo_all_rewarded_episodes.py \
  Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json \
  --overwrite
```

These legacy scripts write output beside each input file:

```text
episode_000000.json
episode_000000_AH10.json
episode_000000_AH10_rewards.json
episode_000000_AH10_rewards_with_mc.json
```

If you want outputs in a separate folder, copy the raw JSON subset there first, then run the three scripts on that working directory. If your local script versions expose different flags, run each script with `--help` and keep the same input/output order: action horizon, rewards, Monte Carlo returns.

Train the image critic:

```bash
cp Datasets/RL/Critic_Model/critic_train_config.example.json \
   Datasets/RL/Critic_Model/critic_train_config.local.json

python Datasets/RL/Critic_Model/train_critic.py \
  --config Datasets/RL/Critic_Model/critic_train_config.local.json
```

Useful legacy utilities:

```text
Datasets/RL/Critic_Model/critic_dataset_formatter.py
Datasets/RL/Critic_Model/infer_critic.py
Datasets/RL/Critic_Model/count_critic_dataset_frames.py
Datasets/RL/utils/generate_multi_sample_action_chunks.py
Datasets/RL/utils/summarize_critic_monte_carlo_return_stats.py
Datasets/RL/utils/plot_episode_rewards.py
Datasets/RL/utils/plot_inbuilt_step_rewards.py
Datasets/RL/utils/plot_success_conditions.py
Datasets/RL/utils/plot_monte_carlo_returns.py
Datasets/RL/utils/localize_episode_frame_images.py
```

## 13. Common Failure Modes

- `--record_policy_latent` fails: start the OpenPI server with latent-return support.
- `--record_for_ppo_rollout` fails: the server is not returning PPO actor/value metadata.
- No `*_chunks_with_mc.json` files found: run reward annotation and Monte Carlo creation on the `recorded_episodes` tree first.
- Shape mismatch in critic/PPO dataset: do not mix runs with different action horizon, action dimension, latent dimension, or state representation in one training config unless the loader supports it.
- Simulator instability: use `--sim_device cpu --device cpu` for cloth simulation unless GPU simulation has been validated on the machine.
