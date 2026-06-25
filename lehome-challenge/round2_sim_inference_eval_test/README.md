# Round 2 Sim Inference Eval Test

Sequential LeHome simulation eval against a final Round 2 gRPC Docker policy server.

This is for testing the submitted Docker image path, not the OpenPI websocket path.

## Start Policy Docker

```bash
docker run --rm --gpus all -p 8080:8080 <your-policy-image:tag>
```

## Run Eval

From the repository root:

```bash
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

Use a specific garment list:

```bash
python -m round2_sim_inference_eval_test \
  --headless \
  --enable_cameras \
  --policy_server_addr localhost:8080 \
  --actions_per_chunk 5 \
  --garments_csv Top_Long_Unseen_0,Top_Long_Unseen_1 \
  --num_episodes 3 \
  --sim_device cpu \
  --device cpu
```

## Garment Loading

If `--garments_csv` is set, those garment names are evaluated in order.

Otherwise the runner uses the same challenge list files as `parallel_eval`:

```text
Assets/objects/Challenge_Garment/Release/Release_test_list.txt
Assets/objects/Challenge_Garment/Release/Top_Long/Top_Long.txt
Assets/objects/Challenge_Garment/Release/Top_Short/Top_Short.txt
Assets/objects/Challenge_Garment/Release/Pant_Long/Pant_Long.txt
Assets/objects/Challenge_Garment/Release/Pant_Short/Pant_Short.txt
```

## Unit Boundary

The LeHome sim env uses radians. The final Round 2 Docker server boundary uses degrees.

Default behavior:

```text
sim observation.state radians -> degrees -> gRPC Docker
gRPC Docker actions degrees -> radians -> sim env.step(...)
```

This applies to all 12 dimensions. Disable only for debugging:

```bash
--no-convert_sim_rad_to_docker_deg
```

## Outputs

Default output root:

```text
outputs/round2_sim_inference_eval_test/
```

Each run writes:

```text
config.json
worker_index.json
workers/worker_XXX_<garment>.json
workers/worker_XXX_<garment>.log
summary.json
```

Optional recording flags retained from `parallel_eval`:

```bash
--record_episodes
--record_video
--record_all_episodes
--record_fps
--record_output_root
--record_inbuilt_step_rewards
--time-analytics
```

`--record_policy_latent` and `--record_for_ppo_rollout` are intentionally unsupported because the final Round 2 gRPC Docker protocol returns only action chunks.
