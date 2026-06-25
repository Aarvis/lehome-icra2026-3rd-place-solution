# FK/IK Batch Workflow Examples

Run these commands from the repository root. Replace `Datasets/all_episode_exports/...`
with the local dataset export directory you want to process.

## Add FK End-Effector Fields

```bash
python dik_solver_workflow/augment_all_episode_jsons_with_fk_ee.py \
  --input-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json \
  --output-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_fk_ee \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --fk-quat-order wxyz \
  --overwrite
```

## Write IK-Reconstructed Actions

```bash
python dik_solver_workflow/ik/write_action_from_ik_batch_parallel.py \
  --episodes-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_fk_ee \
  --glob "episode_*.json" \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --pose-quat-order wxyz \
  --line-search-alphas 2,1,0.5,0.25,0.05 \
  --damping 0.1 \
  --alpha 1.0 \
  --max-iters 200 \
  --rot-weight 2 \
  --workers 16 \
  --out-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_action_from_ik
```

## Add Camera-Frame Continuous Pose Features

```bash
python dik_solver_workflow/ik/augment_action_from_ik_and_obs_fk_to_camera_cv.py \
  --input-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_action_from_ik \
  --output-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_camera_cv \
  --glob "episode_*.json" \
  --camera-config-json dik_solver_workflow/output/top_camera_config_runtime_cv.json \
  --overwrite
```

## Plot a Processed Episode

```bash
python dik_solver_workflow/utils/plot_obs_ee_xyz_camera_frame.py \
  --episode-json Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_camera_cv/episode_000000_with_camera_cv.json \
  --out-dir dik_solver_workflow/output/plots_obs_ee_xyz_camera \
  --orientation-repr quat_continuous \
  --overwrite
```
