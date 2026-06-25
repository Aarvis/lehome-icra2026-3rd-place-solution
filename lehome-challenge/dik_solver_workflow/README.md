# DIK Solver Workflow

This directory contains a complete URDF/USD comparison -> FK reconstruction -> replay -> IK validation pipeline.

Scripts covered in this README:
- `compare_so101_models.py`
- `build_fk_from_usd_common.py`
- `replay_episode_actions_to_ee.py`
- `replay_episode_actions_to_sim_ee.py`
- `augment_episode_jsons_with_fk_ee.py`
- `compare_ee_replay_errors.py`
- `ik/compute_jacobian_from_fk.py`
- `ik/dls_ik_solver.py`
- `ik/check_dls_ik_self_consistency.py`
- `ik/write_action_from_ik.py`

## Prerequisites

Run from repository root:

```bash
cd lehome-challenge
```


```bash
cd ~/LEHOME/lehome-challenge
```

```bash
# Ensure this folder is writable by your user
sudo chown -R "$(id -un)":"$(id -gn)" dik_solver_workflow
```

Optional non-Isaac venv (for URDF/USD parse + FK tools):

```bash
cd ~/LEHOME/lehome-challenge/dik_solver_workflow
rm -rf .venv_usd
uv venv .venv_usd --python 3.10 --no-project
uv pip install --python .venv_usd/bin/python usd-core numpy
source .venv_usd/bin/activate
```


Non-Isaac scripts can run in a normal Python environment with `numpy` (+ `usd-core` for USD parsing).

`replay_episode_actions_to_sim_ee.py` requires Isaac Sim / Isaac Lab runtime.

## Path Conventions

When `--project-root` exists, its default is repository root (`lehome-challenge`).

Common default outputs are under:

```text
dik_solver_workflow/output/
```

## 1) `compare_so101_models.py`

Purpose: compare URDF vs USD kinematics and generate common-format JSON reports.

| Argument | Required | Default | Example value |
|---|---|---|---|
| `--project-root` | No | repo root | `--project-root .` |
| `--urdf` | No | `<project-root>/Assets/robots/so101_new_calib.urdf` | `--urdf Assets/robots/so101_new_calib.urdf` |
| `--usd` | No | `<project-root>/Assets/robots/lerobot/so101_follower_good.usd` | `--usd Assets/robots/lerobot/so101_follower_good.usd` |
| `--task-cfg` | No | `<project-root>/source/lehome/lehome/tasks/bedroom/garment_bi_cfg_v2.py` | `--task-cfg source/lehome/lehome/tasks/bedroom/garment_bi_cfg_v2.py` |
| `--out-dir` | No | `<project-root>/dik_solver_workflow/output` | `--out-dir dik_solver_workflow/output` |

Example:

```bash
python dik_solver_workflow/compare_so101_models.py \
  --project-root . \
  --out-dir dik_solver_workflow/output
```

## 2) `build_fk_from_usd_common.py`

Purpose: build FK payload (`fk_from_usd_common*.json`) from `usd_common.json` + `bimanual_bases_common.json`.

| Argument | Required | Default | Example value |
|---|---|---|---|
| `--project-root` | No | repo root | `--project-root .` |
| `--usd-common` | No | `<project-root>/dik_solver_workflow/output/usd_common.json` | `--usd-common dik_solver_workflow/output/usd_common.json` |
| `--bimanual-bases` | No | `<project-root>/dik_solver_workflow/output/bimanual_bases_common.json` | `--bimanual-bases dik_solver_workflow/output/bimanual_bases_common.json` |
| `--ee-link-name` | No | `gripper` | `--ee-link-name jaw` |
| `--out` | No | `<project-root>/dik_solver_workflow/output/fk_from_usd_common.json` | `--out dik_solver_workflow/output/fk_from_usd_common_jaw.json` |

Example:

```bash
python dik_solver_workflow/build_fk_from_usd_common.py \
  --ee-link-name gripper \
  --out dik_solver_workflow/output/fk_from_usd_common.json
```

## 3) `replay_episode_actions_to_ee.py`

Purpose: replay `observation.state` and compute offline FK EE pose per frame.

| Argument | Required | Default | Example value |
|---|---|---|---|
| `--project-root` | No | repo root | `--project-root .` |
| `--episode-json` | No | `<project-root>/Datasets/episode_200.json` | `--episode-json Datasets/episode_200.json` |
| `--fk-json` | No | `<project-root>/dik_solver_workflow/output/fk_from_usd_common.json` | `--fk-json dik_solver_workflow/output/fk_from_usd_common.json` |
| `--state-unit` | No | `rad` | `--state-unit deg` |
| `--dataset-joint-order` | No | `shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` | `--dataset-joint-order shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` |
| `--fk-quat-order` | No | `wxyz` | `--fk-quat-order xyzw` |
| `--out` | No | `<project-root>/dik_solver_workflow/output/episode_200_replay_ee.json` | `--out dik_solver_workflow/output/episode_200_replay_ee.json` |

Example:

```bash
python dik_solver_workflow/replay_episode_actions_to_ee.py \
  --project-root . \
  --state-unit rad \
  --fk-quat-order wxyz
```

## 4) `replay_episode_actions_to_sim_ee.py`

Purpose: replay frames in Isaac Sim and append:
- FK EE from `observation.state`
- FK EE from `action` (`action.ee_pose_fk.*`)
- direct simulator EE readout (`observation.ee_pose_sim.*`)

Note: this script also inherits Isaac `AppLauncher` arguments (for example `--headless`, `--device cuda:0`).

| Argument | Required | Default | Example value |
|---|---|---|---|
| `--task` | No | `LeHome-BiSO101-Direct-Garment-v2` | `--task LeHome-BiSO101-Direct-Garment-v2` |
| `--episode-json` | No | `Datasets/episode_200.json` | `--episode-json Datasets/episode_200.json` |
| `--action-key` | No | `action` | `--action-key action` |
| `--state-key` | No | `observation.state` | `--state-key observation.state` |
| `--fk-json` | No | `dik_solver_workflow/output/fk_from_usd_common.json` | `--fk-json dik_solver_workflow/output/fk_from_usd_common.json` |
| `--state-unit` | No | `rad` | `--state-unit deg` |
| `--dataset-joint-order` | No | `shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` | `--dataset-joint-order shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` |
| `--fk-quat-order` | No | `wxyz` | `--fk-quat-order xyzw` |
| `--sim-quat-order-in` | No | `wxyz` | `--sim-quat-order-in wxyz` |
| `--sim-quat-order-out` | No | `wxyz` | `--sim-quat-order-out xyzw` |
| `--start-frame` | No | `0` | `--start-frame 50` |
| `--end-frame` | No | `None` | `--end-frame 250` |
| `--step-hz` | No | `60` | `--step-hz 30` |
| `--task-description` | No | `fold the garment on the table` | `--task-description "fold the shirt"` |
| `--garment-name` | No | `Top_Long_Seen_0` | `--garment-name Top_Long_Seen_0` |
| `--garment-version` | No | `Release` | `--garment-version Release` |
| `--garment-cfg-base-path` | No | `Assets/objects/Challenge_Garment` | `--garment-cfg-base-path Assets/objects/Challenge_Garment` |
| `--particle-cfg-path` | No | `source/lehome/lehome/tasks/bedroom/config_file/particle_garment_cfg.yaml` | `--particle-cfg-path source/lehome/lehome/tasks/bedroom/config_file/particle_garment_cfg.yaml` |
| `--object-initial-pose` | No | `None` | `--object-initial-pose 0.0,0.0,0.7,0.0,0.0,0.0` |
| `--ee-body-name` | No | `gripper` | `--ee-body-name jaw` |
| `--out-json` | No | `dik_solver_workflow/output/episode_200_with_sim_ee.json` | `--out-json dik_solver_workflow/output/episode_200_with_sim_ee.json` |
| `--allow-pip-pxr` | No | `False` | `--allow-pip-pxr` |

Example:

```bash
python dik_solver_workflow/replay_episode_actions_to_sim_ee.py \
  --episode-json Datasets/episode_200.json \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --fk-quat-order wxyz \
  --sim-quat-order-in wxyz \
  --sim-quat-order-out wxyz \
  --ee-body-name gripper \
  --out-json dik_solver_workflow/output/episode_200_with_sim_ee.json \
  --device cpu
```

## 5) `compare_ee_replay_errors.py`

Purpose: compare two replay outputs and compute per-dimension pose/quaternion/gripper error stats.

| Argument | Required | Default | Example value |
|---|---|---|---|
| `--computed-json` | No | `dik_solver_workflow/output/episode_200_replay_ee.json` | `--computed-json dik_solver_workflow/output/episode_200_replay_ee.json` |
| `--sim-json` | No | `dik_solver_workflow/output/episode_200_with_sim_ee.json` | `--sim-json dik_solver_workflow/output/episode_200_with_sim_ee.json` |
| `--out-json` | No | `dik_solver_workflow/output/episode_200_ee_error_stats.json` | `--out-json dik_solver_workflow/output/episode_200_ee_error_stats.json` |
| `--out-csv` | No | `dik_solver_workflow/output/episode_200_ee_error_stats.csv` | `--out-csv dik_solver_workflow/output/episode_200_ee_error_stats.csv` |
| `--mode-decimals` | No | `6` | `--mode-decimals 5` |
| `--computed-quat-order` | No | `auto` | `--computed-quat-order wxyz` |
| `--sim-quat-order` | No | `auto` | `--sim-quat-order wxyz` |
| `--target-quat-order` | No | `wxyz` | `--target-quat-order xyzw` |
| `--computed-source` | No | `auto` | `--computed-source fk` |
| `--sim-source` | No | `auto` | `--sim-source sim` |

Example:

```bash
python dik_solver_workflow/compare_ee_replay_errors.py \
  --computed-json dik_solver_workflow/output/episode_200_replay_ee.json \
  --sim-json dik_solver_workflow/output/episode_200_with_sim_ee.json \
  --target-quat-order wxyz
```

## 6) `ik/compute_jacobian_from_fk.py`

Purpose: compute geometric Jacobian directly from FK JSON (no simulator state needed).

| Argument | Required | Default | Example value |
|---|---|---|---|
| `--project-root` | No | repo root | `--project-root .` |
| `--fk-json` | No | `<project-root>/dik_solver_workflow/output/fk_from_usd_common.json` | `--fk-json dik_solver_workflow/output/fk_from_usd_common.json` |
| `--arm` | No | `both` | `--arm left` |
| `--left-q` | No | zeros if no `--state` | `--left-q -1.2,-1.7,1.5,1.0,-0.08` |
| `--right-q` | No | zeros if no `--state` | `--right-q 1.2,-1.7,1.5,1.0,-0.08` |
| `--state` | No | `None` | `--state -1.2,-1.7,1.5,1.0,-0.08,-0.01,1.2,-1.7,1.5,1.0,-0.08,-0.01` |
| `--dataset-joint-order` | No | `shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` | `--dataset-joint-order shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` |
| `--state-unit` | No | `rad` | `--state-unit deg` |
| `--out` | No | print to stdout | `--out dik_solver_workflow/output/jacobian_from_fk_example.json` |

Example:

```bash
python dik_solver_workflow/ik/compute_jacobian_from_fk.py \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --arm both \
  --state -1.2,-1.7,1.5,1.0,-0.08,-0.01,1.2,-1.7,1.5,1.0,-0.08,-0.01 \
  --state-unit rad \
  --out dik_solver_workflow/output/jacobian_from_fk_example.json
```

## 7) `ik/dls_ik_solver.py`

Purpose: run DLS IK for one arm to reach one target pose.

Required arguments:
- `--arm` (`left` or `right`)
- `--target-pose` (`x,y,z,q0,q1,q2,q3`; order set by `--target-quat-order`)

| Argument | Required | Default | Example value |
|---|---|---|---|
| `--project-root` | No | repo root | `--project-root .` |
| `--fk-json` | No | `<project-root>/dik_solver_workflow/output/fk_from_usd_common.json` | `--fk-json dik_solver_workflow/output/fk_from_usd_common.json` |
| `--arm` | Yes | None | `--arm left` |
| `--target-pose` | Yes | None | `--target-pose -0.37,-0.20,0.65,0.68,-0.11,0.41,0.60` |
| `--target-quat-order` | No | `wxyz` | `--target-quat-order xyzw` |
| `--q-init` | No | `None` | `--q-init -1.2,-1.7,1.5,1.0,-0.08` |
| `--state` | No | `None` | `--state -1.2,-1.7,1.5,1.0,-0.08,-0.01,1.2,-1.7,1.5,1.0,-0.08,-0.01` |
| `--dataset-joint-order` | No | `shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` | `--dataset-joint-order shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` |
| `--state-unit` | No | `rad` | `--state-unit deg` |
| `--damping` | No | `0.03` | `--damping 0.05` |
| `--alpha` | No | `1.0` | `--alpha 1.0` |
| `--line-search-alphas` | No | `1,0.5,0.25,0.05,1.5,2` | `--line-search-alphas 1,0.5,0.25,0.05,1.5,2` |
| `--fallback-tol-factor` | No | `1.1` | `--fallback-tol-factor 1.2` |
| `--pos-weight` | No | `1.0` | `--pos-weight 1.0` |
| `--rot-weight` | No | `1.0` | `--rot-weight 1.0` |
| `--max-iters` | No | `100` | `--max-iters 150` |
| `--tol-pos-m` | No | `1e-4` | `--tol-pos-m 1e-4` |
| `--tol-rot-deg` | No | `0.2` | `--tol-rot-deg 0.2` |
| `--max-step-norm` | No | `0.2` | `--max-step-norm 0.15` |
| `--no-enforce-limits` | No | `False` | `--no-enforce-limits` |
| `--out` | No | print to stdout | `--out dik_solver_workflow/output/dls_ik_left_example.json` |

Example:

```bash
python dik_solver_workflow/ik/dls_ik_solver.py \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --arm left \
  --q-init -1.2,-1.7,1.5,1.0,-0.08 \
  --target-pose -0.37,-0.20,0.65,0.68,-0.11,0.41,0.60 \
  --target-quat-order wxyz \
  --damping 0.03 \
  --alpha 1.0 \
  --line-search-alphas 1,0.5,0.25,0.05,1.5,2 \
  --fallback-tol-factor 1.1 \
  --out dik_solver_workflow/output/dls_ik_left_example.json
```

## 8) `ik/check_dls_ik_self_consistency.py`

Purpose: frame-wise IK self-check:
- start from `q_t` (`observation.state`)
- target `x_{t+1}` from `action.ee_pose_fk.*`
- solve IK -> `q_hat`
- compare `q_hat` against action joints

| Argument | Required | Default | Example value |
|---|---|---|---|
| `--project-root` | No | repo root | `--project-root .` |
| `--episode-json` | No | `<project-root>/dik_solver_workflow/output/episode_200_with_sim_ee_jaw_wxyz.json` | `--episode-json dik_solver_workflow/output/episode_200_with_sim_ee.json` |
| `--fk-json` | No | `<project-root>/dik_solver_workflow/output/fk_from_usd_common_jaw.json` | `--fk-json dik_solver_workflow/output/fk_from_usd_common.json` |
| `--state-key` | No | `observation.state` | `--state-key observation.state` |
| `--action-key` | No | `action` | `--action-key action` |
| `--state-unit` | No | `rad` | `--state-unit deg` |
| `--dataset-joint-order` | No | `shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` | `--dataset-joint-order shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` |
| `--pose-quat-order` | No | `wxyz` | `--pose-quat-order xyzw` |
| `--damping` | No | `0.03` | `--damping 0.05` |
| `--alpha` | No | `1.0` | `--alpha 1.0` |
| `--pos-weight` | No | `1.0` | `--pos-weight 1.0` |
| `--rot-weight` | No | `1.0` | `--rot-weight 1.0` |
| `--max-iters` | No | `100` | `--max-iters 80` |
| `--tol-pos-m` | No | `1e-4` | `--tol-pos-m 1e-4` |
| `--tol-rot-deg` | No | `0.2` | `--tol-rot-deg 0.2` |
| `--max-step-norm` | No | `0.2` | `--max-step-norm 0.2` |
| `--no-enforce-limits` | No | `False` | `--no-enforce-limits` |
| `--out-json` | No | `<project-root>/dik_solver_workflow/output/ik_self_consistency_stats.json` | `--out-json dik_solver_workflow/output/ik_self_consistency_stats.json` |

Example:

```bash
python dik_solver_workflow/ik/check_dls_ik_self_consistency.py \
  --episode-json dik_solver_workflow/output/episode_200_with_sim_ee.json \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --pose-quat-order wxyz \
  --damping 0.05 \
  --alpha 1.0 \
  --max-iters 50 \
  --out-json dik_solver_workflow/output/ik_self_consistency_stats_episode_200_2.json
```

## 9) `ik/write_action_from_ik.py`

Purpose: same frame-wise IK setup as self-consistency check, but writes IK-predicted action joints into each frame:
- input start joints: `observation.state` at frame `t`
- target EE pose: `action.ee_pose_fk.left/right` at frame `t`
- solved next joints: `action.from_ik.left/right` (and combined `action.from_ik`)

Written fields per frame:
- `action.from_ik.left` (6D, per-arm order from `--dataset-joint-order`)
- `action.from_ik.right` (6D)
- `action.from_ik` (12D = left + right)
- `action.from_ik_chain.left` (5D, IK chain only)
- `action.from_ik_chain.right` (5D, IK chain only)

| Argument | Required | Default | Example value |
|---|---|---|---|
| `--project-root` | No | repo root | `--project-root .` |
| `--episode-json` | No | `<project-root>/dik_solver_workflow/output/episode_200_with_sim_ee_jaw_wxyz.json` | `--episode-json dik_solver_workflow/output/episode_69_with_sim_ee.json` |
| `--fk-json` | No | `<project-root>/dik_solver_workflow/output/fk_from_usd_common_jaw.json` | `--fk-json dik_solver_workflow/output/fk_from_usd_common.json` |
| `--state-key` | No | `observation.state` | `--state-key observation.state` |
| `--action-key` | No | `action` | `--action-key action` |
| `--state-unit` | No | `rad` | `--state-unit deg` |
| `--dataset-joint-order` | No | `shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` | `--dataset-joint-order shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` |
| `--pose-quat-order` | No | `wxyz` | `--pose-quat-order xyzw` |
| `--damping` | No | `0.03` | `--damping 0.05` |
| `--alpha` | No | `1.0` | `--alpha 1.0` |
| `--line-search-alphas` | No | `1,0.5,0.25,0.05,1.5,2` | `--line-search-alphas 1,0.5,0.25,0.05,1.5,2` |
| `--fallback-tol-factor` | No | `1.1` | `--fallback-tol-factor 1.2` |
| `--pos-weight` | No | `1.0` | `--pos-weight 1.0` |
| `--rot-weight` | No | `1.0` | `--rot-weight 1.0` |
| `--max-iters` | No | `80` | `--max-iters 80` |
| `--tol-pos-m` | No | `1e-4` | `--tol-pos-m 1e-4` |
| `--tol-rot-deg` | No | `0.2` | `--tol-rot-deg 0.2` |
| `--max-step-norm` | No | `0.2` | `--max-step-norm 0.2` |
| `--no-enforce-limits` | No | `False` | `--no-enforce-limits` |
| `--out-json` | No | `<episode-stem>_with_action_from_ik.json` | `--out-json dik_solver_workflow/output/episode_69_with_action_from_ik.json` |
| `--out-stats-json` | No | `None` | `--out-stats-json dik_solver_workflow/output/episode_69_action_from_ik_stats.json` |

Example:

```bash
python dik_solver_workflow/ik/write_action_from_ik.py \
  --episode-json dik_solver_workflow/output/episode_200_with_sim_ee.json \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --pose-quat-order wxyz \
  --damping 0.05 \
  --alpha 1.0 \
  --line-search-alphas 1,0.5,0.25,0.05,1.5,2 \
  --max-iters 50 \
  --out-json dik_solver_workflow/output/episode_200_with_action_from_ik.json \
  --out-stats-json dik_solver_workflow/output/episode_200_action_from_ik_stats.json
```

## 10) `augment_episode_jsons_with_fk_ee.py`

Purpose: offline augmentation for one or more episode JSON files (same format as `Datasets/episode_200.json`) by adding FK-only EE fields per frame, without Isaac replay or sim reads.

Per frame `t`, this script computes:
- `observation.ee_pose_fk_state.*` from `observation.state[t]`
- `action.ee_pose_fk.*` from `action[t]`

It does not use simulator values and does not step time forward.

| Argument | Required | Default | Example value |
|---|---|---|---|
| `--project-root` | No | repo root | `--project-root .` |
| `--episode-jsons` | Yes | None | `--episode-jsons Datasets/episode_200.json Datasets/episode_201.json` |
| `--fk-json` | No | `<project-root>/dik_solver_workflow/output/fk_from_usd_common.json` | `--fk-json dik_solver_workflow/output/fk_from_usd_common.json` |
| `--action-key` | No | `action` | `--action-key action` |
| `--state-key` | No | `observation.state` | `--state-key observation.state` |
| `--state-unit` | No | `rad` | `--state-unit deg` |
| `--dataset-joint-order` | No | `shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` | `--dataset-joint-order shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper` |
| `--fk-quat-order` | No | `wxyz` | `--fk-quat-order xyzw` |
| `--out-dir` | No | `<project-root>/dik_solver_workflow/output/episodes_with_fk_ee` | `--out-dir dik_solver_workflow/output/episodes_with_fk_ee` |
| `--overwrite` | No | `False` | `--overwrite` |

Example:

```bash
python dik_solver_workflow/augment_episode_jsons_with_fk_ee.py \
  --episode-jsons Datasets/episode_200.json \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --fk-quat-order wxyz \
  --out-dir dik_solver_workflow/output/episode_200_with_fk_ee \
  --overwrite
```

### Added Fields: Dimensions, Units, Meaning

All added EE poses are in **world frame**.
If `--state-unit deg` is used, input joint values are converted to radians before FK; output gripper values are still radians.

`pose8` convention used by added per-arm fields:
- shape: `(8,)`
- index meaning:
  - `[0]`: `x` in meters
  - `[1]`: `y` in meters
  - `[2]`: `z` in meters
  - `[3:7]`: quaternion (`q0..q3`) in order set by `--fk-quat-order`
  - `[7]`: gripper joint value in radians

Quaternion order details:
- if `--fk-quat-order wxyz`: `[3]=w, [4]=x, [5]=y, [6]=z`
- if `--fk-quat-order xyzw`: `[3]=x, [4]=y, [5]=z, [6]=w`

Added keys:
- `observation.ee_pose_fk_state.left`
  - shape: `(8,)`
  - source: FK from left-arm part of `observation.state[t]`
- `observation.ee_pose_fk_state.right`
  - shape: `(8,)`
  - source: FK from right-arm part of `observation.state[t]`
- `observation.ee_pose_fk_state`
  - shape: `(16,)`
  - value: concatenation `[left_pose8, right_pose8]`
- `action.ee_pose_fk.left`
  - shape: `(8,)`
  - source: FK from left-arm part of `action[t]`
- `action.ee_pose_fk.right`
  - shape: `(8,)`
  - source: FK from right-arm part of `action[t]`
- `action.ee_pose_fk`
  - shape: `(16,)`
  - value: concatenation `[left_pose8, right_pose8]`

Metric interpretation when consuming these fields:
- Position metric: Euclidean distance on `[x,y,z]` in meters.
- Orientation metric: angular distance from quaternion part (`q0..q3`) after handling the chosen quaternion order.
- Gripper metric: scalar joint difference in radians.

If the input episode JSON top-level is an object with `frames`, the script also writes `fk_ee_append_meta` with provenance and the list of added keys.

## Typical End-to-End Sequence

```bash
python dik_solver_workflow/compare_so101_models.py --project-root .
python dik_solver_workflow/build_fk_from_usd_common.py --project-root .
python dik_solver_workflow/replay_episode_actions_to_ee.py --project-root .
python dik_solver_workflow/augment_episode_jsons_with_fk_ee.py --episode-jsons Datasets/episode_200.json
# Run replay_episode_actions_to_sim_ee.py inside Isaac environment
python dik_solver_workflow/compare_ee_replay_errors.py
python dik_solver_workflow/ik/compute_jacobian_from_fk.py --arm both
python dik_solver_workflow/ik/dls_ik_solver.py --arm left --target-pose -0.37,-0.20,0.65,0.68,-0.11,0.41,0.60
python dik_solver_workflow/ik/check_dls_ik_self_consistency.py
python dik_solver_workflow/ik/write_action_from_ik.py
```



python -m scripts.dataset_sim replay_json \
  --episode_json Datasets/episode_200.json \
  --action_key action \
  --task LeHome-BiSO101-Direct-Garment-v2 \
  --garment_name Top_Long_Seen_8 \
  --device cpu \
  --step_hz 30


python -m scripts.dataset_sim replay_json \
  --episode_json Datasets/episode_200_with_action_from_ik.json \
  --action_key action.from_ik \
  --task LeHome-BiSO101-Direct-Garment-v2 \
  --garment_name Top_Long_Seen_8 \
  --device cpu \
  --step_hz 30


  python dik_solver_workflow/augment_all_episode_jsons_with_fk_ee.py \
  --input-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json \
  --output-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_fk_ee \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --fk-quat-order wxyz \
  --overwrite


  python dik_solver_workflow/ik/check_dls_ik_self_consistency_batch.py \
  --episodes-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_fk_ee \
  --glob episode_*.json \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --line-search-alphas 2,1,0.5,0.25,0.05
  --pose-quat-order wxyz \
  --damping 0.05 \
  --rot-weighr 2 \
  --alpha 1.0 \
  --max-iters 80 \
  --out-json dik_solver_workflow/output/ik_self_consistency_batch_stats.json


python dik_solver_workflow/ik/check_dls_ik_self_consistency_batch_parallel.py \
  --episodes-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_fk_ee \
  --glob 'episode_*.json' \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --pose-quat-order wxyz \
  --line-search-alphas 2,1,0.5,0.25,0.05 \
  --damping 0.05 \
  --alpha 1.0 \
  --max-iters 80 \
  --rot-weight 2 \
  --workers 32 \
  --out-json dik_solver_workflow/output/ik_self_consistency_batch_stats_parallel.json



python dik_solver_workflow/ik/check_dls_ik_self_consistency_batch_parallel.py   --episodes-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_fk_ee   --glob 'episode_*.json'   --fk-json dik_solver_workflow/output/fk_from_usd_common.json   --state-unit rad   --pose-quat-order wxyz   --line-search-alphas 2,1,0.5,0.25,0.05   --damping 0.05   --alpha 1.0   --max-iters 100   --rot-weight 3   --workers 36   --out-json dik_solver_workflow/output/ik_self_consistency_batch_stats_parallel.json


python dik_solver_workflow/ik/write_action_from_ik_batch_parallel.py \
  --episodes-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_fk_ee \
  --glob 'episode_*.json' \
  --fk-json dik_solver_workflow/output/fk_from_usd_common.json \
  --state-unit rad \
  --pose-quat-order wxyz \
  --line-search-alphas 2,1,0.5,0.25,0.05 \
  --damping 0.1 \
  --alpha 1.0 \
  --max-iters 200 \
  --rot-weight 2 \
  --workers 36 \
  --out-dir Datasets/all_episode_exports/four_types_merged/chunk-000__file-000/json_with_action_from_ik \
  --out-stats-json dik_solver_workflow/output/write_action_from_ik_batch_parallel_stats.json


