# Episode Export Format

`demo.py` converts predicted left/right wrist trajectories into a LeHome-style episode list.

Each JSON file is written to:

```text
output/<expname>/camera_pose/**/episode_<sequence_name>.json
```

Each element in the exported list corresponds to one frame and contains:

- metadata fields such as `garment_name`, `dataset_name`, `timestamp`, and `frame_index`
- `observation.state`: a 16D camera-frame state vector
- `action`: the next-frame 16D camera-frame state vector
- optional image-path placeholders set to `null` in this release

## 16D State Layout

The exported state is:

```text
[
  left_x, left_y, left_z,
  left_qw, left_qx, left_qy, left_qz,
  left_pad,
  right_x, right_y, right_z,
  right_qw, right_qx, right_qy, right_qz,
  right_pad
]
```

If one hand is missing for a frame, that side is filled with zeros except for the quaternion scalar term:

```text
[0, 0, 0, 1, 0, 0, 0, 0]
```

## Per-Side Raw Fields

Before the 16D flattening step, the exporter also computes per-side camera-frame fields:

- `wrist_translation_cam`
- `mano_root_translation_cam`
- `global_orient_cam_matrix`
- `global_orient_cam_axis_angle`
- `global_orient_cam_euler_xyz_deg`
- `global_orient_cam_quat_wxyz`

Quaternion signs are post-processed across time to keep them continuous and avoid frame-to-frame sign flips.
