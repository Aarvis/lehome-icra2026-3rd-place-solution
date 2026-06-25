from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from tqdm import tqdm


def _default_openpi_src() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "openpi" / "src"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively convert OnlineRL chunk JSON files from 12D LeHome joint space to "
            "16D camera-CV space using openpi.policies.lehome_camera_cv_policy.LehomeCameraCVInputs."
        )
    )
    parser.add_argument(
        "--input_root",
        type=str,
        required=True,
        help="Root directory to scan recursively for chunk JSON files.",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="Root directory where converted JSON files will be written.",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="*_chunks_with_mc.json",
        help="Recursive glob pattern relative to input_root. Default: *_chunks_with_mc.json",
    )
    parser.add_argument(
        "--openpi_src",
        type=str,
        default=str(_default_openpi_src()),
        help="Path to openpi/src so the script can import camera-CV transforms.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="pi05",
        choices=["pi0", "pi0_fast", "pi05"],
        help="OpenPI model type for LehomeCameraCVInputs. Default: pi05",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite output files if they already exist.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of files to process in parallel. Default: 1",
    )
    return parser.parse_args()


def _policy_data_dir(openpi_src: Path) -> Path:
    return openpi_src.resolve() / "openpi" / "policies" / "lehome_camera_cv"


def _load_camera_cv_runtime(openpi_src: Path):
    openpi_src = openpi_src.resolve()
    if not openpi_src.exists():
        raise FileNotFoundError(f"openpi src path not found: {openpi_src}")
    if str(openpi_src) not in sys.path:
        sys.path.insert(0, str(openpi_src))

    from openpi.policies.lehome_camera_cv.fk_camera_transform import get_transformer_cached

    return get_transformer_cached


def _dummy_images() -> dict[str, np.ndarray]:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    return {
        "observation/top_rgb": image,
        "observation/left_rgb": image,
        "observation/right_rgb": image,
    }


def _canonicalize_quaternion(
    quat: np.ndarray,
    *,
    quat_order: str,
    ref_quat: np.ndarray | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(4).copy()
    if ref_quat is not None:
        ref = np.asarray(ref_quat, dtype=np.float64).reshape(4)
        if float(np.linalg.norm(q)) > eps and float(np.linalg.norm(ref)) > eps and float(np.dot(q, ref)) < 0.0:
            q = -q
        return q

    scalar_idx = 0 if quat_order == "wxyz" else 3
    if q[scalar_idx] < -eps:
        return -q
    if abs(float(q[scalar_idx])) <= eps:
        for value in q:
            if abs(float(value)) <= eps:
                continue
            if float(value) < 0.0:
                return -q
            break
    return q


def _canonicalize_pose8_quaternion(
    pose8: np.ndarray,
    *,
    quat_order: str,
    ref_pose8: np.ndarray | None = None,
) -> np.ndarray:
    pose = np.asarray(pose8, dtype=np.float64).reshape(8).copy()
    ref_quat = None if ref_pose8 is None else np.asarray(ref_pose8, dtype=np.float64).reshape(8)[3:7]
    pose[3:7] = _canonicalize_quaternion(pose[3:7], quat_order=quat_order, ref_quat=ref_quat)
    return pose


def _canonicalize_pose16_quaternions(
    pose16: np.ndarray,
    *,
    quat_order: str,
    ref_pose16: np.ndarray | None = None,
) -> np.ndarray:
    pose = np.asarray(pose16, dtype=np.float64).reshape(16).copy()
    ref = None if ref_pose16 is None else np.asarray(ref_pose16, dtype=np.float64).reshape(16)
    pose[:8] = _canonicalize_pose8_quaternion(
        pose[:8],
        quat_order=quat_order,
        ref_pose8=None if ref is None else ref[:8],
    )
    pose[8:16] = _canonicalize_pose8_quaternion(
        pose[8:16],
        quat_order=quat_order,
        ref_pose8=None if ref is None else ref[8:16],
    )
    return pose


def _canonicalize_pose16_sequence(
    pose16_seq: np.ndarray,
    *,
    quat_order: str,
    initial_ref_pose16: np.ndarray | None = None,
) -> np.ndarray:
    seq = np.asarray(pose16_seq, dtype=np.float64)
    if seq.ndim != 2 or seq.shape[1] != 16:
        raise ValueError(f"Expected pose16 sequence with shape (T,16), got {seq.shape}")
    out = seq.copy()
    prev = None if initial_ref_pose16 is None else _canonicalize_pose16_quaternions(
        initial_ref_pose16,
        quat_order=quat_order,
    )
    for i in range(out.shape[0]):
        out[i] = _canonicalize_pose16_quaternions(out[i], quat_order=quat_order, ref_pose16=prev)
        prev = out[i]
    return out


def _collect_horizon_actions(row: dict[str, Any]) -> list[np.ndarray]:
    horizon = int(row.get("action_horizon", 0) or 0)
    actions: list[np.ndarray] = []
    if horizon > 0:
        for i in range(horizon):
            key = f"action_horizon.action_{i}"
            if key not in row:
                raise KeyError(f"Missing expected action horizon key: {key}")
            action_i = np.asarray(row[key], dtype=np.float32).reshape(-1)
            if action_i.size != 12:
                raise ValueError(f"Expected 12D {key}, got shape {action_i.shape}")
            actions.append(action_i)
        return actions

    if "action" not in row:
        raise KeyError("Row has neither action_horizon entries nor action field.")
    action = np.asarray(row["action"], dtype=np.float32).reshape(-1)
    if action.size != 12:
        raise ValueError(f"Expected 12D action, got shape {action.shape}")
    return [action]


def _convert_row(
    row: dict[str, Any],
    *,
    payload_prompt: str,
    transformer: Any,
    base_images: dict[str, np.ndarray],
    quat_order: str,
) -> dict[str, Any]:
    state12 = np.asarray(row["observation.state"], dtype=np.float32).reshape(-1)
    if state12.size != 12:
        raise ValueError(f"Expected observation.state 12D, got shape {state12.shape}")

    horizon_actions = _collect_horizon_actions(row)
    actions12 = np.stack(horizon_actions, axis=0).astype(np.float32)

    state16 = _canonicalize_pose16_quaternions(
        transformer.state12_to_camera_pose16(state12.astype(np.float64)),
        quat_order=quat_order,
    ).astype(np.float32)
    actions16 = _canonicalize_pose16_sequence(
        np.stack(
            [transformer.state12_to_camera_pose16(action.astype(np.float64)) for action in actions12],
            axis=0,
        ),
        quat_order=quat_order,
        initial_ref_pose16=state16,
    ).astype(np.float32)

    if state16.size != 16:
        raise ValueError(f"Expected converted state to be 16D, got shape {state16.shape}")
    if actions16.ndim != 2 or actions16.shape[1] != 16:
        raise ValueError(f"Expected converted actions shape (T,16), got {actions16.shape}")

    out = dict(row)
    out["observation_16D_post_IT.state"] = state16.tolist()
    out["action_16D_pre_OT"] = actions16[0].tolist()
    out["action_16D_pre_OT_horizon"] = int(actions16.shape[0])
    for i in range(actions16.shape[0]):
        out[f"action_16D_pre_OT_horizon.action_{i}"] = actions16[i].tolist()
    return out


def _convert_payload(payload: dict[str, Any], transform: Any) -> dict[str, Any]:
    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError("Expected top-level 'frames' list.")

    prompt = str(payload.get("prompt", ""))
    base_images = _dummy_images()

    out_payload = dict(payload)
    out_payload["frames"] = [
        _convert_row(
            row,
            payload_prompt=prompt,
            transformer=transform,
            base_images=base_images,
            quat_order="wxyz",
        )
        for row in frames
    ]
    return out_payload


def _process_one_file(
    src_path: Path,
    *,
    input_root: Path,
    output_root: Path,
    overwrite: bool,
    transform: Any,
) -> tuple[str, str]:
    rel_path = src_path.relative_to(input_root)
    dst_path = output_root / rel_path
    if dst_path.exists() and not overwrite:
        return "skipped", str(dst_path)

    with open(src_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    converted_payload = _convert_payload(payload, transform)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_path, "w", encoding="utf-8") as f:
        json.dump(converted_payload, f, indent=2)
        f.write("\n")

    return "converted", f"{src_path} -> {dst_path}"


def main() -> None:
    args = _parse_args()
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    input_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    openpi_src = Path(args.openpi_src).resolve()
    get_transformer_cached = _load_camera_cv_runtime(openpi_src)
    policy_data_dir = _policy_data_dir(openpi_src)
    transform = get_transformer_cached(
        fk_json_path=str((policy_data_dir / "fk_from_usd_common.json").resolve()),
        camera_config_json_path=str((policy_data_dir / "top_camera_config_runtime_cv.json").resolve()),
        state_unit="rad",
        dataset_joint_order_csv="shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper",
        pose_quat_order="wxyz",
    )

    matches = sorted(input_root.rglob(args.glob))
    if not matches:
        print(f"No files matched under {input_root} with glob '{args.glob}'.")
        return

    converted_count = 0
    skipped_count = 0
    max_workers = max(1, int(args.num_workers))
    if max_workers == 1:
        for src_path in tqdm(matches, desc="Converting chunk JSONs", unit="file"):
            status, message = _process_one_file(
                src_path,
                input_root=input_root,
                output_root=output_root,
                overwrite=bool(args.overwrite),
                transform=transform,
            )
            if status == "converted":
                converted_count += 1
                print(f"Converted {message}")
            else:
                skipped_count += 1
                print(f"Skipping existing: {message}")
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    _process_one_file,
                    src_path,
                    input_root=input_root,
                    output_root=output_root,
                    overwrite=bool(args.overwrite),
                    transform=transform,
                )
                for src_path in matches
            ]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Converting chunk JSONs",
                unit="file",
            ):
                status, message = future.result()
                if status == "converted":
                    converted_count += 1
                    print(f"Converted {message}")
                else:
                    skipped_count += 1
                    print(f"Skipping existing: {message}")

    print(f"Done. Converted {converted_count} file(s).")
    if skipped_count:
        print(f"Skipped {skipped_count} existing file(s).")


if __name__ == "__main__":
    main()
