#!/usr/bin/env python3
"""
Build FK reconstruction data from usd_common.json + bimanual_bases_common.json.

Outputs a JSON containing:
- Left/right world base transforms (4x4)
- Explicit ordered base->EE chain
- Per-joint static transforms and symbolic motion transforms
- FK reconstruction expressions for left/right arms
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _path_name(path_str: str | None) -> str:
    if not path_str:
        return ""
    return path_str.rstrip("/").split("/")[-1]


def _format_float(x: float) -> float:
    return float(f"{x:.12g}")


def _matrix_to_list(mat: np.ndarray) -> list[list[float]]:
    return [[_format_float(float(v)) for v in row] for row in mat.tolist()]


def _identity4() -> np.ndarray:
    return np.eye(4, dtype=np.float64)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero vector.")
    return v / n


def _quat_wxyz_to_rot(q_wxyz: list[float] | None) -> np.ndarray:
    if q_wxyz is None:
        return np.eye(3, dtype=np.float64)
    if len(q_wxyz) != 4:
        raise ValueError(f"Expected 4D quaternion [w,x,y,z], got {q_wxyz}")

    w, x, y, z = [float(v) for v in q_wxyz]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n

    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_xyzw_to_wxyz(q_xyzw: list[float] | None) -> list[float]:
    if q_xyzw is None:
        return [1.0, 0.0, 0.0, 0.0]
    if len(q_xyzw) != 4:
        raise ValueError(f"Expected 4D quaternion [x,y,z,w], got {q_xyzw}")
    x, y, z, w = [float(v) for v in q_xyzw]
    return [w, x, y, z]


def _make_transform(R: np.ndarray, p_xyz: list[float] | None) -> np.ndarray:
    p = np.array(p_xyz if p_xyz is not None else [0.0, 0.0, 0.0], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _invert_rigid(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -(R.T @ p)
    return out


def _rot_axis_angle(axis_joint: np.ndarray, q_rad: float) -> np.ndarray:
    u = _normalize(axis_joint.astype(np.float64))
    ux, uy, uz = u
    c = math.cos(q_rad)
    s = math.sin(q_rad)
    v = 1.0 - c

    return np.array(
        [
            [ux * ux * v + c, ux * uy * v - uz * s, ux * uz * v + uy * s],
            [uy * ux * v + uz * s, uy * uy * v + c, uy * uz * v - ux * s],
            [uz * ux * v - uy * s, uz * uy * v + ux * s, uz * uz * v + c],
        ],
        dtype=np.float64,
    )


def _symbolic_rot_matrix(axis_joint: np.ndarray, q_symbol: str) -> list[list[str]]:
    axis = _normalize(axis_joint.astype(np.float64))
    ux, uy, uz = [float(v) for v in axis]
    c = f"cos({q_symbol})"
    s = f"sin({q_symbol})"
    v = f"(1-cos({q_symbol}))"

    ux_s = f"{ux:.12g}"
    uy_s = f"{uy:.12g}"
    uz_s = f"{uz:.12g}"

    return [
        [
            f"({ux_s}*{ux_s})*{v} + {c}",
            f"({ux_s}*{uy_s})*{v} - ({uz_s})*{s}",
            f"({ux_s}*{uz_s})*{v} + ({uy_s})*{s}",
        ],
        [
            f"({uy_s}*{ux_s})*{v} + ({uz_s})*{s}",
            f"({uy_s}*{uy_s})*{v} + {c}",
            f"({uy_s}*{uz_s})*{v} - ({ux_s})*{s}",
        ],
        [
            f"({uz_s}*{ux_s})*{v} - ({uy_s})*{s}",
            f"({uz_s}*{uy_s})*{v} + ({ux_s})*{s}",
            f"({uz_s}*{uz_s})*{v} + {c}",
        ],
    ]


def _symbolic_motion_matrix(joint_type: str, axis_joint: np.ndarray, q_symbol: str) -> list[list[str]]:
    jt = (joint_type or "").lower()
    if jt == "revolute":
        R = _symbolic_rot_matrix(axis_joint, q_symbol)
        return [
            [R[0][0], R[0][1], R[0][2], "0"],
            [R[1][0], R[1][1], R[1][2], "0"],
            [R[2][0], R[2][1], R[2][2], "0"],
            ["0", "0", "0", "1"],
        ]
    if jt == "prismatic":
        u = _normalize(axis_joint.astype(np.float64))
        ux, uy, uz = [float(v) for v in u]
        return [
            ["1", "0", "0", f"({ux:.12g})*{q_symbol}"],
            ["0", "1", "0", f"({uy:.12g})*{q_symbol}"],
            ["0", "0", "1", f"({uz:.12g})*{q_symbol}"],
            ["0", "0", "0", "1"],
        ]
    return [
        ["1", "0", "0", "0"],
        ["0", "1", "0", "0"],
        ["0", "0", "1", "0"],
        ["0", "0", "0", "1"],
    ]


def _motion_matrix_numeric(joint_type: str, axis_joint: np.ndarray, q_rad: float) -> np.ndarray:
    jt = (joint_type or "").lower()
    if jt == "revolute":
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _rot_axis_angle(axis_joint, q_rad)
        return T
    if jt == "prismatic":
        u = _normalize(axis_joint.astype(np.float64))
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = u * q_rad
        return T
    return np.eye(4, dtype=np.float64)


def _build_graph(joints: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    parent_to_joints: dict[str, list[dict[str, Any]]] = {}
    for joint in joints:
        parent = joint.get("parent")
        if not parent:
            continue
        parent_to_joints.setdefault(parent, []).append(joint)
    for _, js in parent_to_joints.items():
        js.sort(key=lambda x: x.get("name", ""))
    return parent_to_joints


def _enumerate_paths(
    parent_to_joints: dict[str, list[dict[str, Any]]],
    current_link: str,
    current_path: list[dict[str, Any]],
    out_paths: list[list[dict[str, Any]]],
    seen_links: set[str],
) -> None:
    if current_link in seen_links:
        return
    next_joints = parent_to_joints.get(current_link, [])
    if not next_joints:
        out_paths.append(list(current_path))
        return

    seen_next = set(seen_links)
    seen_next.add(current_link)
    for joint in next_joints:
        child = joint.get("child")
        if not child:
            continue
        current_path.append(joint)
        _enumerate_paths(parent_to_joints, child, current_path, out_paths, seen_next)
        current_path.pop()


def _choose_base_link(usd_common: dict[str, Any]) -> str:
    roots = usd_common.get("articulation_roots", [])
    if roots:
        return str(roots[0])

    links = usd_common.get("links", [])
    if links:
        # Fallback only; articulation root is preferred.
        return str(links[0])

    raise ValueError("Unable to determine base link from usd_common.json")


def _find_path_to_link_name(
    base_link: str,
    parent_to_joints: dict[str, list[dict[str, Any]]],
    target_link_name: str,
) -> list[dict[str, Any]] | None:
    target_link_name = target_link_name.strip()

    # DFS over links, where path stores joints from base -> current_link.
    stack: list[tuple[str, list[dict[str, Any]], set[str]]] = [(base_link, [], set())]
    while stack:
        current_link, path, seen = stack.pop()
        if _path_name(current_link) == target_link_name:
            return path

        if current_link in seen:
            continue
        next_seen = set(seen)
        next_seen.add(current_link)

        next_joints = parent_to_joints.get(current_link, [])
        # Reverse push so alphabetical order remains deterministic.
        for joint in reversed(next_joints):
            child = joint.get("child")
            if not child:
                continue
            stack.append((child, path + [joint], next_seen))
    return None


def _longest_path_from_base(
    base_link: str,
    parent_to_joints: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    all_paths: list[list[dict[str, Any]]] = []
    _enumerate_paths(parent_to_joints, base_link, [], all_paths, set())
    if not all_paths:
        return []
    all_paths.sort(key=lambda p: (len(p), [j.get("name", "") for j in p]))
    return all_paths[-1]


def _resolve_base_rot_wxyz(base_rec: dict[str, Any]) -> tuple[list[float], str]:
    rot_wxyz = base_rec.get("rot_wxyz")
    if rot_wxyz is not None:
        return [float(v) for v in rot_wxyz], "rot_wxyz"

    # Legacy compatibility with older bimanual_bases_common.json output.
    rot_xyzw = base_rec.get("rot_xyzw")
    if rot_xyzw is not None:
        return _quat_xyzw_to_wxyz(rot_xyzw), "rot_xyzw_legacy"

    return [1.0, 0.0, 0.0, 0.0], "identity_default"


def _base_world_transform(base_rec: dict[str, Any]) -> tuple[np.ndarray, list[float], str]:
    pos = base_rec.get("pos", [0.0, 0.0, 0.0])
    rot_wxyz, rot_source_key = _resolve_base_rot_wxyz(base_rec)
    R = _quat_wxyz_to_rot(rot_wxyz)
    return _make_transform(R, pos), rot_wxyz, rot_source_key


def _build_joint_transform_record(joint: dict[str, Any], q_symbol: str) -> dict[str, Any]:
    extra = joint.get("extra", {})

    local_pos0 = extra.get("localPos0", [0.0, 0.0, 0.0])
    local_rot0 = extra.get("localRot0_wxyz", [1.0, 0.0, 0.0, 0.0])
    local_pos1 = extra.get("localPos1", [0.0, 0.0, 0.0])
    local_rot1 = extra.get("localRot1_wxyz", [1.0, 0.0, 0.0, 0.0])

    T_parent_joint = _make_transform(_quat_wxyz_to_rot(local_rot0), local_pos0)
    T_child_joint = _make_transform(_quat_wxyz_to_rot(local_rot1), local_pos1)
    T_joint_child = _invert_rigid(T_child_joint)

    axis_arr = np.array(joint.get("axis", [0.0, 0.0, 1.0]), dtype=np.float64)
    if np.linalg.norm(axis_arr) < 1e-12:
        axis_arr = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    joint_type = str(joint.get("type", "revolute"))
    T_motion_q0 = _motion_matrix_numeric(joint_type, axis_arr, q_rad=0.0)
    T_parent_child_q0 = T_parent_joint @ T_motion_q0 @ T_joint_child

    limits = joint.get("limits", {})
    lower_raw = limits.get("lower")
    upper_raw = limits.get("upper")
    limit_unit = str(limits.get("unit", "unknown"))
    lower_rad = (
        math.radians(lower_raw) if lower_raw is not None and limit_unit == "degrees" else lower_raw
    )
    upper_rad = (
        math.radians(upper_raw) if upper_raw is not None and limit_unit == "degrees" else upper_raw
    )

    return {
        "name": joint.get("name"),
        "type": joint_type,
        "parent_link": joint.get("parent"),
        "child_link": joint.get("child"),
        "axis_joint_frame": [_format_float(v) for v in _normalize(axis_arr).tolist()],
        "axis_raw": extra.get("axis_raw"),
        "input_symbol_q_rad": q_symbol,
        "limit_raw": {
            "lower": lower_raw,
            "upper": upper_raw,
            "unit": limit_unit,
        },
        "limit_as_rad": {
            "lower": _format_float(lower_rad) if lower_rad is not None else None,
            "upper": _format_float(upper_rad) if upper_rad is not None else None,
        },
        "local_frames": {
            "localPos0": local_pos0,
            "localRot0_wxyz": local_rot0,
            "localPos1": local_pos1,
            "localRot1_wxyz": local_rot1,
        },
        "T_parent_joint_static": _matrix_to_list(T_parent_joint),
        "T_joint_child_static": _matrix_to_list(T_joint_child),
        "T_motion_symbolic": _symbolic_motion_matrix(joint_type, axis_arr, q_symbol),
        "T_parent_child_at_q0": _matrix_to_list(T_parent_child_q0),
        "reconstruction_formula": (
            "T_parent_child(q) = T_parent_joint_static @ T_motion(q) @ T_joint_child_static"
        ),
    }


def build_fk_payload(
    usd_common: dict[str, Any],
    bimanual_bases: dict[str, Any],
    ee_link_name: str,
) -> dict[str, Any]:
    joints = usd_common.get("joints", [])
    if not joints:
        raise ValueError("usd_common.json has no joints.")

    base_link = _choose_base_link(usd_common)
    parent_to_joints = _build_graph(joints)

    chain_to_ee = _find_path_to_link_name(base_link, parent_to_joints, ee_link_name)
    if chain_to_ee is None:
        available_end_links = sorted(
            {_path_name(p[-1].get("child")) for p in [_longest_path_from_base(base_link, parent_to_joints)] if p}
        )
        raise ValueError(
            f"Could not find path from base '{base_link}' to link name '{ee_link_name}'. "
            f"Available end-link candidates include: {available_end_links}"
        )
    chain_full = _longest_path_from_base(base_link, parent_to_joints)

    left_base = bimanual_bases.get("left_arm_base_world", {})
    right_base = bimanual_bases.get("right_arm_base_world", {})
    T_world_base_left, left_rot_wxyz, left_rot_source = _base_world_transform(left_base)
    T_world_base_right, right_rot_wxyz, right_rot_source = _base_world_transform(right_base)

    all_joint_records: dict[str, dict[str, Any]] = {}
    for joint in chain_full:
        jname = str(joint.get("name", "joint"))
        q_symbol = f"q_{jname}_rad"
        all_joint_records[jname] = _build_joint_transform_record(joint, q_symbol)

    ordered_to_ee = [j.get("name") for j in chain_to_ee]
    ordered_full = [j.get("name") for j in chain_full]

    fk_left_expr_to_ee = " @ ".join(
        ["T_world_base_left"]
        + [f"T_{jname}_parent_child(q_{jname}_rad)" for jname in ordered_to_ee]
    )
    fk_right_expr_to_ee = " @ ".join(
        ["T_world_base_right"]
        + [f"T_{jname}_parent_child(q_{jname}_rad)" for jname in ordered_to_ee]
    )

    return {
        "metadata": {
            "description": "FK reconstruction matrices from USD common schema",
            "source_usd_common": usd_common.get("source", {}),
            "source_bimanual_bases": bimanual_bases.get("source_cfg")
            or bimanual_bases.get("source")
            or "unknown",
            "angle_convention": "q_* symbols are radians",
            "quaternion_convention": {
                "usd_localRot*_wxyz": "[w,x,y,z]",
                "base_rot_wxyz": "[w,x,y,z]",
                "base_rot_xyzw_legacy_input": "[x,y,z,w]",
            },
        },
        "base_setup": {
            "base_link_in_model": base_link,
            "left_arm_base_world": {
                "pos": left_base.get("pos"),
                "rot_wxyz": left_rot_wxyz,
                "rot_source_key": left_rot_source,
                "T_world_base": _matrix_to_list(T_world_base_left),
            },
            "right_arm_base_world": {
                "pos": right_base.get("pos"),
                "rot_wxyz": right_rot_wxyz,
                "rot_source_key": right_rot_source,
                "T_world_base": _matrix_to_list(T_world_base_right),
            },
        },
        "ordered_chains": {
            "ee_link_name": ee_link_name,
            "ee_link_path": chain_to_ee[-1].get("child") if chain_to_ee else None,
            "ordered_joint_names_to_ee": ordered_to_ee,
            "ordered_joint_names_full": ordered_full,
            "ordered_links_to_ee": [base_link] + [j.get("child") for j in chain_to_ee],
            "ordered_links_full": [base_link] + [j.get("child") for j in chain_full],
        },
        "joint_transforms": all_joint_records,
        "fk_equations": {
            "T_world_ee_left": fk_left_expr_to_ee,
            "T_world_ee_right": fk_right_expr_to_ee,
            "reconstruction_note": (
                "For each joint j in ordered_joint_names_to_ee, use "
                "T_parent_child_j(q_j) = T_parent_joint_static @ T_motion_j(q_j) @ T_joint_child_static."
            ),
        },
    }


def _default_paths(project_root: Path) -> tuple[Path, Path, Path]:
    output_dir = project_root / "dik_solver_workflow" / "output"
    usd_common = output_dir / "usd_common.json"
    bases_common = output_dir / "bimanual_bases_common.json"
    out_path = output_dir / "fk_from_usd_common.json"
    return usd_common, bases_common, out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build FK reconstruction matrices from usd_common.json and bimanual_bases_common.json."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to lehome-challenge project root.",
    )
    parser.add_argument(
        "--usd-common",
        type=Path,
        default=None,
        help="Path to usd_common.json",
    )
    parser.add_argument(
        "--bimanual-bases",
        type=Path,
        default=None,
        help="Path to bimanual_bases_common.json",
    )
    parser.add_argument(
        "--ee-link-name",
        type=str,
        default="gripper",
        help="End-effector link name (basename), e.g., gripper",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    usd_default, bases_default, out_default = _default_paths(project_root)

    usd_common_path = (args.usd_common or usd_default).resolve()
    bases_path = (args.bimanual_bases or bases_default).resolve()
    out_path = (args.out or out_default).resolve()

    if not usd_common_path.exists():
        raise FileNotFoundError(f"usd_common.json not found: {usd_common_path}")
    if not bases_path.exists():
        raise FileNotFoundError(f"bimanual_bases_common.json not found: {bases_path}")

    usd_common = _load_json(usd_common_path)
    bases_common = _load_json(bases_path)

    payload = build_fk_payload(
        usd_common=usd_common,
        bimanual_bases=bases_common,
        ee_link_name=args.ee_link_name,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[OK] FK matrices written to: {out_path}")
    print("     Includes: base transforms, ordered chain, per-joint T blocks, FK expressions.")


if __name__ == "__main__":
    main()
