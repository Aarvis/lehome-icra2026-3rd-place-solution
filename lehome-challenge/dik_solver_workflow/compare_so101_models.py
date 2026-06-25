#!/usr/bin/env python3
"""
Compare SO101 kinematic data from URDF and USD in a common schema.

This script is intended as the first step in a DIK workflow:
1) Parse URDF kinematics
2) Parse USD articulation kinematics
3) Normalize to a common JSON format
4) Emit a joint-by-joint diff report

Notes:
- USD parsing requires `pxr` (USD Python bindings), typically available in Isaac Sim envs.
- If `pxr` is unavailable, URDF + bimanual base pose output is still generated.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class JointRecord:
    name: str
    joint_type: str
    parent: str | None
    child: str | None
    axis: list[float] | None
    limits: dict[str, float | None]
    origin: dict[str, list[float] | None]
    extra: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.joint_type,
            "parent": self.parent,
            "child": self.child,
            "axis": self.axis,
            "limits": self.limits,
            "origin": self.origin,
            "extra": self.extra,
        }


def _to_float_list(values: list[str] | tuple[str, ...] | None, length: int) -> list[float] | None:
    if values is None:
        return None
    if len(values) != length:
        return None
    try:
        return [float(v) for v in values]
    except Exception:
        return None


def _parse_xyz_text(xyz_text: str | None) -> list[float] | None:
    if not xyz_text:
        return None
    parts = xyz_text.strip().split()
    return _to_float_list(parts, 3)


def _parse_urdf(urdf_path: Path) -> dict[str, Any]:
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    joints: list[JointRecord] = []
    links: list[str] = []

    for link in root.findall("link"):
        link_name = link.attrib.get("name")
        if link_name:
            links.append(link_name)

    for joint in root.findall("joint"):
        name = joint.attrib.get("name", "")
        joint_type = joint.attrib.get("type", "unknown")

        parent_elem = joint.find("parent")
        child_elem = joint.find("child")
        axis_elem = joint.find("axis")
        limit_elem = joint.find("limit")
        origin_elem = joint.find("origin")

        parent = parent_elem.attrib.get("link") if parent_elem is not None else None
        child = child_elem.attrib.get("link") if child_elem is not None else None
        axis = _parse_xyz_text(axis_elem.attrib.get("xyz")) if axis_elem is not None else None

        limits = {
            "lower": float(limit_elem.attrib["lower"]) if (limit_elem is not None and "lower" in limit_elem.attrib) else None,
            "upper": float(limit_elem.attrib["upper"]) if (limit_elem is not None and "upper" in limit_elem.attrib) else None,
            "effort": float(limit_elem.attrib["effort"]) if (limit_elem is not None and "effort" in limit_elem.attrib) else None,
            "velocity": float(limit_elem.attrib["velocity"]) if (limit_elem is not None and "velocity" in limit_elem.attrib) else None,
            "unit": "radians",
        }

        origin_xyz = None
        origin_rpy = None
        if origin_elem is not None:
            origin_xyz = _parse_xyz_text(origin_elem.attrib.get("xyz"))
            origin_rpy = _parse_xyz_text(origin_elem.attrib.get("rpy"))

        joints.append(
            JointRecord(
                name=name,
                joint_type=joint_type,
                parent=parent,
                child=child,
                axis=axis,
                limits=limits,
                origin={"xyz": origin_xyz, "rpy": origin_rpy},
                extra={},
            )
        )

    return {
        "source": {"type": "urdf", "path": str(urdf_path)},
        "robot_name": root.attrib.get("name", "unknown"),
        "links": sorted(links),
        "joints": [j.to_dict() for j in joints],
    }


def _value_to_list(val: Any) -> list[float] | None:
    # Handles plain sequences, USD vector types, and USD quaternions.
    if val is None:
        return None

    if hasattr(val, "GetReal") and hasattr(val, "GetImaginary"):
        imag = val.GetImaginary()
        return [float(val.GetReal()), float(imag[0]), float(imag[1]), float(imag[2])]

    try:
        seq = list(val)
        return [float(x) for x in seq]
    except Exception:
        return None


def _extract_axis(axis_raw: Any) -> list[float] | None:
    if axis_raw is None:
        return None
    if isinstance(axis_raw, str):
        mapping = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0], "Z": [0.0, 0.0, 1.0]}
        return mapping.get(axis_raw.upper())
    arr = _value_to_list(axis_raw)
    if arr is None:
        return None
    if len(arr) == 3:
        return arr
    return None


def _guess_angle_unit(lower: float | None, upper: float | None) -> str:
    vals = [abs(v) for v in [lower, upper] if v is not None]
    if not vals:
        return "unknown"
    # If any limit is significantly larger than 2*pi, likely degrees.
    if max(vals) > (2.0 * math.pi + 0.1):
        return "degrees"
    return "radians"


def _parse_usd(usd_path: Path) -> dict[str, Any]:
    try:
        from pxr import Usd, UsdPhysics
    except Exception as exc:
        return {
            "source": {"type": "usd", "path": str(usd_path)},
            "error": (
                "USD parsing unavailable: missing pxr bindings. "
                f"Details: {exc}"
            ),
            "links": [],
            "joints": [],
            "articulation_roots": [],
        }

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    articulation_roots: list[str] = []
    links: set[str] = set()
    joints: list[JointRecord] = []

    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_roots.append(str(prim.GetPath()))

        type_name = prim.GetTypeName()
        if "Joint" not in type_name:
            continue

        joint_name = prim.GetName()
        joint_type = type_name.replace("Physics", "").replace("Joint", "").lower() or "joint"

        # Generic attributes that usually exist on PhysicsJoint* prims.
        attr = prim.GetAttribute
        rel = prim.GetRelationship

        body0_targets = rel("physics:body0").GetTargets() if rel("physics:body0") else []
        body1_targets = rel("physics:body1").GetTargets() if rel("physics:body1") else []

        parent = str(body0_targets[0]) if body0_targets else None
        child = str(body1_targets[0]) if body1_targets else None

        if parent:
            links.add(parent)
        if child:
            links.add(child)

        axis_raw = attr("physics:axis").Get() if attr("physics:axis") else None
        lower_raw = attr("physics:lowerLimit").Get() if attr("physics:lowerLimit") else None
        upper_raw = attr("physics:upperLimit").Get() if attr("physics:upperLimit") else None

        lower = float(lower_raw) if lower_raw is not None else None
        upper = float(upper_raw) if upper_raw is not None else None
        unit = _guess_angle_unit(lower, upper) if joint_type in {"revolute"} else "meters_or_unknown"

        limits = {
            "lower": lower,
            "upper": upper,
            "effort": None,
            "velocity": None,
            "unit": unit,
        }

        local_pos0 = _value_to_list(attr("physics:localPos0").Get()) if attr("physics:localPos0") else None
        local_pos1 = _value_to_list(attr("physics:localPos1").Get()) if attr("physics:localPos1") else None
        local_rot0 = _value_to_list(attr("physics:localRot0").Get()) if attr("physics:localRot0") else None
        local_rot1 = _value_to_list(attr("physics:localRot1").Get()) if attr("physics:localRot1") else None

        joints.append(
            JointRecord(
                name=joint_name,
                joint_type=joint_type,
                parent=parent,
                child=child,
                axis=_extract_axis(axis_raw),
                limits=limits,
                origin={"xyz": None, "rpy": None},
                extra={
                    "usd_prim_path": str(prim.GetPath()),
                    "localPos0": local_pos0,
                    "localPos1": local_pos1,
                    "localRot0_wxyz": local_rot0,
                    "localRot1_wxyz": local_rot1,
                    "axis_raw": str(axis_raw) if axis_raw is not None else None,
                },
            )
        )

    return {
        "source": {"type": "usd", "path": str(usd_path)},
        "robot_name": usd_path.stem,
        "links": sorted(links),
        "joints": [j.to_dict() for j in joints],
        "articulation_roots": articulation_roots,
    }


def _parse_bimanual_base_poses(task_cfg_path: Path) -> dict[str, Any]:
    text = task_cfg_path.read_text(encoding="utf-8")

    def _parse_arm(which: str) -> dict[str, list[float] | None]:
        pattern = (
            rf"{which}_robot:.*?init_state=.*?pos=\(([^)]*)\),.*?rot=\(([^)]*)\)"
        )
        match = re.search(pattern, text, flags=re.S)
        if not match:
            return {"pos": None, "rot_wxyz": None}
        pos = [float(x.strip()) for x in match.group(1).split(",")]
        rot = [float(x.strip()) for x in match.group(2).split(",")]
        # Isaac/Omniverse convention for cfg rotations is wxyz.
        return {"pos": pos, "rot_wxyz": rot}

    return {
        "left_arm_base_world": _parse_arm("left"),
        "right_arm_base_world": _parse_arm("right"),
        "source_cfg": str(task_cfg_path),
    }


def _axis_angle_deg(a: list[float] | None, b: list[float] | None) -> float | None:
    if a is None or b is None:
        return None
    if len(a) != 3 or len(b) != 3:
        return None
    an = math.sqrt(sum(x * x for x in a))
    bn = math.sqrt(sum(x * x for x in b))
    if an < 1e-12 or bn < 1e-12:
        return None
    ad = [x / an for x in a]
    bd = [x / bn for x in b]
    dot = max(-1.0, min(1.0, sum(x * y for x, y in zip(ad, bd))))
    return math.degrees(math.acos(dot))


def _to_radians(value: float | None, unit: str) -> float | None:
    if value is None:
        return None
    if unit == "degrees":
        return math.radians(value)
    return value


def _euclidean_distance(a: list[float] | None, b: list[float] | None) -> float | None:
    if a is None or b is None:
        return None
    if len(a) != 3 or len(b) != 3:
        return None
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def _component_difference(a: list[float] | None, b: list[float] | None) -> list[float] | None:
    if a is None or b is None:
        return None
    if len(a) != len(b):
        return None
    return [x - y for x, y in zip(a, b)]


def _abs_components(values: list[float] | None) -> list[float] | None:
    if values is None:
        return None
    return [abs(v) for v in values]


def _quat_wxyz_to_rpy_rad(quat_wxyz: list[float] | None) -> list[float] | None:
    if quat_wxyz is None or len(quat_wxyz) != 4:
        return None
    w, x, y, z = quat_wxyz

    # XYZ fixed-axis convention (roll, pitch, yaw)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return [roll, pitch, yaw]


def _rad_triplet_to_deg(rpy_rad: list[float] | None) -> list[float] | None:
    if rpy_rad is None:
        return None
    if len(rpy_rad) != 3:
        return None
    return [math.degrees(v) for v in rpy_rad]


def _build_diff_report(urdf_model: dict[str, Any], usd_model: dict[str, Any]) -> dict[str, Any]:
    urdf_by_name = {j["name"]: j for j in urdf_model.get("joints", [])}
    usd_by_name = {j["name"]: j for j in usd_model.get("joints", [])}

    urdf_names = set(urdf_by_name.keys())
    usd_names = set(usd_by_name.keys())

    missing_in_usd = sorted(urdf_names - usd_names)
    missing_in_urdf = sorted(usd_names - urdf_names)

    common_names = sorted(urdf_names & usd_names)
    per_joint: dict[str, Any] = {}

    for name in common_names:
        u = urdf_by_name[name]
        s = usd_by_name[name]

        u_lower = u["limits"].get("lower")
        u_upper = u["limits"].get("upper")
        s_lower = s["limits"].get("lower")
        s_upper = s["limits"].get("upper")
        s_unit = s["limits"].get("unit", "unknown")

        s_lower_rad = _to_radians(s_lower, s_unit)
        s_upper_rad = _to_radians(s_upper, s_unit)

        axis_angle = _axis_angle_deg(u.get("axis"), s.get("axis"))

        lower_diff_deg = None
        upper_diff_deg = None
        if u_lower is not None and s_lower_rad is not None:
            lower_diff_deg = abs(math.degrees(u_lower - s_lower_rad))
        if u_upper is not None and s_upper_rad is not None:
            upper_diff_deg = abs(math.degrees(u_upper - s_upper_rad))

        u_origin_xyz = (u.get("origin") or {}).get("xyz")
        u_origin_rpy = (u.get("origin") or {}).get("rpy")
        s_local_pos0 = (s.get("extra") or {}).get("localPos0")
        s_local_pos1 = (s.get("extra") or {}).get("localPos1")
        s_local_rot0 = (s.get("extra") or {}).get("localRot0_wxyz")
        s_local_rot1 = (s.get("extra") or {}).get("localRot1_wxyz")

        xyz_diff_to_local_pos0 = _euclidean_distance(u_origin_xyz, s_local_pos0)
        xyz_diff_to_local_pos1 = _euclidean_distance(u_origin_xyz, s_local_pos1)
        xyz_delta_to_local_pos0 = _component_difference(u_origin_xyz, s_local_pos0)
        xyz_delta_to_local_pos1 = _component_difference(u_origin_xyz, s_local_pos1)
        xyz_abs_delta_to_local_pos0 = _abs_components(xyz_delta_to_local_pos0)
        xyz_abs_delta_to_local_pos1 = _abs_components(xyz_delta_to_local_pos1)

        s_local_rot0_rpy = _quat_wxyz_to_rpy_rad(s_local_rot0)
        s_local_rot1_rpy = _quat_wxyz_to_rpy_rad(s_local_rot1)
        rpy_delta_to_local_rot0 = _component_difference(u_origin_rpy, s_local_rot0_rpy)
        rpy_delta_to_local_rot1 = _component_difference(u_origin_rpy, s_local_rot1_rpy)
        rpy_abs_delta_to_local_rot0 = _abs_components(rpy_delta_to_local_rot0)
        rpy_abs_delta_to_local_rot1 = _abs_components(rpy_delta_to_local_rot1)

        per_joint[name] = {
            "type_urdf": u.get("type"),
            "type_usd": s.get("type"),
            "type_match": (u.get("type") == s.get("type")),
            "axis_urdf": u.get("axis"),
            "axis_usd": s.get("axis"),
            "axis_angle_difference_deg": axis_angle,
            "limits_urdf_rad": {"lower": u_lower, "upper": u_upper},
            "limits_usd_raw": {"lower": s_lower, "upper": s_upper, "unit": s_unit},
            "limits_usd_as_rad": {"lower": s_lower_rad, "upper": s_upper_rad},
            "limit_difference_deg": {"lower": lower_diff_deg, "upper": upper_diff_deg},
            "origin_position_urdf_xyz_m": u_origin_xyz,
            "origin_position_usd_localPos0_m": s_local_pos0,
            "origin_position_usd_localPos1_m": s_local_pos1,
            "origin_position_difference_m": {
                "urdf_vs_usd_localPos0": xyz_diff_to_local_pos0,
                "urdf_vs_usd_localPos1": xyz_diff_to_local_pos1,
            },
            "origin_position_difference_xyz_m": {
                "urdf_minus_usd_localPos0": xyz_delta_to_local_pos0,
                "urdf_minus_usd_localPos1": xyz_delta_to_local_pos1,
                "abs_urdf_minus_usd_localPos0": xyz_abs_delta_to_local_pos0,
                "abs_urdf_minus_usd_localPos1": xyz_abs_delta_to_local_pos1,
            },
            "origin_orientation_urdf_rpy_rad": u_origin_rpy,
            "origin_orientation_usd_localRot0_wxyz": s_local_rot0,
            "origin_orientation_usd_localRot1_wxyz": s_local_rot1,
            "origin_orientation_usd_localRot0_rpy_rad": s_local_rot0_rpy,
            "origin_orientation_usd_localRot1_rpy_rad": s_local_rot1_rpy,
            "origin_orientation_difference_rpy_rad": {
                "urdf_minus_usd_localRot0": rpy_delta_to_local_rot0,
                "urdf_minus_usd_localRot1": rpy_delta_to_local_rot1,
                "abs_urdf_minus_usd_localRot0": rpy_abs_delta_to_local_rot0,
                "abs_urdf_minus_usd_localRot1": rpy_abs_delta_to_local_rot1,
            },
            "origin_orientation_difference_rpy_deg": {
                "urdf_minus_usd_localRot0": _rad_triplet_to_deg(rpy_delta_to_local_rot0),
                "urdf_minus_usd_localRot1": _rad_triplet_to_deg(rpy_delta_to_local_rot1),
                "abs_urdf_minus_usd_localRot0": _rad_triplet_to_deg(rpy_abs_delta_to_local_rot0),
                "abs_urdf_minus_usd_localRot1": _rad_triplet_to_deg(rpy_abs_delta_to_local_rot1),
            },
        }

    return {
        "summary": {
            "urdf_joint_count": len(urdf_names),
            "usd_joint_count": len(usd_names),
            "common_joint_count": len(common_names),
            "missing_in_usd": missing_in_usd,
            "missing_in_urdf": missing_in_urdf,
        },
        "per_joint": per_joint,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_text_report(path: Path, diff: dict[str, Any]) -> None:
    s = diff["summary"]
    lines = [
        "# SO101 URDF vs USD Joint Diff",
        "",
        f"- URDF joints: {s['urdf_joint_count']}",
        f"- USD joints: {s['usd_joint_count']}",
        f"- Common joints: {s['common_joint_count']}",
        f"- Missing in USD: {', '.join(s['missing_in_usd']) if s['missing_in_usd'] else 'None'}",
        f"- Missing in URDF: {', '.join(s['missing_in_urdf']) if s['missing_in_urdf'] else 'None'}",
        "",
        "## Per-joint highlights",
        "",
    ]

    for name, info in diff["per_joint"].items():
        axis_diff = info["axis_angle_difference_deg"]
        lower_diff = info["limit_difference_deg"]["lower"]
        upper_diff = info["limit_difference_deg"]["upper"]
        pos_diff_0 = info["origin_position_difference_m"]["urdf_vs_usd_localPos0"]
        pos_diff_1 = info["origin_position_difference_m"]["urdf_vs_usd_localPos1"]
        pos_xyz_diff_0 = info["origin_position_difference_xyz_m"]["urdf_minus_usd_localPos0"]
        pos_xyz_diff_1 = info["origin_position_difference_xyz_m"]["urdf_minus_usd_localPos1"]
        pos_xyz_abs_diff_0 = info["origin_position_difference_xyz_m"]["abs_urdf_minus_usd_localPos0"]
        pos_xyz_abs_diff_1 = info["origin_position_difference_xyz_m"]["abs_urdf_minus_usd_localPos1"]
        rpy_diff_deg_0 = info["origin_orientation_difference_rpy_deg"]["urdf_minus_usd_localRot0"]
        rpy_diff_deg_1 = info["origin_orientation_difference_rpy_deg"]["urdf_minus_usd_localRot1"]
        rpy_abs_diff_deg_0 = info["origin_orientation_difference_rpy_deg"]["abs_urdf_minus_usd_localRot0"]
        rpy_abs_diff_deg_1 = info["origin_orientation_difference_rpy_deg"]["abs_urdf_minus_usd_localRot1"]
        lines.extend(
            [
                f"### {name}",
                f"- Type: URDF={info['type_urdf']} USD={info['type_usd']} match={info['type_match']}",
                f"- Axis angle difference (deg): {axis_diff}",
                f"- Limit lower diff (deg): {lower_diff}",
                f"- Limit upper diff (deg): {upper_diff}",
                f"- Position diff URDF origin.xyz vs USD localPos0 (m): {pos_diff_0}",
                f"- Position diff URDF origin.xyz vs USD localPos1 (m): {pos_diff_1}",
                f"- Position per-axis diff URDF-USD localPos0 [dx, dy, dz] (m): {pos_xyz_diff_0}",
                f"- Position per-axis diff URDF-USD localPos1 [dx, dy, dz] (m): {pos_xyz_diff_1}",
                f"- Position per-axis |diff| URDF-USD localPos0 [|dx|, |dy|, |dz|] (m): {pos_xyz_abs_diff_0}",
                f"- Position per-axis |diff| URDF-USD localPos1 [|dx|, |dy|, |dz|] (m): {pos_xyz_abs_diff_1}",
                f"- Orientation per-axis diff URDF-USD localRot0 [droll, dpitch, dyaw] (deg): {rpy_diff_deg_0}",
                f"- Orientation per-axis diff URDF-USD localRot1 [droll, dpitch, dyaw] (deg): {rpy_diff_deg_1}",
                f"- Orientation per-axis |diff| URDF-USD localRot0 [|droll|, |dpitch|, |dyaw|] (deg): {rpy_abs_diff_deg_0}",
                f"- Orientation per-axis |diff| URDF-USD localRot1 [|droll|, |dpitch|, |dyaw|] (deg): {rpy_abs_diff_deg_1}",
                "",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _default_paths(project_root: Path) -> dict[str, Path]:
    return {
        "urdf": project_root / "Assets" / "robots" / "so101_new_calib.urdf",
        "usd": project_root / "Assets" / "robots" / "lerobot" / "so101_follower_good.usd",
        "task_cfg": project_root / "source" / "lehome" / "lehome" / "tasks" / "bedroom" / "garment_bi_cfg_v2.py",
        "out_dir": project_root / "dik_solver_workflow" / "output",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare SO101 URDF and USD kinematics in a common JSON format."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to lehome-challenge project root.",
    )
    parser.add_argument("--urdf", type=Path, default=None, help="URDF path.")
    parser.add_argument("--usd", type=Path, default=None, help="USD path.")
    parser.add_argument("--task-cfg", type=Path, default=None, help="Task config path for left/right base poses.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory.")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    defaults = _default_paths(project_root)

    urdf_path = (args.urdf or defaults["urdf"]).resolve()
    usd_path = (args.usd or defaults["usd"]).resolve()
    task_cfg_path = (args.task_cfg or defaults["task_cfg"]).resolve()
    out_dir = (args.out_dir or defaults["out_dir"]).resolve()

    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")
    if not usd_path.exists():
        raise FileNotFoundError(f"USD not found: {usd_path}")
    if not task_cfg_path.exists():
        raise FileNotFoundError(f"Task config not found: {task_cfg_path}")

    urdf_model = _parse_urdf(urdf_path)
    usd_model = _parse_usd(usd_path)
    bimanual_bases = _parse_bimanual_base_poses(task_cfg_path)
    diff = _build_diff_report(urdf_model, usd_model)

    _write_json(out_dir / "urdf_common.json", urdf_model)
    _write_json(out_dir / "usd_common.json", usd_model)
    _write_json(out_dir / "bimanual_bases_common.json", bimanual_bases)
    _write_json(out_dir / "joint_diff_report.json", diff)
    _write_text_report(out_dir / "joint_diff_report.md", diff)

    print(f"[OK] Wrote common-format and diff outputs to: {out_dir}")
    print(f" - {out_dir / 'urdf_common.json'}")
    print(f" - {out_dir / 'usd_common.json'}")
    print(f" - {out_dir / 'bimanual_bases_common.json'}")
    print(f" - {out_dir / 'joint_diff_report.json'}")
    print(f" - {out_dir / 'joint_diff_report.md'}")
    if "error" in usd_model:
        print(
            "[WARN] USD parse was partial because pxr is unavailable in this shell. "
            "Run this script inside Isaac Sim/python env for full USD joint extraction."
        )


if __name__ == "__main__":
    main()
