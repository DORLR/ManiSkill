"""Expand Ramy's PiPER cell xacro (rs5 snapshot 2026-12-14) into a sim URDF.

Sources (copied unchanged into piper_sim/assets/):
  stacks/piper/piper_cell.urdf.xacro, piper_description/{piper_arm,piper_gripper}.xacro
  Collision meshes: the hashed STLs the contact_stiffness_20261213 session recorded for each link
  (BRAID's resolved URDF names them per link; copied as <link>.STL).
Arguments from stacks/piper/piper_cell.yaml (position_offsets) and piper_cell_bota.yaml (cable-safe wrist
limits j5 >= -0.41 rad, |j6| <= 1.62 rad).

Removed from the cell URDF (not part of the robot): every fixed cell body attached to `world` (table, walls,
camera stand, switch, box, board) and the three cable swept-envelope boxes (perception-only volumes, no mass).
Kept: arm, Bota stack (adapters, sensor, bota_wrench frame), gripper (link7/link8), tool frame, wrist_camera box.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import xacro

ASSETS = Path(__file__).resolve().parent / "assets"
OUT = ASSETS / "piper_cell_sim.urdf"

# piper_cell.yaml / piper_cell_bota.yaml
POSITION_OFFSETS = "0 -0.0627958 -0.0379245 0.00863152 0.0201427 0"
BOTA_ARGS = {"joint5_lower": "-0.41", "joint6_lower": "-1.62", "joint6_upper": "1.62"}
CELL_BODIES = {"table", "base_plate", "forward_wall", "right_wall", "fixed_cam_stand", "fixed_cam_head",
               "switch_body", "switch_stop_left", "switch_stop_right", "white_box", "table_board",
               "forearm_cable", "wrist_cable", "hand_cable"}


def build(out: Path = OUT) -> Path:
    mappings = {"arm_file": str(ASSETS / "piper_description/piper_arm.xacro"),
                "gripper_file": str(ASSETS / "piper_description/piper_gripper.xacro"),
                "position_offsets": POSITION_OFFSETS, **BOTA_ARGS}
    doc = xacro.process_file(str(ASSETS / "piper_cell.urdf.xacro"), mappings=mappings)
    root = ET.fromstring(doc.toxml())
    for link in list(root.findall("link")):
        if link.get("name") in CELL_BODIES:
            root.remove(link)
    for joint in list(root.findall("joint")):
        if joint.find("child").get("link") in CELL_BODIES:
            root.remove(joint)
    names = {l.get("name") for l in root.findall("link")}
    for joint in root.findall("joint"):
        assert joint.find("parent").get("link") in names and joint.find("child").get("link") in names
    text = ET.tostring(root, encoding="unicode")
    text = re.sub(r'filename="file://', 'filename="', text)
    out.write_text('<?xml version="1.0"?>\n' + text)
    return out


if __name__ == "__main__":
    p = build()
    r = ET.parse(p).getroot()
    for j in r.findall("joint"):
        lim = j.find("limit")
        print(j.get("name"), j.get("type"), "" if lim is None else (lim.get("lower"), lim.get("upper")))
