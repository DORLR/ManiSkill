"""Run ManiSkill 3.0.0b4 / SAPIEN 3.0.0b1 on CPU without any Vulkan device.

WSL on this laptop has no Vulkan device SAPIEN can open (no NVIDIA Vulkan ICD;
Mesa lavapipe lacks a device extension SAPIEN requires). ManiSkill b4 always
creates a render system, so the env cannot even be constructed.

What this patch changes (render-only, applied at runtime; no source file is
edited):
  * scenes are created with the PhysX system only (no RenderSystem);
  * visual shapes are dropped from actor/link builders before entities are
    built; render materials, textures and render meshes become inert objects;
  * lights and cameras (sensors, human-render cameras) are not created;
  * the ground keeps its collision plane, without the visual floor mesh.

What it does NOT change: every collision shape, mass, inertia, joint, drive,
controller, solver setting, timestep and randomisation is untouched.

The one render object that feeds physics in the original code is the table's
visual-mesh bounding box (TableSceneBuilder uses it for the table height, and
the table is then placed at z = -height). We compute that bounding box from
the same mesh file, scale and pose with trimesh; it gives 0.9196429 m height,
matching the value written in the original source comment.
"""
from __future__ import annotations

import os.path as osp
from pathlib import Path

import numpy as np

_APPLIED = False


class _Inert:
    """Stand-in for a render-only SAPIEN object; accepts and ignores everything."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _table_aabb(model_file: str, scale: float):
    import trimesh
    from transforms3d.euler import euler2mat

    mesh = trimesh.load(model_file, force="mesh")
    vertices = np.asarray(mesh.vertices) * scale
    rotation = euler2mat(0, 0, np.pi / 2)  # same table_pose as the original
    vertices = vertices @ rotation.T
    return np.stack([vertices.min(0), vertices.max(0)])


def apply():
    global _APPLIED
    if _APPLIED:
        return
    import sapien
    import sapien.physx as physx
    import sapien.render as render
    from sapien.wrapper.actor_builder import ActorBuilder as SapienActorBuilder

    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.utils.building import articulation_builder as mani_art
    from mani_skill.utils.scene_builder.table import scene_builder as table_mod
    from transforms3d.euler import euler2quat

    # 1. Render-only resources become inert, including names already imported
    #    into loaded modules with "from ... import RenderMaterial".
    import sys

    inert_names = ("RenderMaterial", "RenderTexture2D", "RenderShapeTriangleMesh")
    originals = {name: getattr(render, name) for name in inert_names}
    for name in inert_names:
        setattr(render, name, _Inert)
    for module in list(sys.modules.values()):
        module_name = getattr(module, "__name__", "") or ""
        if not (module_name.startswith("sapien") or module_name.startswith("mani_skill")):
            continue
        for name, original in originals.items():
            if getattr(module, name, None) is original:
                setattr(module, name, _Inert)

    # 2. Drop visual shapes before entities are built (actors and links).
    original_build_entity = SapienActorBuilder.build_entity

    def build_entity(self):
        self.visual_records = []
        return original_build_entity(self)

    SapienActorBuilder.build_entity = build_entity

    original_build_entities = mani_art.ArticulationBuilder.build_entities

    def build_entities(self, *args, **kwargs):
        for link_builder in self.link_builders:
            link_builder.visual_records = []
        return original_build_entities(self, *args, **kwargs)

    mani_art.ArticulationBuilder.build_entities = build_entities

    # 3. Physics-only scene (CPU only; this task requires CPU physics anyway).
    def _setup_scene(self):
        self._set_scene_config()
        if physx.is_gpu_enabled():
            raise RuntimeError("norender patch supports CPU physics only")
        self.physx_system = physx.PhysxCpuSystem()
        sub_scenes = [sapien.Scene([self.physx_system])]
        self.scene = ManiSkillScene(
            sub_scenes,
            sim_cfg=self.sim_cfg,
            device=self.device,
            parallel_gui_render_enabled=self._parallel_gui_render_enabled,
        )
        self.physx_system.timestep = 1.0 / self._sim_freq

    BaseEnv._setup_scene = _setup_scene

    # 4. No lights, no cameras.
    BaseEnv._load_lighting = lambda self, options: None

    def _setup_sensors(self, options):
        self._sensor_configs = dict()
        self._agent_sensor_configs = dict()
        self._human_render_camera_configs = dict()
        self._sensors = dict()
        self._human_render_cameras = dict()
        self.scene.sensors = self._sensors
        self.scene.human_render_cameras = self._human_render_cameras

    BaseEnv._setup_sensors = _setup_sensors

    # 5. Ground: same collision plane, no visual floor mesh.
    def build_ground(scene, floor_width: int = 100, altitude=0, name="ground"):
        ground = scene.create_actor_builder()
        ground.add_plane_collision(
            sapien.Pose(p=[0, 0, altitude], q=[0.7071068, 0, -0.7071068, 0]),
        )
        if scene.parallel_gui_render_enabled:
            ground.set_scene_idxs([0])
        return ground.build_static(name=name)

    table_mod.build_ground = build_ground

    # 6. Table: original collision box and placement; size from the same mesh.
    def table_build(self):
        builder = self.scene.create_actor_builder()
        model_dir = Path(osp.dirname(table_mod.__file__)) / "assets"
        table_model_file = str(model_dir / "table.glb")
        scale = 1.75
        builder.add_box_collision(
            pose=sapien.Pose(p=[0, 0, 0.9196429 / 2]),
            half_size=(2.418 / 2, 1.209 / 2, 0.9196429 / 2),
        )
        table = builder.build_kinematic(name="table-workspace")
        aabb = _table_aabb(table_model_file, scale)
        self.table_length = aabb[1, 0] - aabb[0, 0]
        self.table_width = aabb[1, 1] - aabb[0, 1]
        self.table_height = aabb[1, 2] - aabb[0, 2]
        floor_width = 100
        if self.scene.parallel_gui_render_enabled:
            floor_width = 500
        self.ground = build_ground(
            self.scene, floor_width=floor_width, altitude=-self.table_height
        )
        self.table = table
        self.scene_objects = [self.table, self.ground]

    table_mod.TableSceneBuilder.build = table_build
    _ = euler2quat  # imported to fail early if transforms3d is missing
    _APPLIED = True
