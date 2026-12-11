"""Make `wm.env.robot.Robot` usable in state-only mode without a renderer.

`Robot.reset` normally mounts a float-depth twin camera and builds a segmentation
lookup table; both are image-only. Without a renderer we delegate straight to the
parent kinematic reset.
"""
from __future__ import annotations


def state_only_robot():
    from wm.env import robot as robot_mod
    from wm.sim import env_adapter

    def reset(self, seed, pitch_deg, grasp_pos_m):
        return env_adapter.Robot.reset(self, seed, pitch_deg, grasp_pos_m)

    robot_mod.Robot.reset = reset
