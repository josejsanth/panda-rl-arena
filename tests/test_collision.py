"""Collision detection on known configurations using the Panda3D traverser."""

from __future__ import annotations

import numpy as np

from pandarl import ArenaConfig
from pandarl.sim.world import ArenaWorld


def _world():
    cfg = ArenaConfig(obstacle_count=3, seed=11).validate()
    world = ArenaWorld(cfg)
    world.generate_layout(np.random.default_rng(11))
    return cfg, world


def test_robot_on_obstacle_is_detected():
    cfg, world = _world()
    center, _radius = world.obstacles[0]
    world.set_robot_pose(np.array([center[0], center[1], cfg.robot.start_height]), 0.0)
    contacts = world.detect_contacts()
    assert contacts["obstacle"] is True


def test_robot_on_target_is_detected():
    cfg, world = _world()
    tc = world.target_center
    world.set_robot_pose(np.array([tc[0], tc[1], cfg.robot.start_height]), 0.0)
    contacts = world.detect_contacts()
    assert contacts["target"] is True


def test_robot_in_open_space_has_no_contact():
    cfg, world = _world()
    # The start position is rejection sampled to be clear of obstacles.
    world.set_robot_pose(world.robot_start, 0.0)
    contacts = world.detect_contacts()
    assert contacts["obstacle"] is False
    assert contacts["target"] is False


def test_contact_appears_and_clears():
    cfg, world = _world()
    center, _radius = world.obstacles[1]
    world.set_robot_pose(np.array([center[0], center[1], cfg.robot.start_height]), 0.0)
    assert world.detect_contacts()["obstacle"] is True
    # Move far away, the contact must clear on the next query.
    world.set_robot_pose(world.robot_start, 0.0)
    assert world.detect_contacts()["obstacle"] is False
