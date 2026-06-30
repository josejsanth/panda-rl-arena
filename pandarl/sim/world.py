"""The arena scene graph, layout generation, and contact detection.

ArenaWorld owns a Panda3D scene graph rooted at a NodePath called render.
The robot, the target zone, the obstacles, the four walls, and the floor are
each a NodePath reparented under that root. Building the graph and running
the collision traverser need no graphics context, so the whole logic path
works headless. Frame capture is layered on top separately in the render
package.

Contact detection uses CollisionTraverser plus CollisionHandlerQueue. The
robot carries a single from collider sphere. Obstacles and the target are
into colliders on distinct bit masks so the same query reports whether the
robot is touching an obstacle, the target, or both.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from panda3d.core import (
    BitMask32,
    CollisionHandlerQueue,
    CollisionNode,
    CollisionSphere,
    CollisionTraverser,
    LColor,
    NodePath,
)

from ..config import ArenaConfig
from ..render.geometry import make_box, make_quad

# Segmentation category ids. Background is whatever the camera sees past the
# geometry and maps to id 0.
CAT_BACKGROUND = 0
CAT_FLOOR = 1
CAT_WALL = 2
CAT_OBSTACLE = 3
CAT_TARGET = 4
CAT_ROBOT = 5

# Flat unique colors per category, used by the segmentation render pass. The
# values are chosen far apart so nearest color mapping is unambiguous.
CATEGORY_COLORS: Dict[int, Tuple[float, float, float]] = {
    CAT_FLOOR: (0.30, 0.30, 0.30),
    CAT_WALL: (0.55, 0.55, 0.20),
    CAT_OBSTACLE: (0.90, 0.10, 0.10),
    CAT_TARGET: (0.10, 0.90, 0.10),
    CAT_ROBOT: (0.10, 0.30, 0.95),
}

# Collision bit masks.
MASK_OBSTACLE = BitMask32.bit(1)
MASK_TARGET = BitMask32.bit(2)


class ArenaWorld:
    """Scene graph plus collision queries for one arena instance."""

    def __init__(self, config: ArenaConfig):
        self.config = config
        self.render = NodePath("render")

        # Logical layout, filled by generate_layout.
        self.obstacles: List[Tuple[np.ndarray, float]] = []
        self.target_center = np.zeros(3, dtype=np.float64)
        self.robot_start = np.zeros(3, dtype=np.float64)

        # Scene node handles.
        self._static_root = self.render.attachNewNode("static")
        self._obstacle_root = self.render.attachNewNode("obstacles")
        self.robot_np: NodePath = self.render.attachNewNode("robot")
        self.target_np: NodePath = NodePath("target")

        # Collision plumbing.
        self._traverser = CollisionTraverser("contacts")
        self._queue = CollisionHandlerQueue()
        self._robot_collider: NodePath = NodePath("robot_collider")
        self._target_collider: NodePath = NodePath("target_collider")

        self._build_static_geometry()
        self._build_robot()

    # Scene construction.

    def _build_static_geometry(self) -> None:
        """Build floor and four walls once, then flatten for fewer draws."""
        cfg = self.config
        size = cfg.arena_size
        half = cfg.half_size

        floor = self._static_root.attachNewNode(
            make_quad("floor", size, size, LColor(*CATEGORY_COLORS[CAT_FLOOR], 1.0))
        )
        floor.setZ(0.0)
        floor.setPythonTag("category", CAT_FLOOR)

        wall_color = LColor(*CATEGORY_COLORS[CAT_WALL], 1.0)
        thickness = 0.2
        h = cfg.wall_height
        wall_specs = [
            ("wall_n", size, thickness, (0.0, half, h / 2.0)),
            ("wall_s", size, thickness, (0.0, -half, h / 2.0)),
            ("wall_e", thickness, size, (half, 0.0, h / 2.0)),
            ("wall_w", thickness, size, (-half, 0.0, h / 2.0)),
        ]
        for name, sx, sy, pos in wall_specs:
            wall = self._static_root.attachNewNode(
                make_box(name, sx, sy, h, wall_color)
            )
            wall.setPos(*pos)
            wall.setPythonTag("category", CAT_WALL)

        # flattenStrong collapses the floor and the four walls into as few
        # Geoms as possible. The static scenery never moves, so flattening it
        # once cuts the per frame draw call count with no behavior change.
        self._static_root.flattenStrong()

    def _build_robot(self) -> None:
        """Attach the robot visual and its single from collider sphere."""
        cfg = self.config
        r = cfg.robot.radius
        visual = self.robot_np.attachNewNode(
            make_box("robot_body", r * 2.0, r * 2.0, r * 2.0, LColor(*CATEGORY_COLORS[CAT_ROBOT], 1.0))
        )
        visual.setZ(0.0)
        self.robot_np.setPythonTag("category", CAT_ROBOT)

        cnode = CollisionNode("robot_from")
        cnode.addSolid(CollisionSphere(0, 0, 0, r))
        cnode.setFromCollideMask(MASK_OBSTACLE | MASK_TARGET)
        cnode.setIntoCollideMask(BitMask32.allOff())
        self._robot_collider = self.robot_np.attachNewNode(cnode)
        self._traverser.addCollider(self._robot_collider, self._queue)

    # Layout generation.

    def generate_layout(self, rng: np.random.Generator) -> None:
        """Place the robot start, the target, and the obstacles.

        The placement draws only from the provided seeded generator so the
        layout is reproducible. Obstacles are rejection sampled to avoid
        overlapping the robot start or the target.
        """
        cfg = self.config
        half = cfg.half_size
        margin = cfg.robot.radius + 0.5
        lo, hi = -half + margin, half - margin

        # Robot starts in one region, target in the opposite region, so a
        # nontrivial traverse is required.
        self.robot_start = np.array(
            [rng.uniform(lo, lo + (hi - lo) * 0.3),
             rng.uniform(lo, lo + (hi - lo) * 0.3),
             cfg.robot.start_height],
            dtype=np.float64,
        )
        self.target_center = np.array(
            [rng.uniform(hi - (hi - lo) * 0.3, hi),
             rng.uniform(hi - (hi - lo) * 0.3, hi),
             0.0],
            dtype=np.float64,
        )

        self.obstacles = []
        attempts = 0
        max_attempts = cfg.obstacle_count * 200
        while len(self.obstacles) < cfg.obstacle_count and attempts < max_attempts:
            attempts += 1
            radius = rng.uniform(cfg.obstacle_min_radius, cfg.obstacle_max_radius)
            center = np.array(
                [rng.uniform(lo, hi), rng.uniform(lo, hi), 0.0], dtype=np.float64
            )
            if self._too_close(center, radius):
                continue
            self.obstacles.append((center, float(radius)))

        self._build_dynamic_colliders()

    def _too_close(self, center: np.ndarray, radius: float) -> bool:
        """Reject obstacle placements that block the start or target zones."""
        cfg = self.config
        clearance = cfg.robot.radius * 2.0
        if np.linalg.norm(center[:2] - self.robot_start[:2]) < radius + clearance + 1.0:
            return True
        if np.linalg.norm(center[:2] - self.target_center[:2]) < radius + cfg.target_radius + 1.0:
            return True
        for other_center, other_radius in self.obstacles:
            if np.linalg.norm(center[:2] - other_center[:2]) < radius + other_radius + 0.5:
                return True
        return False

    def _build_dynamic_colliders(self) -> None:
        """Rebuild obstacle and target geometry plus their into colliders."""
        cfg = self.config

        # Clear any previous obstacle nodes.
        self._obstacle_root.node().removeAllChildren()
        obstacle_color = LColor(*CATEGORY_COLORS[CAT_OBSTACLE], 1.0)
        for i, (center, radius) in enumerate(self.obstacles):
            box = self._obstacle_root.attachNewNode(
                make_box(f"obstacle_{i}", radius * 2.0, radius * 2.0, cfg.wall_height, obstacle_color)
            )
            box.setPos(center[0], center[1], cfg.wall_height / 2.0)
            box.setPythonTag("category", CAT_OBSTACLE)
            cnode = CollisionNode(f"obstacle_{i}")
            cnode.addSolid(CollisionSphere(0, 0, 0, radius))
            cnode.setFromCollideMask(BitMask32.allOff())
            cnode.setIntoCollideMask(MASK_OBSTACLE)
            coll = box.attachNewNode(cnode)
            coll.setZ(-cfg.wall_height / 2.0)

        # Static obstacles never move during an episode, so flatten them too.
        # Collision nodes are preserved by flattening, only Geoms are merged.
        self._obstacle_root.flattenStrong()

        # Target zone, a flat green disk plus a thin into collider sphere.
        if not self.target_np.isEmpty():
            self.target_np.removeNode()
        self.target_np = self.render.attachNewNode("target")
        disk = self.target_np.attachNewNode(
            make_quad("target_disk", cfg.target_radius * 2.0, cfg.target_radius * 2.0, LColor(*CATEGORY_COLORS[CAT_TARGET], 1.0))
        )
        disk.setZ(0.02)
        self.target_np.setPos(self.target_center[0], self.target_center[1], 0.0)
        self.target_np.setPythonTag("category", CAT_TARGET)
        tnode = CollisionNode("target")
        tnode.addSolid(CollisionSphere(0, 0, 0, cfg.target_radius))
        tnode.setFromCollideMask(BitMask32.allOff())
        tnode.setIntoCollideMask(MASK_TARGET)
        self._target_collider = self.target_np.attachNewNode(tnode)
        self._target_collider.setZ(cfg.robot.start_height)

    # Robot pose.

    def set_robot_pose(self, position: np.ndarray, heading_deg: float) -> None:
        """Place the robot NodePath using Z-up position and an HPR heading."""
        self.robot_np.setPos(float(position[0]), float(position[1]), float(position[2]))
        self.robot_np.setHpr(float(heading_deg), 0.0, 0.0)

    # Contact detection.

    def detect_contacts(self) -> Dict[str, bool]:
        """Run the collision traverser and report obstacle and target contact.

        Returns a dict with boolean keys obstacle and target. The traverser
        works purely on the CPU side of the scene graph, no window required.
        """
        self._queue.clearEntries()
        self._traverser.traverse(self.render)

        hit_obstacle = False
        hit_target = False
        for entry in self._queue.getEntries():
            into_name = entry.getIntoNodePath().getName()
            if into_name.startswith("obstacle"):
                hit_obstacle = True
            elif into_name == "target":
                hit_target = True
        return {"obstacle": hit_obstacle, "target": hit_target}
