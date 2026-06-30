"""Offscreen rendering and observation capture.

SceneRenderer attaches a camera and an offscreen buffer to the arena scene
graph and produces three numpy outputs: an RGB frame, a normalized depth
map, and a segmentation mask. The mask is produced by a dedicated pass that
disables lighting so every object shows its flat category color, which is
then mapped back to a small set of integer class ids.

This module requires a Panda3D graphics context. Everything else in the
project runs without one, so importing this module is deferred until a frame
is actually requested.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from panda3d.core import (
    AmbientLight,
    DirectionalLight,
    FrameBufferProperties,
    GraphicsOutput,
    GraphicsPipe,
    LColor,
    NodePath,
    Texture,
    Vec4,
    WindowProperties,
    loadPrcFileData,
)

from ..config import ArenaConfig
from ..sim.world import CATEGORY_COLORS, CAT_BACKGROUND, ArenaWorld

# A single ShowBase instance is shared across renderers in a process. Panda3D
# allows only one ShowBase, so we cache it.
_SHOWBASE = None


def _get_showbase(offscreen: bool):
    global _SHOWBASE
    if _SHOWBASE is None:
        loadPrcFileData("", "audio-library-name null")
        loadPrcFileData("", "window-type offscreen" if offscreen else "window-type onscreen")
        loadPrcFileData("", "notify-level-display error")
        from direct.showbase.ShowBase import ShowBase

        _SHOWBASE = ShowBase()
    return _SHOWBASE


class SceneRenderer:
    """Render RGB, depth, and segmentation views of an ArenaWorld."""

    def __init__(self, world: ArenaWorld, config: ArenaConfig, offscreen: bool = True):
        self.world = world
        self.config = config
        self.offscreen = offscreen
        self.base = _get_showbase(offscreen)

        width = config.render_width
        height = config.render_height

        # Dedicated offscreen buffer with color and depth attachments.
        fb_props = FrameBufferProperties()
        fb_props.setRgbaBits(8, 8, 8, 8)
        fb_props.setDepthBits(24)
        win_props = WindowProperties.size(width, height)
        flags = GraphicsPipe.BFRefuseWindow
        self.buffer = self.base.graphicsEngine.makeOutput(
            self.base.pipe,
            "arena_buffer",
            -2,
            fb_props,
            win_props,
            flags,
            self.base.win.getGsg(),
            self.base.win,
        )
        if self.buffer is None:
            raise RuntimeError("could not create an offscreen render buffer")

        self.color_tex = Texture("color")
        self.buffer.addRenderTexture(
            self.color_tex, GraphicsOutput.RTMCopyRam, GraphicsOutput.RTPColor
        )
        self.depth_tex = Texture("depth")
        self.depth_tex.setFormat(Texture.FDepthComponent)
        self.depth_tex.setComponentType(Texture.TFloat)
        self.buffer.addRenderTexture(
            self.depth_tex, GraphicsOutput.RTMCopyRam, GraphicsOutput.RTPDepth
        )

        # Camera that renders the arena scene graph from a raised angle.
        self.camera = self.base.makeCamera(self.buffer)
        self.camera.node().setScene(self.world.render)
        lens = self.camera.node().getLens()
        lens.setFov(60.0)
        lens.setNearFar(0.5, config.arena_size * 3.0)
        # Z is up. Place the camera high and to one side, looking at the floor
        # center. lookAt orients the camera using Panda3D HPR under the hood.
        cam_h = config.arena_size * 1.1
        self.camera.setPos(0.0, -config.arena_size * 0.9, cam_h)
        self.camera.lookAt(0.0, 0.0, 0.0)

        self._lights = NodePath("lights")
        self._setup_lights()

        # Optional onscreen mirror for human mode.
        if not offscreen:
            self.base.camNode.setScene(self.world.render)

    def _setup_lights(self) -> None:
        """Add ambient and directional lights for the RGB pass."""
        ambient = AmbientLight("ambient")
        ambient.setColor(Vec4(0.45, 0.45, 0.45, 1.0))
        amb_np = self.world.render.attachNewNode(ambient)

        directional = DirectionalLight("sun")
        directional.setColor(Vec4(0.8, 0.8, 0.8, 1.0))
        dir_np = self.world.render.attachNewNode(directional)
        dir_np.setHpr(45.0, -60.0, 0.0)

        self._ambient_np = amb_np
        self._directional_np = dir_np
        self._apply_lights()

    def _apply_lights(self) -> None:
        self.world.render.setLight(self._ambient_np)
        self.world.render.setLight(self._directional_np)

    def _clear_lights(self) -> None:
        self.world.render.clearLight()

    def _render_frame(self) -> None:
        """Force a synchronous render of exactly one frame."""
        self.base.graphicsEngine.renderFrame()
        # Render twice so the copy to RAM is guaranteed to be populated.
        self.base.graphicsEngine.renderFrame()

    def capture_rgb(self) -> np.ndarray:
        """Return the current RGB frame as an (H, W, 3) uint8 array."""
        self._apply_lights()
        self._render_frame()
        return self._extract_rgb()

    def _extract_rgb(self) -> np.ndarray:
        tex = self.color_tex
        data = tex.getRamImageAs("RGB")
        if not data:
            raise RuntimeError("color buffer was empty after render")
        arr = np.frombuffer(bytes(data), dtype=np.uint8)
        arr = arr.reshape(tex.getYSize(), tex.getXSize(), 3)
        # Panda3D stores images bottom to top, flip to image convention.
        return np.flipud(arr).copy()

    def capture_depth(self) -> np.ndarray:
        """Return the depth buffer as an (H, W) float32 array in [0, 1].

        The values are the nonlinear depth buffer contents where 0 is the near
        plane and 1 is the far plane.
        """
        self._render_frame()
        tex = self.depth_tex
        data = tex.getRamImage()
        if not data:
            raise RuntimeError("depth buffer was empty after render")
        arr = np.frombuffer(bytes(data), dtype=np.float32)
        arr = arr.reshape(tex.getYSize(), tex.getXSize())
        return np.flipud(arr).astype(np.float32).copy()

    def capture_segmentation(self) -> np.ndarray:
        """Return an (H, W) int32 mask of category ids.

        The pass disables lighting so each object renders its flat category
        color, then every pixel is mapped to the nearest category color.
        Pixels that match no category fall back to the background id.
        """
        self._clear_lights()
        try:
            self._render_frame()
            rgb = self._extract_rgb()
        finally:
            self._apply_lights()
        return self._colors_to_ids(rgb)

    @staticmethod
    def _colors_to_ids(rgb: np.ndarray) -> np.ndarray:
        flat = rgb.reshape(-1, 3).astype(np.float32) / 255.0
        ids = np.full(flat.shape[0], CAT_BACKGROUND, dtype=np.int32)
        best = np.full(flat.shape[0], np.inf, dtype=np.float32)
        for cat, color in CATEGORY_COLORS.items():
            ref = np.asarray(color, dtype=np.float32)
            dist = np.sum((flat - ref) ** 2, axis=1)
            closer = dist < best
            # Only assign when the color is genuinely close to a category, so
            # the dark background does not get pulled into the floor class.
            close_enough = dist < 0.05
            take = closer & close_enough
            ids[take] = cat
            best[take] = dist[take]
        return ids.reshape(rgb.shape[0], rgb.shape[1])

    def render_human(self) -> None:
        """Render one frame to the onscreen window in human mode."""
        self._apply_lights()
        self._render_frame()

    def close(self) -> None:
        """Tear down the offscreen buffer and detach the camera."""
        if self.buffer is not None:
            self.base.graphicsEngine.removeWindow(self.buffer)
            self.buffer = None
        if self.camera is not None and not self.camera.isEmpty():
            self.camera.removeNode()
            self.camera = None
