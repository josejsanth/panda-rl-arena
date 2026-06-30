"""Rendering helpers: procedural geometry and offscreen capture.

Procedural geometry construction is pure CPU work and needs no graphics
context. The actual frame capture in capture.py requires a Panda3D graphics
buffer, which may be unavailable on a headless box without GL.
"""
