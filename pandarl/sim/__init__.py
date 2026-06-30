"""Simulation core: kinematics, raycasts, and the scene world.

The kinematics and raycast helpers are pure numpy and need no graphics
context. The ArenaWorld builds a Panda3D scene graph and uses the Panda3D
collision system for contact detection, which also runs without a window.
"""
