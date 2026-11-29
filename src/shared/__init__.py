"""Shared MediaPipe kinematic processing modules.

Pipeline role:
    Exposes a namespace for frame-preserving extraction, gap-aware landmark
    smoothing, and pixel-scaled kinematic geometry used by both study arms.
    Input/output contracts belong to the concrete modules; this initializer
    neither reads recordings nor writes artifacts.

Notes:
    Shared geometry does not merge the independent study datasets.
"""
