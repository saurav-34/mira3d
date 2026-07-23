"""Canonical Rocket League arena frame + physics-log ground-truth extraction.

Two jobs, both foundational for plan3:

1. **Canonical world frame.** The arena is static and its true dimensions are fixed (standard
   soccar field), so it is the natural metric coordinate system for the whole pipeline: registering
   each timestep's reconstruction to it kills global drift and scale ambiguity (plan Phase 1), and
   errors reported in arena units are physically meaningful (plan Phase 5).

2. **Ground-truth object poses.** On *real* dataset clips the physics logs give the exact ball/car
   locations (and rotations, when present) in the same Unreal-unit world frame. That is the
   calibration target the reconstructed trajectories are scored against (plan Phase 5, "Calibration"),
   which is what lets us trust the instrument on *dreamed* clips where no GT exists.

All positions are in **Unreal units (UU)**, the native unit of the physics logs. Numpy-only (matching
``mira.data.physics``); nothing here needs torch or VGGT.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import numpy as np

from mira.data.physics import _xyz, ball_track  # _xyz: (x, y, z) triple from a Vec3 dict

if TYPE_CHECKING:
    from mira.data.state import CarState, FrameState, Quat

# --- Canonical soccar arena, Unreal units ------------------------------------------------------
#
# Standard Rocket League "soccar" field, the community-standard constants (RLGym / RLBot lineage).
# The playfield is an axis-aligned box centred at the origin; +y points at the orange goal.
# These are NOMINAL: verify against the physics-log extrema of real clips before trusting metric
# scale (see `derive_scale_report`) — the dataset's world frame should match these to within noise.

SIDE_WALL_X: float = 4096.0  # |x| of the side walls (field is 8192 UU wide)
BACK_WALL_Y: float = 5120.0  # |y| of the back walls (field is 10240 UU long)
CEILING_Z: float = 2044.0  # z of the ceiling (floor is z = 0)
GOAL_HALF_WIDTH: float = 892.755  # |x| of a goal post (goal opening is 1785.51 UU wide)
GOAL_HEIGHT: float = 642.775  # z of the crossbar
BALL_RADIUS: float = 92.75  # soccar ball radius

#: Nominal full extent (width_x, length_y, height_z) of the playfield box, in UU.
ARENA_EXTENT_UU: tuple[float, float, float] = (2 * SIDE_WALL_X, 2 * BACK_WALL_Y, CEILING_Z)


class ObjectTrack(TypedDict):
    """One rigid object's ground-truth trajectory over a clip, in arena (UU) coordinates."""

    name: str  # "ball" or "car_{player_id}"
    positions: np.ndarray  # (T, 3) location in UU; NaN rows where the object is absent that frame
    quats: np.ndarray  # (T, 4) rotation as (x, y, z, w); NaN rows when rotation is unlogged/absent


def _quat_xyzw(q: "Quat | None") -> tuple[float, float, float, float]:
    """(x, y, z, w) from a Quat dict, or all-NaN when rotation is not logged for this object."""
    if q is None:
        return (np.nan, np.nan, np.nan, np.nan)
    return (float(q["x"]), float(q["y"]), float(q["z"]), float(q["w"]))


def car_tracks(persp_physics: list["FrameState"]) -> dict[int, ObjectTrack]:
    """Per-car ground-truth tracks keyed by ``player_id``, over one perspective's clip.

    Cars are matched by ``player_id`` across frames (not list position, which is not guaranteed
    stable). A frame where a given car is missing (e.g. demolished) gets a NaN row, so every track is
    length ``T`` and frame-aligned with ``ball_track``.
    """
    player_ids = sorted({int(c["player_id"]) for fr in persp_physics for c in fr["cars"]})
    t = len(persp_physics)
    tracks: dict[int, ObjectTrack] = {
        pid: {
            "name": f"car_{pid}",
            "positions": np.full((t, 3), np.nan, dtype=np.float64),
            "quats": np.full((t, 4), np.nan, dtype=np.float64),
        }
        for pid in player_ids
    }
    for i, fr in enumerate(persp_physics):
        for car in fr["cars"]:
            pid = int(car["player_id"])
            tracks[pid]["positions"][i] = _xyz(car["location"])
            tracks[pid]["quats"][i] = _quat_xyzw(car.get("rotation"))
    return tracks


def gt_object_tracks(persp_physics: list["FrameState"]) -> list[ObjectTrack]:
    """Ground-truth tracks of all 5 rigid dynamic objects (ball + cars) for one perspective's clip.

    This is exactly the target 4D representation of plan Phase 3 — ``static arena + rigid objects with
    per-frame poses`` — but read from the physics log rather than reconstructed. Ordered ball-first,
    then cars by ``player_id``.
    """
    ball_pos = ball_track(persp_physics)  # (T, 3)
    ball_quats = np.array(
        [_quat_xyzw(fr["ball"].get("rotation")) for fr in persp_physics], dtype=np.float64
    )
    ball: ObjectTrack = {"name": "ball", "positions": ball_pos, "quats": ball_quats}
    return [ball, *car_tracks(persp_physics).values()]


class ScaleReport(TypedDict):
    """Observed physics-log extent vs. the nominal arena box — a sanity/scale check per axis."""

    observed_min: np.ndarray  # (3,) per-axis min over all logged object positions, UU
    observed_max: np.ndarray  # (3,) per-axis max, UU
    nominal_extent: tuple[float, float, float]  # ARENA_EXTENT_UU
    within_nominal: bool  # True if every logged position lies inside the nominal box (+ margin)


def derive_scale_report(persp_physics: list["FrameState"], margin_uu: float = 200.0) -> ScaleReport:
    """Check that logged positions live inside the nominal arena box, to validate the world frame.

    Used at Phase 1 to confirm the dataset's coordinate frame matches :data:`ARENA_EXTENT_UU` (so the
    nominal constants can be trusted for metric scale) before that scale is baked into registration.
    ``margin_uu`` allows for the ball/car radius and the ball flying slightly past a wall plane.
    """
    pts = np.vstack(
        [t["positions"] for t in gt_object_tracks(persp_physics)]
    )  # (5T, 3), may contain NaN
    finite = pts[np.isfinite(pts).all(axis=1)]
    obs_min = finite.min(axis=0)
    obs_max = finite.max(axis=0)
    half = np.array([SIDE_WALL_X, BACK_WALL_Y, CEILING_Z], dtype=np.float64)
    lower = np.array([-SIDE_WALL_X, -BACK_WALL_Y, 0.0], dtype=np.float64) - margin_uu
    upper = half + margin_uu
    within = bool((obs_min >= lower).all() and (obs_max <= upper).all())
    return {
        "observed_min": obs_min,
        "observed_max": obs_max,
        "nominal_extent": ARENA_EXTENT_UU,
        "within_nominal": within,
    }
