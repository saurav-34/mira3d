"""Rigid/similarity registration into the canonical arena frame (plan Phase 1).

A feed-forward reconstruction comes out in an arbitrary frame at an arbitrary scale (VGGT/Omega anchor
the world to the first input image and have no metric units). To make reconstructions comparable across
timesteps and physically meaningful, we align each one to the canonical arena frame (see
``mira.spectator.arena``) with a **similarity transform** — rotation + uniform scale + translation.

The transform is solved from corresponding point sets via Umeyama (least-squares similarity, the
Kabsch/Procrustes solution extended with scale). The correspondences come from either:

  * physics-log ground truth (real clips): reconstructed object centroids -> logged arena positions,
    which pins metric scale independently of any learned 3D prior (the Phase 5 calibration anchor); or
  * arena landmarks (goal frames, corner ramps, boost pads) matched to their known canonical positions.

Solving scale here is what kills the "replay swims between frames" failure: every timestep is mapped
into the same metric arena box.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimilarityTransform:
    """A similarity transform ``y = scale * (R @ x) + t`` from source frame to target (arena) frame."""

    scale: float
    rotation: np.ndarray  # (3, 3) proper rotation
    translation: np.ndarray  # (3,)

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Map ``points`` (..., 3) from the source frame into the target frame."""
        return self.scale * (points @ self.rotation.T) + self.translation

    def inverse(self) -> "SimilarityTransform":
        """The inverse transform (target frame -> source frame)."""
        inv_r = self.rotation.T
        return SimilarityTransform(
            scale=1.0 / self.scale,
            rotation=inv_r,
            translation=-(inv_r @ self.translation) / self.scale,
        )


def umeyama(src: np.ndarray, dst: np.ndarray, *, with_scale: bool = True) -> SimilarityTransform:
    """Least-squares similarity transform mapping ``src`` onto ``dst`` (Umeyama 1991).

    Args:
        src: (N, 3) source points.
        dst: (N, 3) corresponding target points (arena-frame, UU).
        with_scale: solve a uniform scale (True) or a rigid transform only (False).

    Returns:
        The :class:`SimilarityTransform` ``T`` minimising ``sum ||dst_i - T(src_i)||^2``.

    Raises:
        ValueError: fewer than 3 correspondences (a similarity in 3D is underdetermined below that).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"src/dst must be matching (N, 3); got {src.shape} and {dst.shape}")
    n = src.shape[0]
    if n < 3:
        raise ValueError(f"need >= 3 correspondences, got {n}")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (dst_c.T @ src_c) / n  # (3, 3)
    u, d, vt = np.linalg.svd(cov)
    # Reflection correction so R is a proper rotation (det +1).
    s = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[-1] = -1.0
    rotation = u @ np.diag(s) @ vt

    if with_scale:
        var_src = (src_c**2).sum() / n
        scale = float((d * s).sum() / var_src) if var_src > 0 else 1.0
    else:
        scale = 1.0

    translation = mu_dst - scale * (rotation @ mu_src)
    return SimilarityTransform(scale=scale, rotation=rotation, translation=translation)


def registration_residuals(t: SimilarityTransform, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Per-correspondence Euclidean residual ``||dst_i - T(src_i)||`` in target (arena) units."""
    return np.linalg.norm(dst - t.apply(np.asarray(src, dtype=np.float64)), axis=1)


def rmse(t: SimilarityTransform, src: np.ndarray, dst: np.ndarray) -> float:
    """Root-mean-square registration residual, in target (arena) units — the alignment quality scalar."""
    return float(np.sqrt((registration_residuals(t, src, dst) ** 2).mean()))
