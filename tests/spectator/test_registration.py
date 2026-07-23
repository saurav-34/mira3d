"""Tests for the similarity registration used to align reconstructions into the arena frame."""

from __future__ import annotations

import numpy as np
import pytest

from mira.spectator.registration import SimilarityTransform, rmse, umeyama


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    """A random proper rotation via QR (det forced to +1)."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_umeyama_recovers_known_similarity():
    rng = np.random.default_rng(0)
    src = rng.standard_normal((12, 3)) * 50
    scale, rot, trans = 3.7, _random_rotation(rng), np.array([100.0, -200.0, 42.0])
    dst = scale * (src @ rot.T) + trans

    t = umeyama(src, dst)
    assert t.scale == pytest.approx(scale, rel=1e-6)
    np.testing.assert_allclose(t.rotation, rot, atol=1e-6)
    np.testing.assert_allclose(t.translation, trans, atol=1e-4)
    assert rmse(t, src, dst) < 1e-6


def test_apply_and_inverse_roundtrip():
    rng = np.random.default_rng(1)
    src = rng.standard_normal((20, 3)) * 10
    t = umeyama(src, 2.0 * (src @ _random_rotation(rng).T) + np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(t.inverse().apply(t.apply(src)), src, atol=1e-8)


def test_rigid_only_ignores_scale():
    rng = np.random.default_rng(2)
    src = rng.standard_normal((8, 3))
    dst = 5.0 * (src @ _random_rotation(rng).T)  # scaled target
    t = umeyama(src, dst, with_scale=False)
    assert t.scale == 1.0  # scale not absorbed when rigid-only


def test_noise_gives_small_residual():
    rng = np.random.default_rng(3)
    src = rng.standard_normal((50, 3)) * 30
    dst = 1.5 * (src @ _random_rotation(rng).T) + 10.0 + rng.standard_normal((50, 3)) * 0.5
    t = umeyama(src, dst)
    assert rmse(t, src, dst) < 2.0  # residual on the order of the injected noise


def test_too_few_points_raises():
    with pytest.raises(ValueError, match="need >= 3"):
        umeyama(np.zeros((2, 3)), np.zeros((2, 3)))


def test_transform_is_frozen():
    t = SimilarityTransform(1.0, np.eye(3), np.zeros(3))
    with pytest.raises(AttributeError):
        t.scale = 2.0  # type: ignore[misc]
