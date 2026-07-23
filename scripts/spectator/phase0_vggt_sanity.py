"""Phase 0 GATE (plan3): does feed-forward reconstruction work on Rocket League imagery at all?

Everything downstream hinges on this. We take ONE real dataset clip (which has physics-log GT), grab
the 4 synchronised player views at a single timestep, feed them to VGGT, and check whether a sane 3D
scene comes out. Nothing here uses the world model — the input is real rendered video, exactly the
signal the reconstruction pipeline will later receive from dreamed rollouts.

Automated checks (printed as a GATE verdict) + inspectable artifacts written to ``--output-dir``:

    views/view_p{0..3}.png     the 4 input images, in the fixed anchor order (player 0 first)
    pointcloud.ply             fused world points (open in MeshLab / any PLY viewer)
    cameras.json               the 4 estimated extrinsics/intrinsics
    gate_report.json           the numeric checks below

Checks (see plan Phase 0):
  * floor planarity      — RANSAC the dominant plane; report inlier fraction + residual / scene scale
  * four camera poses    — exactly 4 recovered, spread apart (not collapsed to one point)
  * depth validity       — fraction of confident, finite world points
The "ball is one blob" / "goals at consistent scale" checks are left to eyeballing the PLY, which this
script produces; the numbers below are the go/no-go signal.

Usage::

    # pulls one shard of the test split from HF on first run
    pixi run python scripts/spectator/phase0_vggt_sanity.py --output-dir out/phase0

    # or point at an already-downloaded dataset dir
    pixi run python scripts/spectator/phase0_vggt_sanity.py --data-dir /path/to/rocket-science
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

# VGGT preprocesses to a fixed square; its world frame is anchored to the FIRST input image, so we
# always put player 0 first (plan Phase 0 note on consistent view ordering / anchor choice).
ANCHOR_FIRST = True


def load_clip_views(
    *,
    data_dir: str | None,
    match_index: int,
    clip_index: int,
    timestep: int,
    frame_size: tuple[int, int] | None,
):
    """Return ``(views_uint8, meta)`` for one timestep: ``views_uint8`` is (P, H, W, 3) uint8, one RGB
    image per player, and ``meta`` carries the ids needed to line the frame up with its physics GT."""
    from mira.data import RocketScienceDataset  # noqa: PLC0415

    if data_dir is not None:
        ds = RocketScienceDataset.from_local(data_dir)
    else:
        ds = RocketScienceDataset.from_hub("kyutai/rocket-science", split="test", shards=1)

    match_id = ds.match_ids()[match_index]
    # clip_len only needs to cover the requested timestep; 20 fps matches the model / dataset native rate.
    clips = ds.load_match(
        match_id, clip_len=max(timestep + 1, 8), target_fps=20, frame_size=frame_size, decode=True
    )
    clip = clips[clip_index]
    assert clip.frames is not None, "decode=True should populate clip.frames"
    p, t = clip.frames.shape[:2]
    if not 0 <= timestep < t:
        raise IndexError(f"timestep {timestep} out of range for clip of length {t}")

    # (P, C, H, W) uint8 -> (P, H, W, 3) uint8
    frame = clip.frames[:, timestep]  # (P, C, H, W)
    views = frame.permute(0, 2, 3, 1).contiguous().cpu().numpy().astype(np.uint8)
    meta = {
        "match_id": clip.match_id,
        "n_players": int(p),
        "timestep": timestep,
        "frame_hw": [int(views.shape[1]), int(views.shape[2])],
        "has_physics": clip.physics is not None,
    }
    return views, meta


def save_views(views: np.ndarray, out_dir: Path) -> list[Path]:
    """Write each player view to ``views/view_p{i}.png`` and return the paths in anchor order."""
    from PIL import Image  # noqa: PLC0415

    view_dir = out_dir / "views"
    view_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(views.shape[0]):
        path = view_dir / f"view_p{i}.png"
        Image.fromarray(views[i]).save(path)
        paths.append(path)
    return paths


def run_vggt(image_paths: list[Path], device: torch.device) -> dict[str, np.ndarray]:
    """Run VGGT on the given image files. Returns numpy arrays:

        world_points (N, H, W, 3), conf (N, H, W), extrinsics (N, 3, 4), intrinsics (N, 3, 3).

    VGGT is imported lazily so this whole module stays importable without it installed.
    """
    try:
        from vggt.models.vggt import VGGT  # noqa: PLC0415
        from vggt.utils.load_fn import load_and_preprocess_images  # noqa: PLC0415
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - environment guard
        raise SystemExit(
            "VGGT is not installed. Install it into the pixi env, e.g.:\n"
            "  pixi run uv pip install git+https://github.com/facebookresearch/vggt\n"
            f"(import error: {e})"
        ) from e

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    images = load_and_preprocess_images([str(p) for p in image_paths]).to(device)  # (N, 3, H, W)

    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=dtype) if device.type == "cuda" else _nullctx():
            preds = model(images)

    extrinsic, intrinsic = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])

    def _np(x):
        return x.squeeze(0).float().cpu().numpy()

    return {
        "world_points": _np(preds["world_points"]),  # (N, H, W, 3)
        "conf": _np(preds["world_points_conf"]),  # (N, H, W)
        "extrinsics": _np(extrinsic),  # (N, 3, 4)  camera-from-world
        "intrinsics": _np(intrinsic),  # (N, 3, 3)
    }


def _nullctx():
    from contextlib import nullcontext  # noqa: PLC0415

    return nullcontext()


def _fit_plane_ransac(
    pts: np.ndarray, n_iter: int = 500, thresh_frac: float = 0.01, seed: int = 0
) -> tuple[float, float]:
    """RANSAC the dominant plane in ``pts`` (M, 3). Returns ``(inlier_fraction, rms_residual/scale)``.

    ``scale`` is the point-cloud bounding-box diagonal, so the residual is scale-invariant: a clean
    planar floor should give a high inlier fraction at a small relative residual.
    """
    rng = np.random.default_rng(seed)
    scale = float(np.linalg.norm(pts.max(0) - pts.min(0))) or 1.0
    thresh = thresh_frac * scale
    best_inliers = np.zeros(len(pts), dtype=bool)
    for _ in range(n_iter):
        idx = rng.choice(len(pts), size=3, replace=False)
        a, b, c = pts[idx]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        dist = np.abs((pts - a) @ n)
        inliers = dist < thresh
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    if best_inliers.sum() < 3:
        return 0.0, float("inf")
    # Refit plane on inliers (least squares via SVD) for a clean residual.
    inlier_pts = pts[best_inliers]
    centroid = inlier_pts.mean(0)
    _, _, vh = np.linalg.svd(inlier_pts - centroid)
    normal = vh[-1]
    resid = (pts[best_inliers] - centroid) @ normal
    rms = float(np.sqrt((resid**2).mean()))
    return float(best_inliers.mean()), rms / scale


def sanity_checks(vggt_out: dict[str, np.ndarray], conf_quantile: float = 0.5) -> dict[str, Any]:
    """Compute the automated GATE numbers from VGGT output."""
    wp = vggt_out["world_points"]  # (N, H, W, 3)
    conf = vggt_out["conf"]  # (N, H, W)
    ext = vggt_out["extrinsics"]  # (N, 3, 4)
    n = wp.shape[0]

    pts = wp.reshape(-1, 3)
    conf_flat = conf.reshape(-1)
    finite = np.isfinite(pts).all(axis=1) & np.isfinite(conf_flat)
    thr = np.quantile(conf_flat[finite], conf_quantile) if finite.any() else 0.0
    keep = finite & (conf_flat >= thr)
    kept = pts[keep]

    inlier_frac, rel_resid = _fit_plane_ransac(kept) if len(kept) >= 3 else (0.0, float("inf"))

    # Camera centres in world frame: C = -R^T t, from camera-from-world [R|t].
    centres = np.array([-ext[i, :, :3].T @ ext[i, :, 3] for i in range(n)])
    pairwise = [
        float(np.linalg.norm(centres[i] - centres[j]))
        for i in range(n)
        for j in range(i + 1, n)
    ]
    scene_scale = float(np.linalg.norm(kept.max(0) - kept.min(0))) if len(kept) else 0.0

    return {
        "n_cameras": int(n),
        "cameras_ok": n == 4,
        "valid_point_fraction": float(keep.mean()),
        "floor_inlier_fraction": inlier_frac,
        "floor_rel_residual": rel_resid,
        "camera_baseline_min": min(pairwise) if pairwise else 0.0,
        "camera_baseline_max": max(pairwise) if pairwise else 0.0,
        "scene_scale": scene_scale,
        "camera_centres": centres.tolist(),
    }


def write_pointcloud(vggt_out: dict[str, np.ndarray], views: np.ndarray, out_path: Path) -> int:
    """Fuse confident world points (coloured by their source view) into a PLY. Returns point count."""
    wp = vggt_out["world_points"]
    conf = vggt_out["conf"]
    n, h, w = conf.shape
    # colours come from the *input* views resized to VGGT's grid (nearest is fine for a sanity PLY)
    from PIL import Image  # noqa: PLC0415

    all_xyz, all_rgb = [], []
    for i in range(n):
        pts = wp[i].reshape(-1, 3)
        c = conf[i].reshape(-1)
        col = np.asarray(Image.fromarray(views[i]).resize((w, h), Image.BILINEAR)).reshape(-1, 3)
        finite = np.isfinite(pts).all(axis=1) & np.isfinite(c)
        thr = np.quantile(c[finite], 0.5) if finite.any() else 0.0
        keep = finite & (c >= thr)
        all_xyz.append(pts[keep])
        all_rgb.append(col[keep])
    xyz = np.concatenate(all_xyz) if all_xyz else np.zeros((0, 3))
    rgb = np.concatenate(all_rgb).astype(np.uint8) if all_rgb else np.zeros((0, 3), np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(xyz, rgb, strict=True):
            f.write(f"{x} {y} {z} {r} {g} {b}\n")
    return len(xyz)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=str, default=None, help="Local dataset dir (else pull 1 HF shard).")
    p.add_argument("--match-index", type=int, default=0, help="Which match in the shard.")
    p.add_argument("--clip-index", type=int, default=0, help="Which clip of that match.")
    p.add_argument("--timestep", type=int, default=4, help="Which frame within the clip to reconstruct.")
    p.add_argument("--frame-size", type=int, nargs=2, default=None, metavar=("H", "W"))
    p.add_argument("--output-dir", type=Path, default=Path("out/phase0"))
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    views, meta = load_clip_views(
        data_dir=args.data_dir,
        match_index=args.match_index,
        clip_index=args.clip_index,
        timestep=args.timestep,
        frame_size=tuple(args.frame_size) if args.frame_size else None,
    )
    logger.info("Loaded %d views @ %s from match %s t=%d", meta["n_players"], meta["frame_hw"], meta["match_id"], meta["timestep"])

    view_paths = save_views(views, out_dir)
    vggt_out = run_vggt(view_paths, device)

    checks = sanity_checks(vggt_out)
    n_points = write_pointcloud(vggt_out, views, out_dir / "pointcloud.ply")
    (out_dir / "cameras.json").write_text(
        json.dumps(
            {"extrinsics": vggt_out["extrinsics"].tolist(), "intrinsics": vggt_out["intrinsics"].tolist()},
            indent=2,
        )
    )
    report = {"meta": meta, "checks": checks, "pointcloud_points": n_points}
    (out_dir / "gate_report.json").write_text(json.dumps(report, indent=2))

    logger.info("%s", "=" * 64)
    logger.info("PHASE 0 GATE — automated checks")
    logger.info("  cameras recovered : %d  (want 4)  -> %s", checks["n_cameras"], "OK" if checks["cameras_ok"] else "FAIL")
    logger.info("  valid points      : %.1f%%", 100 * checks["valid_point_fraction"])
    logger.info("  floor inliers     : %.1f%% at rel-residual %.4f", 100 * checks["floor_inlier_fraction"], checks["floor_rel_residual"])
    logger.info("  camera baselines  : min %.3f  max %.3f  (scene scale %.3f)", checks["camera_baseline_min"], checks["camera_baseline_max"], checks["scene_scale"])
    logger.info("  fused PLY points  : %d  -> %s", n_points, out_dir / "pointcloud.ply")
    logger.info("%s", "=" * 64)
    logger.info("Eyeball %s in a PLY viewer: floor planar? ball one blob? goals/walls consistent scale?", out_dir / "pointcloud.ply")


if __name__ == "__main__":
    main()
