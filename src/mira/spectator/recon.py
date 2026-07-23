"""Feed-forward multi-view reconstruction backends (VGGT / VGGT-Omega).

Given a set of synchronised views (as image files), run a feed-forward reconstruction model and return
a uniform geometry bundle, regardless of which backend produced it:

    world_points (N, H, W, 3), conf (N, H, W), extrinsics (N, 3, 4)  camera-from-world, intrinsics (N, 3, 3)

VGGT has a direct world-points head; VGGT-Omega (the cleaner backend on Rocket League imagery — see the
Phase 0 comparison) predicts depth only, so we unproject it with the recovered cameras. Backends are
imported lazily so the package stays importable without the heavy deps.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import torch

Backend = Literal["vggt", "omega"]


class ReconOutput(TypedDict):
    """Uniform geometry bundle returned by every backend (all numpy, batch dim already dropped)."""

    world_points: np.ndarray  # (N, H, W, 3)
    conf: np.ndarray  # (N, H, W)
    extrinsics: np.ndarray  # (N, 3, 4) camera-from-world [R|t]
    intrinsics: np.ndarray  # (N, 3, 3)


def reconstruct(
    image_paths: list[Path],
    device: torch.device,
    *,
    backend: Backend = "omega",
    omega_ckpt: str | None = None,
) -> ReconOutput:
    """Reconstruct one multi-view set with the chosen backend. Omega is the default (cleaner geometry)."""
    if backend == "omega":
        return run_vggt_omega(image_paths, device, checkpoint=omega_ckpt)
    return run_vggt(image_paths, device)


def run_vggt(image_paths: list[Path], device: torch.device) -> ReconOutput:
    """Original VGGT (``facebook/VGGT-1B``): direct world-points + confidence heads."""
    try:
        from vggt.models.vggt import VGGT  # noqa: PLC0415
        from vggt.utils.load_fn import load_and_preprocess_images  # noqa: PLC0415
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - environment guard
        raise SystemExit(
            "VGGT is not installed:\n"
            "  pixi run uv pip install --no-deps git+https://github.com/facebookresearch/vggt\n"
            f"(import error: {e})"
        ) from e

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    images = load_and_preprocess_images([str(p) for p in image_paths]).to(device)  # (N, 3, H, W)

    with torch.no_grad():
        ctx = torch.autocast(device_type=device.type, dtype=dtype) if device.type == "cuda" else nullcontext()
        with ctx:
            preds = model(images)

    extrinsic, intrinsic = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])

    def _np(x: torch.Tensor) -> np.ndarray:
        return x.squeeze(0).float().cpu().numpy()

    return {
        "world_points": _np(preds["world_points"]),
        "conf": _np(preds["world_points_conf"]),
        "extrinsics": _np(extrinsic),
        "intrinsics": _np(intrinsic),
    }


def run_vggt_omega(
    image_paths: list[Path], device: torch.device, checkpoint: str | None = None
) -> ReconOutput:
    """VGGT-Omega (``facebook/VGGT-Omega``, gated). No world-points head -> unproject its depth.

    ``checkpoint`` defaults to the cached ``vggt_omega_1b_512.pt`` (requires HF access to the repo).
    """
    try:
        from vggt_omega.models import VGGTOmega  # noqa: PLC0415
        from vggt_omega.utils.load_fn import load_and_preprocess_images  # noqa: PLC0415
        from vggt_omega.utils.pose_enc import encoding_to_camera  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - environment guard
        raise SystemExit(
            "vggt_omega is not installed:\n"
            "  pixi run uv pip install --no-deps git+https://github.com/facebookresearch/vggt-omega\n"
            f"(import error: {e})"
        ) from e

    if checkpoint is None:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        checkpoint = hf_hub_download("facebook/VGGT-Omega", "vggt_omega_1b_512.pt")

    model = VGGTOmega().to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    images = load_and_preprocess_images([str(p) for p in image_paths], image_resolution=512).to(device)

    with torch.inference_mode():
        preds = model(images)

    extrinsic, intrinsic = encoding_to_camera(preds["pose_enc"], preds["images"].shape[-2:])

    def _sq(x: torch.Tensor) -> torch.Tensor:
        return x[0] if x.dim() > 3 and x.shape[0] == 1 else x

    depth = _sq(preds["depth"]).float()
    depth = depth[..., 0] if depth.dim() == 4 else depth  # (N, H, W)
    conf = _sq(preds["depth_conf"]).float()
    conf = conf[..., 0] if conf.dim() == 4 else conf  # (N, H, W)
    ext = _sq(extrinsic).float()  # (N, 3, 4)
    intr = _sq(intrinsic).float()  # (N, 3, 3)

    world = _unproject_depth(depth, intr, ext)  # (N, H, W, 3)
    return {
        "world_points": world.cpu().numpy(),
        "conf": conf.cpu().numpy(),
        "extrinsics": ext.cpu().numpy(),
        "intrinsics": intr.cpu().numpy(),
    }


def _unproject_depth(
    depth: torch.Tensor, intrinsics: torch.Tensor, extrinsics: torch.Tensor
) -> torch.Tensor:
    """Back-project per-view depth to world points using the recovered cameras.

    Args:
        depth: (N, H, W) metric depth in each camera.
        intrinsics: (N, 3, 3) pinhole K in pixel units of the model's working resolution.
        extrinsics: (N, 3, 4) camera-from-world [R|t]  (X_cam = R X_world + t).

    Returns:
        (N, H, W, 3) world points.
    """
    n, h, w = depth.shape
    dev = depth.device
    vv, uu = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32),
        torch.arange(w, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    pix = torch.stack([uu, vv, torch.ones_like(uu)], dim=-1)  # (H, W, 3)
    k_inv = torch.linalg.inv(intrinsics.float())  # (N, 3, 3)
    dirs = torch.einsum("nij,hwj->nhwi", k_inv, pix)  # (N, H, W, 3)
    cam = dirs * depth.unsqueeze(-1)  # (N, H, W, 3)
    r = extrinsics[:, :, :3].float()  # (N, 3, 3)
    t = extrinsics[:, :, 3].float()  # (N, 3)
    return torch.einsum("nji,nhwj->nhwi", r, cam - t[:, None, None, :])  # X_world = R^T (X_cam - t)


def fused_points(out: ReconOutput, conf_quantile: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Fuse all views' confident, finite world points into one cloud. Returns ``(xyz (M,3), keep_mask)``.

    ``keep_mask`` is over the flattened (N*H*W) points so callers can pull matching per-point colours.
    """
    pts = out["world_points"].reshape(-1, 3)
    conf = out["conf"].reshape(-1)
    finite = np.isfinite(pts).all(axis=1) & np.isfinite(conf)
    thr = np.quantile(conf[finite], conf_quantile) if finite.any() else 0.0
    keep = finite & (conf >= thr)
    return pts[keep], keep


def write_pointcloud(
    out: ReconOutput, out_path: Path, views: np.ndarray | None = None, conf_quantile: float = 0.5
) -> int:
    """Write the fused confident world points to an ASCII PLY (optionally coloured by ``views``)."""
    from PIL import Image  # noqa: PLC0415

    n, h, w = out["conf"].shape
    xyz, keep = fused_points(out, conf_quantile)
    if views is not None:
        cols = [
            np.asarray(Image.fromarray(views[i]).resize((w, h), Image.BILINEAR)).reshape(-1, 3)
            for i in range(n)
        ]
        rgb = np.concatenate(cols)[keep].astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 200, dtype=np.uint8)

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
