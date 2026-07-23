"""mira.spectator: external, reconstruction-based 3D/4D analysis of MIRA rollouts.

This package implements "spectator mode" (plan3): rather than probing the world model's internal
activations, it treats a rollout as ordinary rendered video and reconstructs the scene from the 4
synchronised player views with a feed-forward multi-view model (VGGT). The recovered
``static arena + 5 rigid objects (ball + 4 cars) with per-frame 6-DoF poses`` representation is the
game's true state format, and can be scored against the dataset's physics logs on real clips or
checked for internal cross-view / temporal consistency on dreamed clips.

Submodules:
    arena  — canonical Rocket League arena constants + physics-log ground-truth extraction (the
             metric world frame and the calibration target for the whole instrument).
    recon  — feed-forward multi-view reconstruction backends (VGGT / VGGT-Omega) returning a uniform
             geometry bundle (world points, confidence, camera extrinsics/intrinsics).

Nothing here imports VGGT at module load; the reconstruction entry points import it lazily so the
package stays importable (for the physics-GT / calibration side) without the heavy dependency.
"""

from . import arena, recon

__all__ = ["arena", "recon"]
