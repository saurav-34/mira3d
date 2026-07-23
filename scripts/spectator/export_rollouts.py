"""Phase 2 (plan3): export world-model rollouts as per-player frames + action streams.

The reconstruction pipeline (Phase 3+) consumes rendered video: for each timestep it needs the 4
synchronised player views as image files, plus the action stream that produced them. This script runs
the world model (or, in ``--mode real``, passes ground-truth clips straight through) and dumps exactly
that layout, one directory per rollout::

    <output-dir>/rollout_XXXX/
        frame_NNNNN_p{0..3}.png    per-player RGB frame, player-id ordered (matches the model's tiling)
        actions.json               per-player key/mouse streams + the key vocabulary
        meta.json                  match_ids, perspectives, mode, n_context_frames, model tag

``--mode dream`` bootstraps from each clip's context frames and lets the model hallucinate forward
(the headline setting). ``--mode real`` writes the clip's own frames — the evaluation anchor that has
physics-log GT (score reconstructed trajectories against it via ``mira.spectator.arena``).

Both 5B and 343M are driven the same way; for the matched-pair distillation comparison, run twice with
the same ``--seed`` and the same checkpoint's dataset config (identical context + action streams).

Usage::

    pixi run python scripts/spectator/export_rollouts.py <ckpt> --num-rollouts 8 --num-frames 100 \
        --output-dir out/rollouts_343m --mode dream
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from einops import rearrange

if TYPE_CHECKING:
    from mira.data.batch import VideoActionBatch
    from mira.world_model.latent_world_model import LatentWorldModel

logger = logging.getLogger(__name__)
CONFIG_FILENAME = "world_model_config.yaml"


def load_run_config(checkpoint_path: Path):
    """The training run's config saved two dirs above the .pth (same convention as the offline eval)."""
    from omegaconf import OmegaConf  # noqa: PLC0415

    config_path = checkpoint_path.parents[1] / CONFIG_FILENAME
    if not config_path.exists():
        raise FileNotFoundError(f"Could not find {CONFIG_FILENAME} at {config_path}.")
    return OmegaConf.load(config_path)


def build_loader(cfg, model: "LatentWorldModel", *, clip_len: int, batch_size: int, seed: int):
    """Held-out eval loader from the checkpoint's dataset config (fixed seed, replays excluded)."""
    from mira.data.training_loader import create_loader  # noqa: PLC0415

    fs = cfg.dataset.get("frame_size")
    return create_loader(
        index_path=cfg.dataset.test_index,
        clip_len=clip_len,
        target_fps=model.config.video.fps,
        action_fps=model.config.actions.target_fps,
        n_players=getattr(model, "n_players", 1),
        batch_size=batch_size,
        num_workers=cfg.dataloader.num_workers,
        shuffle_buffer_size=cfg.dataloader.shuffle_buffer_size,
        frame_size=tuple(fs) if fs is not None else None,
        valid_keys=list(model.config.actions.valid_keys),
        seed=seed,
        exclude_replays=True,
        infinite=True,
    )


def _to_uint8_bpthwc(video: torch.Tensor, n_players: int) -> torch.Tensor:
    """(b*p, T, C, H, W) in [0,1] float OR uint8 -> (b, p, T, H, W, C) uint8, players grouped per batch."""
    if video.dtype != torch.uint8:
        video = (video.clamp(0, 1) * 255).round().to(torch.uint8)
    return rearrange(video, "(b p) t c h w -> b p t h w c", p=n_players)


def _actions_payload(batch: "VideoActionBatch", n_players: int, b_idx: int) -> list[dict[str, Any]]:
    """Per-player action streams for rollout ``b_idx``: key presses, mouse, and the key vocabulary."""
    a = batch.actions
    keys = rearrange(a.key_presses, "(b p) t k -> b p t k", p=n_players)[b_idx]
    mouse = rearrange(a.mouse_movements, "(b p) t m -> b p t m", p=n_players)[b_idx]
    valid_keys = list(a.config.valid_keys)
    return [
        {
            "player": p,
            "valid_keys": valid_keys,
            "key_presses": keys[p].to(torch.int32).cpu().tolist(),  # (T, n_keys)
            "mouse_movements": mouse[p].float().cpu().tolist(),  # (T, 2)
        }
        for p in range(n_players)
    ]


def save_rollout(
    out_dir: Path,
    frames_p_t_hwc: torch.Tensor,  # (p, T, H, W, C) uint8
    actions: list[dict[str, Any]],
    meta: dict[str, Any],
) -> None:
    from PIL import Image  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    n_players, n_frames = frames_p_t_hwc.shape[:2]
    for t in range(n_frames):
        for p in range(n_players):
            img = frames_p_t_hwc[p, t].cpu().numpy()
            Image.fromarray(img).save(out_dir / f"frame_{t:05d}_p{p}.png")
    (out_dir / "actions.json").write_text(json.dumps(actions))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=str, help="Checkpoint path or W&B run URL.")
    p.add_argument("--mode", choices=["dream", "real"], default="dream", help="Model rollout vs GT passthrough.")
    p.add_argument("--num-rollouts", type=int, default=8, help="How many rollouts to export.")
    p.add_argument("--num-frames", type=int, default=100, help="Frames per rollout (>= n_context_frames).")
    p.add_argument("--batch-size", type=int, default=1, help="Rollouts generated per forward pass.")
    p.add_argument("--seed", type=int, default=1234, help="Loader seed (fix it to match 5B/343M pairs).")
    p.add_argument("--n-diffusion-steps", type=int, default=None, help="Override rollout diffusion steps.")
    p.add_argument("--output-dir", type=Path, default=Path("out/rollouts"))
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()

    from mira.inference.loading import load_world_model  # noqa: PLC0415
    from mira.training.checkpoints import resolve_checkpoint  # noqa: PLC0415
    from mira.world_model.config import WorldModelInferenceConfig  # noqa: PLC0415

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = resolve_checkpoint(args.checkpoint).resolve()
    cfg = load_run_config(checkpoint)
    model, _ = load_world_model(checkpoint, device=device)
    model = model.eval()
    n_players = getattr(model, "n_players", 1)
    logger.info("Loaded %s (n_players=%d) on %s", checkpoint, n_players, device)

    stride = model.temporal_downsampling
    clip_len = model.config.n_context_frames + args.num_frames * stride
    n_batches = -(-args.num_rollouts // args.batch_size)  # ceil
    loader = build_loader(cfg, model, clip_len=clip_len, batch_size=args.batch_size * n_players, seed=args.seed)

    inf_cfg = WorldModelInferenceConfig()
    if args.n_diffusion_steps is not None:
        inf_cfg = inf_cfg.model_copy(update={"n_diffusion_steps": args.n_diffusion_steps})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    it = iter(loader)
    rollout_idx = 0
    for _ in range(n_batches):
        batch, metadata = next(it)
        batch = batch.to(device)

        with torch.no_grad():
            if args.mode == "dream":
                outputs = model.inference(batch, config=inf_cfg, progress_bar=True)
                video = model.decode_to_video(outputs.z_t)  # (b*p, T, C, H, W) [0,1]
            else:  # real: ground-truth passthrough
                video = batch.video  # (b*p, T, C, H, W) uint8

        frames = _to_uint8_bpthwc(video, n_players)  # (b, p, T, H, W, C) uint8
        b = frames.shape[0]
        for bi in range(b):
            if rollout_idx >= args.num_rollouts:
                break
            group = metadata[bi * n_players : (bi + 1) * n_players]
            meta = {
                "mode": args.mode,
                "checkpoint": str(checkpoint),
                "n_players": n_players,
                "n_context_frames": model.config.n_context_frames,
                "n_frames": int(frames.shape[2]),
                "match_ids": [getattr(m, "match_id", None) for m in group],
                "perspectives": [getattr(m, "perspective", None) for m in group],
                "player_ids": [getattr(m, "player_id", None) for m in group],
            }
            save_rollout(
                args.output_dir / f"rollout_{rollout_idx:04d}",
                frames[bi],
                _actions_payload(batch, n_players, bi),
                meta,
            )
            logger.info("wrote rollout_%04d (%s, match %s)", rollout_idx, args.mode, meta["match_ids"][0])
            rollout_idx += 1

    logger.info("Done: %d rollouts -> %s", rollout_idx, args.output_dir)


if __name__ == "__main__":
    main()
