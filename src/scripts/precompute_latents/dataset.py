from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import PrecomputeDatasetCfg
from .encoders import build_encoder
from .sources import SceneBatch, build_source


class PrecomputeDataset(Dataset):
    def __init__(
        self,
        cfg: PrecomputeDatasetCfg,
        stage: str,
        index: int = 0,
        size: int | None = None,
        output_dir: Path = Path(""),
        flip: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.flip = flip
        self.output_dir = Path(output_dir) / stage
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.source = build_source(cfg, stage, index, size, flip)
        self.encoder = build_encoder(cfg)

    def _save(
        self,
        downsample: int,
        scene: SceneBatch,
        latents: torch.Tensor,
        used_frames: int,
    ) -> None:
        output_dir = self.output_dir / str(downsample)
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_flipped" if self.flip else ""
        np.savez(
            output_dir / f"{scene.name}{suffix}.npz",
            latent=latents.to(torch.float16).numpy(),
            extrinsics=scene.extrinsics[::downsample][:used_frames]
            .to(torch.float16)
            .numpy(),
            intrinsics=scene.intrinsics[::downsample][:used_frames]
            .to(torch.float16)
            .numpy(),
        )

    def _encode_scene(self, scene: SceneBatch) -> None:
        if len(scene.images) != len(scene.extrinsics):
            print(
                f"Skipping {scene.name}: {len(scene.images)} images but "
                f"{len(scene.extrinsics)} camera poses"
            )
            return

        for downsample in self.cfg.downsample_factors:
            images = scene.images[::downsample]
            if len(images) < self.cfg.min_frames:
                print(
                    f"Skipping {scene.name} at {downsample}x: "
                    f"{len(images)} frames, need {self.cfg.min_frames}"
                )
                continue
            try:
                latents, used_frames = self.encoder.encode(images)
            except ValueError as error:
                print(f"Skipping {scene.name} at {downsample}x: {error}")
                continue
            if not torch.isfinite(latents).all():
                print(f"Skipping {scene.name} at {downsample}x: non-finite latents")
                continue
            self._save(downsample, scene, latents, used_frames)

    def __getitem__(self, index: int) -> None:
        for scene in self.source.iter_scenes(index):
            self._encode_scene(scene)

    def __len__(self) -> int:
        return len(self.source)
