from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from src.model.autoencoder.autoencoder_videodc import VideoDCKwargsCfg
from src.model.autoencoder.autoencoder_wan import (
    AutoencoderWan,
    AutoencoderWanCfg,
    WanKwargsCfg,
)
from src.model.autoencoder.vavae.vavae import AutoencoderVA
from src.model.autoencoder.videodcae import AutoencoderVideoDC

from .config import PrecomputeDatasetCfg


class LatentEncoder(ABC):
    def __init__(self, cfg: PrecomputeDatasetCfg) -> None:
        self.cfg = cfg
        self.model = self._load_model()

    @abstractmethod
    def _load_model(self): ...

    @abstractmethod
    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, int]: ...


class VAEncoder(LatentEncoder):
    def _load_model(self):
        print(f"Loading VA-VAE from {self.cfg.ckpt_path}")
        return AutoencoderVA(None).from_pretrained(self.cfg.ckpt_path).cuda().eval()

    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, int]:
        latents = []
        with torch.inference_mode():
            for batch in torch.split(images, self.cfg.encode_batch_size):
                distribution = self.model.encode(2 * batch.cuda() - 1).latent_dist
                latents.append(distribution.sample().cpu().float())
        return torch.cat(latents).contiguous(), len(images)


class VideoDCEncoder(LatentEncoder):
    def _load_model(self):
        print(f"Loading VideoDC-AE from {self.cfg.ckpt_path}")
        model_cfg = VideoDCKwargsCfg(
            from_scratch=True,
            use_spatial_tiling=True,
            use_temporal_tiling=True,
            spatial_tile_size=256,
            temporal_tile_size=16,
            tile_overlap_factor=0.0,
        )
        return (
            AutoencoderVideoDC(model_cfg)
            .from_pretrained(str(self.cfg.ckpt_path))
            .to("cuda", dtype=torch.bfloat16)
            .eval()
        )

    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, int]:
        used_frames = len(images) // 4 * 4
        if used_frames == 0:
            raise ValueError("VideoDC-AE requires at least four frames")
        inputs = 2 * images[:used_frames][None].cuda().to(torch.bfloat16) - 1
        with torch.inference_mode():
            latents = self.model.encode(inputs)
        return latents[0].cpu(), used_frames


class WanEncoder(LatentEncoder):
    chunk_size = 17

    def _load_model(self):
        print(f"Loading Wan 2.2 VAE from {self.cfg.ckpt_path}")
        model_cfg = AutoencoderWanCfg(
            name="wan",
            pretrained_from=str(self.cfg.ckpt_path),
            kwargs=WanKwargsCfg(
                in_channels=3,
                latent_channels=48,
                scaling_factor=1.0,
            ),
        )
        return (
            AutoencoderWan(model_cfg)
            .from_pretrained(str(self.cfg.ckpt_path))
            .cuda()
            .to(torch.bfloat16)
            .eval()
        )

    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, int]:
        used_frames = len(images) // self.chunk_size * self.chunk_size
        if used_frames == 0:
            raise ValueError(f"Wan VAE requires at least {self.chunk_size} frames")
        inputs = 2 * images[:used_frames].cuda().to(torch.bfloat16) - 1
        with torch.inference_mode():
            latents = [
                self.model.encode(chunk[None])
                for chunk in torch.split(inputs, self.chunk_size)
            ]
        return torch.concat(latents, dim=1).cpu(), used_frames


def build_encoder(cfg: PrecomputeDatasetCfg) -> LatentEncoder:
    encoder_type = {
        "va": VAEncoder,
        "videodc": VideoDCEncoder,
        "wan": WanEncoder,
    }[cfg.encoder_name]
    return encoder_type(cfg)
