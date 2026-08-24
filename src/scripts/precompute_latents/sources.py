from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from PIL import Image

from src.misc.camera_utils import (
    convert_images,
    convert_poses,
    reflect_views,
    rescale_and_crop,
)
from src.misc.dl3dv_utils import load_metadata

from .config import PrecomputeDatasetCfg


@dataclass(frozen=True)
class SceneBatch:
    name: str
    images: torch.Tensor
    intrinsics: torch.Tensor
    extrinsics: torch.Tensor


class SceneSource(ABC):
    def __init__(
        self,
        cfg: PrecomputeDatasetCfg,
        stage: str,
        index: int,
        size: int | None,
        flip: bool,
    ) -> None:
        self.cfg = cfg
        self.stage = stage
        self.flip = flip
        self.chunks = self._find_chunks(index, size)

    @abstractmethod
    def _find_chunks(self, index: int, size: int | None) -> list[Path]: ...

    @abstractmethod
    def iter_scenes(self, index: int) -> Iterator[SceneBatch]: ...

    def _prepare(
        self,
        name: str,
        images: torch.Tensor,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
    ) -> SceneBatch | None:
        if min(images.shape[-2:]) < 256:
            print(f"Skipping {name}: image shape {tuple(images.shape)} is too small")
            return None
        images, intrinsics = rescale_and_crop(
            images,
            intrinsics,
            tuple(self.cfg.image_shape),
        )
        if self.flip:
            images, extrinsics = reflect_views(images, extrinsics)
        return SceneBatch(name, images, intrinsics, extrinsics)

    def __len__(self) -> int:
        return len(self.chunks)


def _slice(values: list[Path], index: int, size: int | None) -> list[Path]:
    if size is None:
        return values
    return values[index * size : (index + 1) * size]


class RE10KSource(SceneSource):
    def _find_chunks(self, index: int, size: int | None) -> list[Path]:
        chunks = sorted((self.cfg.data_root / self.stage).glob("*.torch"))
        return _slice(chunks, index, size)

    def iter_scenes(self, index: int) -> Iterator[SceneBatch]:
        for data in torch.load(self.chunks[index], weights_only=True):
            extrinsics, intrinsics = convert_poses(data["cameras"])
            images = convert_images(data["images"], preprocess_fn=_image_to_tensor)
            prepared = self._prepare(data["key"], images, intrinsics, extrinsics)
            if prepared is not None:
                yield prepared


class DL3DVSource(SceneSource):
    def _find_chunks(self, index: int, size: int | None) -> list[Path]:
        if self.stage == "train":
            root = self.cfg.data_root / self.stage / self.cfg.subset
            chunks = sorted(path for path in root.glob("*") if path.is_dir())
        else:
            root = self.cfg.data_root / self.stage
            chunks = sorted(root.glob("*/nerfstudio"))
        return _slice(chunks, index, size)

    @staticmethod
    def _load_image(path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB")).copy()
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    def iter_scenes(self, index: int) -> Iterator[SceneBatch]:
        chunk = self.chunks[index]
        image_paths = sorted((chunk / "images_4").iterdir())
        with ThreadPoolExecutor(max_workers=self.cfg.num_workers) as executor:
            images = torch.stack(list(executor.map(self._load_image, image_paths)))

        metadata = load_metadata(chunk / "transforms.json")
        extrinsics, intrinsics = convert_poses(metadata["cameras"])
        name = chunk.parent.name if chunk.name == "nerfstudio" else chunk.name
        prepared = self._prepare(
            name,
            images.float() / 255,
            intrinsics,
            extrinsics,
        )
        if prepared is not None:
            yield prepared


def build_source(
    cfg: PrecomputeDatasetCfg,
    stage: str,
    index: int,
    size: int | None,
    flip: bool,
) -> SceneSource:
    source_type = {"re10k": RE10KSource, "dl3dv": DL3DVSource}[cfg.source_name]
    return source_type(cfg, stage, index, size, flip)


def _image_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255
    return torch.from_numpy(array).permute(2, 0, 1)
