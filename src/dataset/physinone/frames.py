from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.misc.camera_utils import rescale_and_crop

from .camera import camera_index, load_camera

ViewSpec: TypeAlias = tuple[str, int, int]

_RGB_SUFFIXES = {".jpg", ".jpeg", ".png"}
_SEGMENTATION_SUFFIXES = {".npz", ".npy", ".png"}


def indexed_files(path: Path, suffixes: set[str]) -> dict[int, Path]:
    if not path.exists():
        return {}

    files = {}
    for file_path in path.iterdir():
        if file_path.suffix.lower() not in suffixes:
            continue
        try:
            files[int(file_path.stem)] = file_path
        except ValueError:
            continue
    return files


def rgb_files(scene: Path, camera: str) -> dict[int, Path]:
    return indexed_files(scene / camera / "rgb", _RGB_SUFFIXES)


def _load_array(path: Path) -> np.ndarray:
    value = np.load(path)
    if not isinstance(value, np.lib.npyio.NpzFile):
        return value
    try:
        preferred = ("segmentation", "seg", "mask", "arr_0")
        key = next((key for key in preferred if key in value.files), value.files[0])
        return value[key]
    finally:
        value.close()


def _resize_mask(mask: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    _, _, height_in, width_in = mask.shape
    height_out, width_out = shape
    scale = max(height_out / height_in, width_out / width_in)
    scaled_shape = (round(height_in * scale), round(width_in * scale))
    mask = F.interpolate(mask.float(), size=scaled_shape, mode="nearest")
    row = (scaled_shape[0] - height_out) // 2
    col = (scaled_shape[1] - width_out) // 2
    return mask[..., row : row + height_out, col : col + width_out]


class SceneFrames:
    def __init__(
        self,
        scene: Path,
        *,
        shape: tuple[int, int],
        require_segmentation: bool,
        dynamic_mask_min_id: int,
    ) -> None:
        self.scene = scene
        self.shape = shape
        self.require_segmentation = require_segmentation
        self.dynamic_mask_min_id = dynamic_mask_min_id
        self._cameras: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._rgb: dict[str, dict[int, Path]] = {}
        self._segmentation: dict[str, dict[int, Path]] = {}

    def _prepare_camera(self, camera: str) -> None:
        if camera in self._cameras:
            return
        self._cameras[camera] = load_camera(self.scene / f"blender_{camera}.json")
        self._rgb[camera] = rgb_files(self.scene, camera)
        self._segmentation[camera] = indexed_files(
            self.scene / camera / "seg",
            _SEGMENTATION_SUFFIXES,
        )

    def _load_rgb(self, camera: str, frame: int) -> torch.Tensor:
        path = self._rgb[camera].get(frame)
        if path is None:
            raise IndexError(f"Frame {frame} missing for {self.scene.name}/{camera}")
        array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
        return torch.from_numpy(array).permute(2, 0, 1)

    def _load_mask(
        self,
        camera: str,
        frame: int,
        image_shape: tuple[int, int],
    ) -> torch.Tensor:
        path = self._segmentation[camera].get(frame)
        if path is None:
            if self.require_segmentation:
                raise FileNotFoundError(
                    f"Segmentation missing for {self.scene.name}/{camera}/{frame:04d}"
                )
            return torch.zeros((1, *image_shape), dtype=torch.float32)

        segmentation = (
            np.asarray(Image.open(path))
            if path.suffix.lower() == ".png"
            else _load_array(path)
        )
        segmentation = np.asarray(segmentation).squeeze()
        if segmentation.ndim == 3:
            segmentation = segmentation[..., 0]
        mask = (segmentation >= self.dynamic_mask_min_id).astype(np.float32)
        return torch.from_numpy(mask)[None]

    def load(self, specifications: list[ViewSpec], total_frames: int) -> dict:
        images = []
        masks = []
        extrinsics = []
        intrinsics = []
        frame_indices = []
        time_indices = []
        camera_indices = []

        for camera, frame, local_time in specifications:
            self._prepare_camera(camera)
            c2w, camera_intrinsics = self._cameras[camera]
            if frame >= len(c2w):
                raise IndexError(
                    f"Frame {frame} missing for {self.scene.name}/{camera}"
                )

            image = self._load_rgb(camera, frame)
            images.append(image)
            masks.append(self._load_mask(camera, frame, tuple(image.shape[-2:])))
            extrinsics.append(c2w[frame])
            intrinsics.append(camera_intrinsics[frame])
            frame_indices.append(frame)
            time_indices.append(local_time)
            camera_indices.append(camera_index(camera))

        image_tensor = torch.stack(images).float()
        intrinsic_tensor = torch.stack(intrinsics).float()
        image_tensor, intrinsic_tensor = rescale_and_crop(
            image_tensor,
            intrinsic_tensor,
            self.shape,
        )
        frame_tensor = torch.tensor(frame_indices, dtype=torch.long)
        return {
            "extrinsics": torch.stack(extrinsics).float(),
            "intrinsics": intrinsic_tensor,
            "latent": image_tensor,
            "gt_motion_mask": _resize_mask(torch.stack(masks), self.shape),
            "scene_time": frame_tensor.float() / max(total_frames - 1, 1),
            "time_index": torch.tensor(time_indices, dtype=torch.long),
            "camera_index": torch.tensor(camera_indices, dtype=torch.long),
            "frame_index": frame_tensor,
            "index": frame_tensor,
        }
