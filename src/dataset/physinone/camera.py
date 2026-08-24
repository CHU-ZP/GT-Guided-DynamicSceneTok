from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

_STATIC_CAMERA = re.compile(r"CineCamera_(\d+)")


def camera_sort_key(name: str) -> tuple[int, int]:
    if name == "CineCamera_Moving":
        return (1, 0)
    match = _STATIC_CAMERA.fullmatch(name)
    return (0, int(match.group(1))) if match else (2, 0)


def camera_index(name: str) -> int:
    match = _STATIC_CAMERA.fullmatch(name)
    return int(match.group(1)) if match else -1


def available_cameras(scene: Path) -> list[str]:
    cameras = []
    for path in scene.glob("CineCamera_*"):
        metadata = scene / f"blender_{path.name}.json"
        if path.is_dir() and (path / "rgb").exists() and metadata.exists():
            cameras.append(path.name)
    return sorted(cameras, key=camera_sort_key)


def load_camera(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    height, width = int(metadata["img_h"]), int(metadata["img_w"])
    focal = 0.5 * width / np.tan(0.5 * float(metadata["camera_angle_x"]))
    intrinsic = torch.eye(3, dtype=torch.float32)
    intrinsic[0, 0] = float(focal / width)
    intrinsic[1, 1] = float(focal / height)
    intrinsic[0, 2] = 0.5
    intrinsic[1, 2] = 0.5

    blender_to_opencv = np.diag([1, -1, -1, 1]).astype(np.float32)
    extrinsics = [
        torch.from_numpy(
            np.asarray(frame["transform_matrix"], dtype=np.float32) @ blender_to_opencv
        )
        for frame in metadata["frames"]
    ]
    c2w = torch.stack(extrinsics).float()
    return c2w, intrinsic[None].repeat(len(c2w), 1, 1)
