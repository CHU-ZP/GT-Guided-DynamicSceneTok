from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import Dataset

from ..dataset import DatasetCfgCommon
from ..dtypes import Stage
from ..view_sampler import ViewSampler
from .camera import available_cameras, load_camera
from .frames import SceneFrames, ViewSpec, rgb_files


@dataclass
class DatasetPhysInOneCfg(DatasetCfgCommon):
    name: Literal["physinone"]
    root: Path | None
    num_context_times: int = 4
    target_camera_mode: Literal["static", "moving", "mixed"] = "static"
    include_moving_context: bool = False
    require_segmentation: bool = True
    dynamic_mask_min_id: int = 128
    target_frames: int | None = None

    def __post_init__(self) -> None:
        if self.num_context_times < 1:
            raise ValueError("num_context_times must be positive")
        if not 0 <= self.dynamic_mask_min_id <= 255:
            raise ValueError("dynamic_mask_min_id must be in [0, 255]")
        if self.target_frames is not None and self.target_frames < 1:
            raise ValueError("target_frames must be positive")


class DatasetPhysInOne(Dataset):
    def __init__(
        self,
        cfg: DatasetPhysInOneCfg,
        stage: Stage,
        view_sampler: ViewSampler,
        force_shuffle: bool = False,
    ) -> None:
        super().__init__()
        if cfg.root is None:
            raise ValueError("dataset.root must point to the PhysInOne dataset")
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.force_shuffle = force_shuffle
        self.root = self._stage_root(Path(cfg.root), stage)
        self.scenes = self._discover_scenes(self.root)
        if not self.scenes:
            raise FileNotFoundError(
                f"No PhysInOne scenes found under {self.root}; expected "
                "blender_CineCamera_*.json metadata"
            )

    @staticmethod
    def _stage_root(root: Path, stage: Stage) -> Path:
        for name in (stage, {"train": "Train", "val": "Val", "test": "Test"}[stage]):
            candidate = root / name
            if candidate.exists():
                return candidate
        if not root.exists():
            raise FileNotFoundError(f"PhysInOne root does not exist: {root}")
        return root

    @staticmethod
    def _discover_scenes(root: Path) -> list[Path]:
        direct = sorted(
            path
            for path in root.iterdir()
            if path.is_dir() and any(path.glob("blender_CineCamera_*.json"))
        )
        if direct:
            return direct
        return sorted({path.parent for path in root.rglob("blender_CineCamera_*.json")})

    def _randint(self, high: int, item_index: int) -> int:
        if high <= 1:
            return 0
        if self.stage == "train" or self.force_shuffle:
            return int(
                torch.randint(
                    high,
                    size=(),
                    generator=self.view_sampler.generator,
                ).item()
            )
        return (item_index * 7919) % high

    def _choose(self, values: list[str], count: int, item_index: int) -> list[str]:
        if len(values) < count:
            raise ValueError(
                f"Need {count} distinct cameras, but only found {len(values)}: {values}"
            )
        if self.stage == "train" or self.force_shuffle:
            order = torch.randperm(
                len(values),
                generator=self.view_sampler.generator,
            ).tolist()
            return [values[index] for index in order[:count]]
        offset = self._randint(len(values), item_index)
        return (values[offset:] + values[:offset])[:count]

    def _select_cameras(self, scene: Path, item_index: int) -> tuple[list[str], str]:
        cameras = available_cameras(scene)
        static = [camera for camera in cameras if camera != "CineCamera_Moving"]
        has_moving = "CineCamera_Moving" in cameras

        mode = self.cfg.target_camera_mode
        if mode == "mixed":
            mode = "moving" if has_moving and self._randint(2, item_index) else "static"
        if mode == "moving":
            if not has_moving:
                raise ValueError(f"Moving camera missing in scene {scene.name}")
            target = "CineCamera_Moving"
        else:
            if not static:
                raise ValueError(f"No static cameras found in {scene.name}")
            target = self._choose(static, 1, item_index)[0]

        context_pool = [camera for camera in static if camera != target]
        if self.cfg.include_moving_context and has_moving and mode != "moving":
            context_pool.append("CineCamera_Moving")

        num_views = self.view_sampler.num_context_views
        if num_views % self.cfg.num_context_times:
            raise ValueError(
                "num_context_views must be divisible by num_context_times "
                f"({num_views} vs {self.cfg.num_context_times})"
            )
        context = self._choose(
            context_pool,
            num_views // self.cfg.num_context_times,
            item_index + 1,
        )
        return context, target

    def _frame_window(
        self, total_frames: int, item_index: int
    ) -> tuple[list[int], list[int]]:
        temporal_downsample = int(
            getattr(self.view_sampler.cfg, "temporal_downsample", 1)
        )
        target_count = self.cfg.target_frames or (
            self.view_sampler.num_target_views * temporal_downsample
        )
        if total_frames < target_count:
            raise ValueError(
                f"Only {total_frames} frames are available; requested {target_count}"
            )

        start = self._randint(total_frames - target_count + 1, item_index + 2)
        target = torch.arange(start, start + target_count).tolist()
        context = (
            torch.linspace(
                start,
                start + target_count - 1,
                steps=self.cfg.num_context_times,
            )
            .round()
            .long()
            .tolist()
        )
        return context, target

    def __getitem__(self, item_index: int) -> dict:
        scene = self.scenes[item_index]
        context_cameras, target_camera = self._select_cameras(scene, item_index)
        target_rgb = rgb_files(scene, target_camera)
        target_c2w, _ = load_camera(scene / f"blender_{target_camera}.json")
        if not target_rgb:
            raise FileNotFoundError(
                f"No RGB frames found for {scene.name}/{target_camera}"
            )

        total_frames = min(len(target_c2w), max(target_rgb) + 1)
        context_frames, target_frames = self._frame_window(total_frames, item_index)
        context_specs: list[ViewSpec] = [
            (camera, frame, time_index)
            for time_index, frame in enumerate(context_frames)
            for camera in context_cameras
        ]
        target_specs: list[ViewSpec] = [
            (target_camera, frame, time_index)
            for time_index, frame in enumerate(target_frames)
        ]
        reader = SceneFrames(
            scene,
            shape=tuple(self.cfg.shape),
            require_segmentation=self.cfg.require_segmentation,
            dynamic_mask_min_id=self.cfg.dynamic_mask_min_id,
        )
        return {
            "scene": scene.name,
            "context": reader.load(context_specs, total_frames),
            "target": reader.load(target_specs, total_frames),
        }

    def __len__(self) -> int:
        return len(self.scenes)
