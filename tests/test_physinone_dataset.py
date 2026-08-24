from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from download.PhysInOne.download import want_this_file
from src.dataset.physinone import DatasetPhysInOne, DatasetPhysInOneCfg


class FakeSampler:
    def __init__(self) -> None:
        self.num_context_views = 4
        self.num_target_views = 2
        self.generator = torch.Generator().manual_seed(0)
        self.cfg = SimpleNamespace(temporal_downsample=1)


def write_camera(scene: Path, camera_index: int, frames: int = 4) -> None:
    name = f"CineCamera_{camera_index}"
    (scene / name / "rgb").mkdir(parents=True)
    (scene / name / "seg").mkdir(parents=True)
    metadata = {
        "img_h": 16,
        "img_w": 16,
        "camera_angle_x": 0.8,
        "frames": [],
    }
    for frame in range(frames):
        transform = np.eye(4, dtype=np.float32)
        transform[0, 3] = camera_index
        metadata["frames"].append({"transform_matrix": transform.tolist()})
        rgb = np.full((16, 16, 3), 30 * camera_index + frame, dtype=np.uint8)
        Image.fromarray(rgb).save(scene / name / "rgb" / f"{frame:04d}.jpg")
        segmentation = np.zeros((16, 16), dtype=np.uint8)
        segmentation[4:12, 4:12] = 128
        np.savez_compressed(scene / name / "seg" / f"{frame:04d}.npz", segmentation)
    (scene / f"blender_{name}.json").write_text(json.dumps(metadata))


class PhysInOneDatasetTest(unittest.TestCase):
    def test_synchronized_multicamera_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scene = root / "test" / "example_trajectory"
            for camera_index in range(3):
                write_camera(scene, camera_index)

            cfg = DatasetPhysInOneCfg(
                name="physinone",
                root=root,
                shape=[8, 8],
                view_sampler=SimpleNamespace(),
                augment=False,
                precomputed_latents={"context": False, "target": False},
                cameras_are_circular=False,
                num_context_times=2,
                target_frames=2,
            )
            dataset = DatasetPhysInOne(cfg, "test", FakeSampler())
            sample = dataset[0]

            self.assertEqual(sample["context"]["latent"].shape, (4, 3, 8, 8))
            self.assertEqual(sample["target"]["latent"].shape, (2, 3, 8, 8))
            self.assertEqual(sample["context"]["gt_motion_mask"].shape, (4, 1, 8, 8))
            self.assertEqual(set(sample["context"]["time_index"].tolist()), {0, 1})
            self.assertEqual(set(sample["context"]["camera_index"].tolist()), {1, 2})
            self.assertEqual(set(sample["target"]["camera_index"].tolist()), {0})
            self.assertGreater(sample["target"]["gt_motion_mask"].sum().item(), 0)

    def test_downloader_selects_all_synchronized_cameras(self):
        static_rgb = "scene/CineCamera_7/rgb/0000.jpg"
        moving_seg = "scene/CineCamera_Moving/seg/0000.npz"
        self.assertTrue(want_this_file(static_rgb, camera_mode="all"))
        self.assertFalse(want_this_file(static_rgb, camera_mode="moving"))
        self.assertTrue(want_this_file(moving_seg, camera_mode="moving"))
        self.assertTrue(
            want_this_file("scene/example_trajectory.json", camera_mode="all")
        )


if __name__ == "__main__":
    unittest.main()
