from dataclasses import dataclass
from typing import Any

from jaxtyping import Float
from torch import Tensor, concat


@dataclass
class CameraInputs:
    intrinsics: Float[Tensor, "batch view 3 3"]
    extrinsics: Float[Tensor, "batch view 4 4"]

    def __getitem__(self, index: Any) -> "CameraInputs":
        return type(self)(
            intrinsics=self.intrinsics[index], extrinsics=self.extrinsics[index]
        )

    def flatten(self):
        return concat(
            [self.extrinsics.flatten(2, 3), self.intrinsics.flatten(2, 3)], dim=-1
        )

    def __len__(self) -> int:
        return self.intrinsics.shape[1]


@dataclass
class DenoiserInputs:
    view: Float[Tensor, "batch view _ height width"]
    pose: CameraInputs
    timestep: Float[Tensor, "batch view"]
    state: Float[Tensor, "batch num _"] | None = None
    scene_time: Float[Tensor, "batch view"] | None = None


@dataclass
class CompressorInputs:
    view: Float[Tensor, "batch view channel height width"]
    pose: CameraInputs
    mask: Float[Tensor, "batch view"] | None = None
    gt_motion_mask: Float[Tensor, "batch view 1 height width"] | None = None
    scene_time: Float[Tensor, "batch view"] | None = None
    time_index: Tensor | None = None


@dataclass
class SceneGeneratorInputs:
    view: Float[Tensor, "batch view _ height width"]
    pose: CameraInputs
    anchor_pose: CameraInputs
    timestep: Float[Tensor, "batch view"] | None = None
    state: Float[Tensor, "batch num _"] | None = None
