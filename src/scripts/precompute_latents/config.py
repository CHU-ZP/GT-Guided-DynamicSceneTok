from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PrecomputeDatasetName = Literal[
    "va_re10k",
    "va_dl3dv",
    "videodc_re10k",
    "videodc_dl3dv",
    "wan_re10k",
    "wan_dl3dv",
]


@dataclass
class PrecomputeDatasetCfg:
    name: PrecomputeDatasetName
    ckpt_path: Path
    image_shape: list[int]
    data_root: Path
    min_frames: int
    downsample_factors: list[int]
    num_workers: int = 8
    subset: str = ""
    encode_batch_size: int = 16

    def __post_init__(self) -> None:
        if len(self.image_shape) != 2 or min(self.image_shape) < 1:
            raise ValueError("image_shape must contain two positive dimensions")
        if self.min_frames < 1:
            raise ValueError("min_frames must be positive")
        if not self.downsample_factors or min(self.downsample_factors) < 1:
            raise ValueError("downsample_factors must contain positive integers")
        if self.num_workers < 1 or self.encode_batch_size < 1:
            raise ValueError("Worker and batch counts must be positive")

    @property
    def encoder_name(self) -> Literal["va", "videodc", "wan"]:
        return self.name.rsplit("_", 1)[0]

    @property
    def source_name(self) -> Literal["re10k", "dl3dv"]:
        return self.name.rsplit("_", 1)[1]
