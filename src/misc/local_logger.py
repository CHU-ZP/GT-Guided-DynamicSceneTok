from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from lightning.pytorch.loggers.logger import Logger
from lightning.pytorch.utilities import rank_zero_only
from PIL import Image
from torchvision.io import write_video


class LocalLogger(Logger):
    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = Path(root)

    @property
    def experiment(self) -> "LocalLogger":
        return self

    @property
    def name(self) -> str:
        return "local"

    @property
    def version(self) -> int:
        return 0

    @rank_zero_only
    def log_hyperparams(self, params: Any) -> None:
        return None

    @rank_zero_only
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        return None

    @rank_zero_only
    def log_image(
        self,
        key: str,
        images: list[Any],
        step: int | None = None,
        **_: Any,
    ) -> None:
        if step is None:
            raise ValueError("step is required when logging images locally")
        for index, image in enumerate(images):
            path = self.root / key / f"{index:02}_{step:06}.png"
            path.parent.mkdir(exist_ok=True, parents=True)
            Image.fromarray(np.asarray(image)).save(path)

    @rank_zero_only
    def log_video(
        self,
        key: str,
        videos: list[Any],
        fps: list[int],
        caption: list[str],
        step: int | None,
        format: list[str],
        **_: Any,
    ) -> None:
        if step is None:
            raise ValueError("step is required when logging videos locally")
        for index, video in enumerate(videos):
            tensor = torch.as_tensor(video).detach().cpu()
            if tensor.shape[1] in (1, 3, 4):
                tensor = tensor.permute(0, 2, 3, 1)
            if tensor.is_floating_point():
                tensor = (tensor.clamp(0, 1) * 255).to(torch.uint8)
            path = self.root / key / f"{caption[index]}_{step:06}.{format[index]}"
            path.parent.mkdir(exist_ok=True, parents=True)
            write_video(
                filename=str(path),
                video_array=tensor,
                fps=fps[index],
                video_codec="libx264",
                options={"crf": "20"},
            )

    def add_video(
        self,
        tag: str,
        vid_tensor: torch.Tensor,
        global_step: int,
        fps: int,
    ) -> None:
        self.log_video(
            tag,
            list(vid_tensor),
            [fps] * len(vid_tensor),
            [f"video_{index:02}" for index in range(len(vid_tensor))],
            global_step,
            ["mp4"] * len(vid_tensor),
        )

    def add_text(self, *_: Any, **__: Any) -> None:
        return None
