from abc import ABC, abstractmethod
from pathlib import Path
from typing import Generic, TypeVar

import torch
from torch import Tensor, nn

from ...misc.env import env_flag
from ..types import CompressorInputs

T = TypeVar("T")


class Compressor(nn.Module, ABC, Generic[T]):
    cfg: T

    def __init__(self, cfg: T) -> None:

        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def load_weights(self, path: Path | str, **kwargs):
        raise NotImplementedError()

    @abstractmethod
    def _forward(
        self,
        inputs: CompressorInputs,
        query_tokens: Tensor | None = None,
        feature_condition: Tensor | None = None,
    ) -> Tensor:

        raise NotImplementedError()

    @torch.compile(disable=env_flag("DEBUG"), fullgraph=True)
    def forward(self, inputs: CompressorInputs) -> Tensor:

        return self._forward(inputs=inputs)
