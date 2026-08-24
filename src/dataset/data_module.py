from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np
import torch
from lightning import LightningDataModule
from torch import Generator
from torch.utils.data import DataLoader, Dataset, IterableDataset, default_collate

from ..misc.step_tracker import StepTracker
from . import DatasetCfg, get_dataset
from .dtypes import Stage
from .validation_wrapper import ValidationWrapper


@dataclass
class DataLoaderStageCfg:
    name: Literal["train", "test", "val"]
    shuffle: bool = True
    batch_size: int = 16
    max_batches: int = -1
    num_workers: int = 4
    prefetch_factor: int | None = None
    pin_memory: bool = False
    seed: int | None = None
    interval: int | None = None
    persistent_workers: bool = False
    full_reference_metrics: list[str] | None = None
    general_reference_metrics: list[str] | None = None


def _default_val_loaders() -> dict[str, DataLoaderStageCfg]:
    return {
        "standard": DataLoaderStageCfg(
            name="val",
            interval=5000,
            max_batches=1,
            batch_size=8,
        ),
        "evaluate": DataLoaderStageCfg(
            name="val",
            interval=50000,
            max_batches=32,
            batch_size=32,
            shuffle=False,
            seed=0,
        ),
    }


@dataclass
class DataLoaderCfg:
    train: DataLoaderStageCfg
    test: DataLoaderStageCfg
    val: dict[str, DataLoaderStageCfg] = field(default_factory=_default_val_loaders)


DatasetShim = Callable[[Dataset, Stage], Dataset]


def worker_init_fn(_: int) -> None:
    worker = torch.utils.data.get_worker_info()
    if worker is None:
        return
    seed = int(worker.seed) % (2**32 - 1)
    random.seed(seed)
    np.random.seed(seed)


def collate_with_context(batch: list) -> object:
    try:
        return default_collate(batch)
    except RuntimeError as error:
        scenes = [item.get("scene") for item in batch if isinstance(item, dict)]
        raise RuntimeError(f"Failed to collate scenes: {scenes}") from error


class DataModule(LightningDataModule):
    def __init__(
        self,
        dataset_cfg: DatasetCfg,
        data_loader_cfg: DataLoaderCfg,
        step_tracker: StepTracker | None = None,
        dataset_shim: DatasetShim = lambda dataset, _: dataset,
    ) -> None:
        super().__init__()
        self.dataset_cfg = dataset_cfg
        self.data_loader_cfg = data_loader_cfg
        self.step_tracker = step_tracker
        self.dataset_shim = dataset_shim

    @staticmethod
    def _generator(cfg: DataLoaderStageCfg) -> Generator | None:
        if cfg.seed is None:
            return None
        generator = Generator()
        generator.manual_seed(cfg.seed)
        return generator

    def _dataset(
        self,
        stage: Stage,
        cfg: DataLoaderStageCfg,
        generator: Generator | None,
    ) -> Dataset:
        dataset = get_dataset(
            self.dataset_cfg,
            stage,
            self.step_tracker,
            generator,
            force_shuffle=cfg.shuffle,
        )
        return self.dataset_shim(dataset, stage)

    @staticmethod
    def _loader(
        dataset: Dataset,
        cfg: DataLoaderStageCfg,
        generator: Generator | None,
        *,
        drop_last: bool = False,
    ) -> DataLoader:
        shuffle = cfg.shuffle and not isinstance(dataset, IterableDataset)
        return DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            num_workers=cfg.num_workers,
            generator=generator,
            worker_init_fn=worker_init_fn,
            persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
            prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
            pin_memory=cfg.pin_memory,
            drop_last=drop_last,
            collate_fn=collate_with_context,
        )

    def train_dataloader(self) -> DataLoader:
        cfg = self.data_loader_cfg.train
        generator = self._generator(cfg)
        return self._loader(
            self._dataset("train", cfg, generator),
            cfg,
            generator,
            drop_last=True,
        )

    def val_dataloader(self) -> dict[str, DataLoader]:
        loaders = {}
        for index, (name, cfg) in enumerate(self.data_loader_cfg.val.items()):
            generator = self._generator(cfg)
            dataset = self._dataset("val", cfg, generator)
            if index == 0:
                dataset = ValidationWrapper(dataset, cfg.batch_size)
            loaders[name] = self._loader(dataset, cfg, generator)
        return loaders

    def test_dataloader(self) -> DataLoader:
        cfg = self.data_loader_cfg.test
        generator = self._generator(cfg)
        return self._loader(self._dataset("test", cfg, generator), cfg, generator)

    def predict_dataloader(self) -> DataLoader:
        cfg = self.data_loader_cfg.test
        generator = self._generator(cfg)
        dataset = get_dataset(
            self.dataset_cfg,
            "test",
            self.step_tracker,
            generator,
            force_shuffle=False,
        )
        return self._loader(self.dataset_shim(dataset, "test"), cfg, generator)
