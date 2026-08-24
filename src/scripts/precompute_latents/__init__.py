from .config import PrecomputeDatasetCfg
from .dataset import PrecomputeDataset

LatentDatasetCfg = PrecomputeDatasetCfg


def get_latent_dataset(cfg: PrecomputeDatasetCfg, **kwargs) -> PrecomputeDataset:
    return PrecomputeDataset(cfg, **kwargs)


__all__ = ["LatentDatasetCfg", "PrecomputeDataset", "get_latent_dataset"]
