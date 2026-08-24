from dataclasses import dataclass
from pathlib import Path

import hydra
from omegaconf import DictConfig
from tqdm import tqdm

from src.config import load_typed_config
from src.global_cfg import set_cfg
from src.scripts.precompute_latents import LatentDatasetCfg, get_latent_dataset


@dataclass
class PreprocessCfg:
    dataset: LatentDatasetCfg
    stage: str
    index: int = 0
    size: int | None = None
    output_dir: Path = Path("")
    flip: bool = False


@hydra.main(
    version_base=None,
    config_path="../../config/scripts",
    config_name="preprocess_config",
)
def main(cfg_dict: DictConfig) -> None:
    cfg = load_typed_config(cfg_dict, PreprocessCfg)
    set_cfg(cfg_dict)
    dataset = get_latent_dataset(
        cfg=cfg.dataset,
        stage=cfg.stage,
        index=cfg.index,
        size=cfg.size,
        output_dir=cfg.output_dir,
        flip=cfg.flip,
    )
    description = f"Preprocessing shard {cfg.index}"
    for index in tqdm(range(len(dataset)), desc=description):
        dataset[index]


if __name__ == "__main__":
    main()
