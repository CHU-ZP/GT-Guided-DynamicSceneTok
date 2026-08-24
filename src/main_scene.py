import warnings

import hydra
from omegaconf import DictConfig

from .model.scene_wrapper import SceneWrapper
from .runner import run

warnings.filterwarnings("ignore", category=FutureWarning)


@hydra.main(version_base=None, config_path="../config", config_name="main")
def main(cfg: DictConfig) -> None:
    run(cfg, SceneWrapper, logger_kind="wandb")


if __name__ == "__main__":
    main()
