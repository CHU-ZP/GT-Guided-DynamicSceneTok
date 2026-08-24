import warnings

import hydra
from omegaconf import DictConfig

from .model.diffusion_wrapper import DiffusionWrapper
from .runner import run

warnings.filterwarnings("ignore", category=FutureWarning)


@hydra.main(version_base=None, config_path="../config", config_name="main")
def main(cfg: DictConfig) -> None:
    run(
        cfg,
        DiffusionWrapper,
        logger_kind="tensorboard",
        show_predict_progress=True,
    )


if __name__ == "__main__":
    main()
