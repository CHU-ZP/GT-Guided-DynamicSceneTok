from __future__ import annotations

from pathlib import Path
from typing import Literal

import hydra
from colorama import Fore
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.loggers.logger import Logger
from omegaconf import DictConfig, OmegaConf
from torch import load, manual_seed

from .config import RootCfg, load_typed_root_config
from .dataset.data_module import DataModule
from .global_cfg import set_cfg
from .misc.graceful_exit import GracefulExitCallback
from .misc.local_logger import LocalLogger
from .misc.step_tracker import StepTracker
from .misc.wandb_tools import update_checkpoint_path
from .profiler import get_profiler

LoggerKind = Literal["tensorboard", "wandb"]


def _output_dir() -> Path:
    runtime = hydra.core.hydra_config.HydraConfig.get()["runtime"]
    return Path(runtime["output_dir"])


def _build_logger(
    cfg_dict: DictConfig,
    output_dir: Path,
    kind: LoggerKind,
) -> tuple[Logger, list]:
    callbacks = []
    logger_cfg = cfg_dict.get("wandb") if kind == "wandb" else cfg_dict.logger
    if not logger_cfg or not logger_cfg.get("activated", False):
        return LocalLogger(output_dir / "local"), callbacks

    callbacks.append(LearningRateMonitor(logging_interval="step", log_momentum=True))
    if kind == "tensorboard":
        logger = TensorBoardLogger(save_dir=str(output_dir), name="", version="")
        logger.log_hyperparams(OmegaConf.to_container(cfg_dict, resolve=True))
        return logger, callbacks

    from lightning.pytorch.loggers import WandbLogger

    default_logger_cfg = cfg_dict.logger
    logger = WandbLogger(
        project=logger_cfg.get("project", default_logger_cfg.project),
        mode=logger_cfg.get("mode", "online"),
        name=f"{output_dir.parent.name} ({output_dir.name})",
        id=f"{output_dir.parent.name}_{output_dir.name}",
        tags=logger_cfg.get("tags"),
        log_model=False,
        save_dir=str(output_dir),
        config=OmegaConf.to_container(cfg_dict, resolve=True),
        entity=logger_cfg.get("entity"),
    )
    return logger, callbacks


def _checkpoint_setup(cfg: RootCfg, output_dir: Path) -> tuple[Path | None, bool, list]:
    checkpoint_dir = output_dir / "checkpoints"
    callbacks = []
    if cfg.checkpointing.save:
        callbacks.extend(
            [
                ModelCheckpoint(
                    checkpoint_dir,
                    every_n_train_steps=cfg.checkpointing.every_n_train_steps,
                    save_top_k=cfg.checkpointing.save_top_k,
                    save_last=True,
                    save_on_train_epoch_end=False,
                    verbose=True,
                    enable_version_counter=False,
                ),
                GracefulExitCallback(checkpoint_dir=checkpoint_dir),
            ]
        )

    local_checkpoint = checkpoint_dir / "last.ckpt"
    if local_checkpoint.is_file():
        return local_checkpoint, True, callbacks
    return (
        update_checkpoint_path(cfg.checkpointing.load),
        cfg.checkpointing.resume,
        callbacks,
    )


def _model_kwargs(cfg: RootCfg, step_tracker: StepTracker, output_dir: Path) -> dict:
    return {
        "model_cfg": cfg.model,
        "dataset_cfg": cfg.dataset,
        "freeze_cfg": cfg.freeze,
        "optimizer_cfg": cfg.optimizer,
        "test_cfg": cfg.test,
        "train_cfg": cfg.train,
        "val_cfg": cfg.val,
        "sampler_cfg": cfg.sampler,
        "step_tracker": step_tracker,
        "output_dir": output_dir,
        "batch_size": cfg.data_loader.train.batch_size,
        "val_check_interval": cfg.trainer.val_check_interval,
        "mode": cfg.mode,
    }


def _build_model(
    wrapper: type[LightningModule],
    cfg: RootCfg,
    checkpoint_path: Path | None,
    resume: bool,
    kwargs: dict,
) -> LightningModule:
    if cfg.mode == "train" and checkpoint_path is not None and not resume:
        return wrapper.load_from_checkpoint(checkpoint_path, **kwargs)
    return wrapper(**kwargs)


def _max_steps(cfg: RootCfg, checkpoint_path: Path | None) -> int:
    step = 0
    if (
        cfg.mode == "train"
        and checkpoint_path is not None
        and checkpoint_path.is_file()
    ):
        step = load(checkpoint_path, "cpu", weights_only=False)["global_step"]
    if cfg.trainer.task_steps is None:
        return cfg.trainer.max_steps
    return min(step + cfg.trainer.task_steps, cfg.trainer.max_steps)


def _build_trainer(
    cfg: RootCfg,
    output_dir: Path,
    logger: Logger,
    callbacks: list,
    checkpoint_path: Path | None,
    *,
    show_predict_progress: bool,
) -> Trainer:
    return Trainer(
        max_epochs=-1,
        accelerator="gpu",
        logger=logger,
        devices=cfg.trainer.devices,
        num_nodes=cfg.trainer.num_nodes,
        precision=cfg.trainer.precision,
        callbacks=callbacks,
        limit_val_batches=1 if cfg.trainer.validate else 0,
        val_check_interval=(
            cfg.trainer.val_check_interval if cfg.trainer.validate else None
        ),
        check_val_every_n_epoch=None,
        enable_checkpointing=cfg.checkpointing.save,
        default_root_dir=output_dir,
        enable_progress_bar=show_predict_progress and "predict" in cfg.mode,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=_max_steps(cfg, checkpoint_path),
        strategy=cfg.trainer.strategy,
        accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
        limit_test_batches=cfg.trainer.limit_test_batches,
        profiler=get_profiler(cfg.trainer.profiler),
    )


def _run_mode(
    trainer: Trainer,
    model: LightningModule,
    data: DataModule,
    mode: str,
    checkpoint_path: Path | None,
    resume: bool,
    validate_during_training: bool,
) -> None:
    if mode == "train":
        val_loader = (
            data.val_dataloader()["standard"] if validate_during_training else None
        )
        trainer.fit(
            model,
            train_dataloaders=data.train_dataloader(),
            val_dataloaders=val_loader,
            ckpt_path=checkpoint_path if resume else None,
        )
    elif mode == "val":
        trainer.validate(model, datamodule=data, ckpt_path=checkpoint_path)
    elif mode == "test":
        trainer.test(model, datamodule=data, ckpt_path=checkpoint_path)
    elif mode == "predict_test":
        trainer.predict(
            model,
            dataloaders=data.test_dataloader(),
            ckpt_path=checkpoint_path,
        )
    elif mode == "predict_train":
        trainer.predict(
            model,
            dataloaders=data.train_dataloader(),
            ckpt_path=checkpoint_path,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


def run(
    cfg_dict: DictConfig,
    wrapper: type[LightningModule],
    *,
    logger_kind: LoggerKind,
    show_predict_progress: bool = False,
) -> None:
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    if cfg.seed is not None:
        manual_seed(cfg.seed)

    output_dir = _output_dir()
    print(f"{Fore.CYAN}Output directory: {output_dir}{Fore.RESET}")
    logger, logger_callbacks = _build_logger(cfg_dict, output_dir, logger_kind)
    checkpoint_path, resume, checkpoint_callbacks = _checkpoint_setup(cfg, output_dir)
    if resume and checkpoint_path is not None:
        print(f"Resuming from checkpoint: {checkpoint_path}")

    step_tracker = StepTracker(cfg.train.step_offset)
    model = _build_model(
        wrapper,
        cfg,
        checkpoint_path,
        resume,
        _model_kwargs(cfg, step_tracker, output_dir),
    )
    data = DataModule(cfg.dataset, cfg.data_loader, step_tracker)
    callbacks = [*logger_callbacks, *checkpoint_callbacks]

    trainer = _build_trainer(
        cfg,
        output_dir,
        logger,
        callbacks,
        checkpoint_path,
        show_predict_progress=show_predict_progress,
    )
    print(
        f"Launching {cfg.mode}: {cfg.trainer.num_nodes} node(s), "
        f"{cfg.trainer.devices} device(s) per node"
    )
    _run_mode(
        trainer,
        model,
        data,
        cfg.mode,
        checkpoint_path,
        resume,
        cfg.trainer.validate,
    )
