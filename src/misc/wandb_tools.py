from pathlib import Path


def update_checkpoint_path(path: str | None) -> Path | None:
    return Path(path) if path is not None else None


def log_tensor_as_video(logger, tensor, name, fps, step, caption=None) -> None:
    video = tensor.detach().clamp(0, 1)
    if hasattr(logger, "log_video"):
        captions = caption if isinstance(caption, list) else [str(caption or "video")]
        captions = (captions * len(video))[: len(video)]
        logger.log_video(
            key=name,
            videos=list(video),
            fps=[fps] * len(video),
            caption=captions,
            step=step,
            format=["mp4"] * len(video),
        )
        return

    logger.experiment.add_video(
        tag=name,
        vid_tensor=video,
        global_step=step,
        fps=fps,
    )
    if caption is not None:
        logger.experiment.add_text(f"{name}_caption", str(caption), global_step=step)
