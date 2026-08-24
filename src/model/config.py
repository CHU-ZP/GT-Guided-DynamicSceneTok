from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .autoencoder import AutoencodersCfg
from .compressor import CompressorCfg
from .denoiser import DenoiserCfg
from .dynamic_scene import MaskGuidedDynamicSceneCfg, RegionLossCfg
from .scene_generator import SceneGeneratorCfg
from .scheduler import SchedulerCfg


@dataclass
class ModelCfg:
    denoiser: DenoiserCfg
    scheduler: SchedulerCfg
    compressor: CompressorCfg | None
    autoencoders: AutoencodersCfg
    scene_scheduler: SchedulerCfg | None = None
    scene_generator: SceneGeneratorCfg | None = None
    use_cfg: bool = False
    cfg_scale: float = 3.0
    scene_cfg_scale: float = 3.0
    cfg_train: bool = True
    use_ray_encoding: bool = True
    srt_ray_encoding: bool = False
    use_plucker: bool = False
    ema: bool = False
    use_ema_sampling: bool = False
    enable_xformers_memory_efficient_attention: bool = False
    enforce_uniform_noise: bool = True
    force_clean: bool = False
    no_null_expand: bool = False
    noisy_scene_tokens: bool = False
    noise_prob: float = 0.7
    mask_context: bool = False
    mask_tokens: bool = False
    mu: float = -1.5
    sigma: float = 1.5
    optimize_ddp: bool = False
    force_incorrect: bool = False
    mask_guided_dynamic_scene: MaskGuidedDynamicSceneCfg = field(
        default_factory=MaskGuidedDynamicSceneCfg
    )
    region_loss: RegionLossCfg = field(default_factory=RegionLossCfg)


@dataclass
class LRSchedulerCfg:
    name: str
    frequency: int = 1
    interval: Literal["epoch", "step"] = "step"
    kwargs: dict[str, Any] | None = None


@dataclass
class FreezeCfg:
    denoiser: bool = False
    compressor: bool = False
    autoencoder: bool = True
    scene_generator: bool = False


@dataclass
class OptimizerCfg:
    name: str
    lr: float
    scale_lr: bool
    milestones: list[int] | None = None
    kwargs: dict[str, Any] | None = None
    scheduler: LRSchedulerCfg | list[LRSchedulerCfg] | None = None
    override_lr: float | None = None


@dataclass
class TestCfg:
    mode: (
        Literal[
            "sequential",
            "random",
            "interleave",
            "single",
            "pyramid",
            "pyramid_random",
            "autoregressive",
        ]
        | None
    )
    output_dir: str | Path
    scene_id: int | str | None = None
    generation_camera: bool = False
    window_shift: int = 1
    extrapolate_context: bool = False
    num_context_views: int = 12
    num_target_views: int = 8
    num_condition_views: int = 1
    reverse_sequence: bool = False
    scene_cfg: float = 3.0


@dataclass
class ValCfg:
    mode: list[
        Literal[
            "sequential",
            "random",
            "interleave",
            "single",
            "pyramid",
            "pyramid_random",
            "autoregressive",
        ]
    ]
    video: bool = False
    video_length: int = 64
    window_shift: int = 1
    uncertainty_scale: float = 5.2


@dataclass
class TrainCfg:
    step_offset: int
    cfg_train: bool = False
    nan_skip: bool = True
    grad_norm_skip: bool = True
    grad_norm_skip_threshold: float = 1.0
