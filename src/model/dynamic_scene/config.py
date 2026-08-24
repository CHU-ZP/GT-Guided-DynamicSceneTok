from dataclasses import dataclass


@dataclass
class MaskGuidedDynamicSceneCfg:
    enabled: bool = False
    num_static_tokens: int = 192
    num_dynamic_tokens: int = 64
    num_context_time_groups: int = 4
    time_num_frequencies: int = 8
    dynamic_dropout_prob: float = 0.0
    static_consistency_weight: float = 0.0
    temporal_smoothness_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.num_context_time_groups < 1:
            raise ValueError("num_context_time_groups must be positive")
        if self.num_static_tokens < 1 or self.num_dynamic_tokens < 1:
            raise ValueError("Static and dynamic token counts must be positive")
        if self.num_dynamic_tokens % self.num_context_time_groups:
            raise ValueError(
                "num_dynamic_tokens must be divisible by num_context_time_groups"
            )
        if self.time_num_frequencies < 1:
            raise ValueError("time_num_frequencies must be positive")
        if not 0.0 <= self.dynamic_dropout_prob <= 1.0:
            raise ValueError("dynamic_dropout_prob must be in [0, 1]")
        if self.static_consistency_weight < 0:
            raise ValueError("static_consistency_weight must be non-negative")
        if self.temporal_smoothness_weight < 0:
            raise ValueError("temporal_smoothness_weight must be non-negative")

    @property
    def total_tokens(self) -> int:
        return self.num_static_tokens + self.num_dynamic_tokens

    @property
    def dynamic_tokens_per_group(self) -> int:
        return self.num_dynamic_tokens // self.num_context_time_groups


@dataclass
class RegionLossCfg:
    """Foreground/background-balanced reconstruction objective."""

    enabled: bool = False
    background_weight: float = 1.0
    foreground_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.background_weight < 0 or self.foreground_weight < 0:
            raise ValueError("Region loss weights must be non-negative")
        if self.enabled and self.background_weight + self.foreground_weight == 0:
            raise ValueError("At least one region loss weight must be positive")
