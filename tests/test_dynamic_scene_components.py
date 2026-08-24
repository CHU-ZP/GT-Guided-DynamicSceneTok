import pytest
import torch

from src.model.dynamic_scene import MaskGuidedDynamicSceneCfg, RegionLossCfg
from src.model.dynamic_scene.grouping import build_group_indices, resolve_time_index
from src.model.dynamic_scene.losses import balanced_region_loss
from src.model.training import clear_gradients, first_nonfinite_gradient, gradient_stats


def test_region_loss_balances_foreground_and_background() -> None:
    element_loss = torch.tensor(
        [[[[[4.0, 4.0], [2.0, 2.0]], [[4.0, 4.0], [2.0, 2.0]]]]]
    )
    mask = torch.tensor([[[[[1.0, 1.0], [0.0, 0.0]]]]])

    result = balanced_region_loss(
        element_loss,
        mask,
        foreground_weight=1.0,
        background_weight=1.0,
    )

    assert result.foreground.item() == pytest.approx(4.0)
    assert result.background.item() == pytest.approx(2.0)
    assert result.value.item() == pytest.approx(3.0)


def test_dynamic_dropout_excludes_foreground_loss() -> None:
    element_loss = torch.ones(1, 1, 1, 2, 2)
    mask = torch.ones(1, 1, 1, 2, 2)
    result = balanced_region_loss(
        element_loss,
        mask,
        foreground_weight=2.0,
        background_weight=1.0,
        dropped_dynamic=torch.tensor([True]),
    )
    assert result.value.item() == pytest.approx(0.0)


def test_region_loss_ignores_an_absent_foreground() -> None:
    element_loss = torch.full((1, 1, 1, 2, 2), 3.0)
    mask = torch.zeros(1, 1, 1, 2, 2)
    result = balanced_region_loss(
        element_loss,
        mask,
        foreground_weight=2.0,
        background_weight=1.0,
    )
    assert result.value.item() == pytest.approx(3.0)


def test_grouping_from_scene_time() -> None:
    scene_time = torch.tensor([[0.8, 0.1, 0.8, 0.1]])
    time_index = resolve_time_index(
        scene_time=scene_time,
        time_index=None,
        num_groups=2,
        batch_views=(1, 4),
        device=scene_time.device,
    )
    indices = build_group_indices(time_index, num_groups=2)
    assert indices.tolist() == [[[1, 3], [0, 2]]]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_context_time_groups": 0},
        {"num_dynamic_tokens": 3, "num_context_time_groups": 2},
        {"dynamic_dropout_prob": 1.1},
    ],
)
def test_mask_guided_config_rejects_invalid_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        MaskGuidedDynamicSceneCfg(**kwargs)


def test_region_loss_config_requires_a_positive_weight() -> None:
    with pytest.raises(ValueError):
        RegionLossCfg(enabled=True, foreground_weight=0.0, background_weight=0.0)


def test_gradient_helpers_handle_empty_and_nonfinite_gradients() -> None:
    finite = torch.nn.Parameter(torch.tensor([1.0]))
    nonfinite = torch.nn.Parameter(torch.tensor([2.0]))
    finite.grad = torch.tensor([3.0])
    nonfinite.grad = torch.tensor([float("nan")])

    assert first_nonfinite_gradient([("finite", finite), ("bad", nonfinite)]) == "bad"
    clear_gradients([finite, nonfinite])
    stats = gradient_stats([finite, nonfinite])

    assert stats.total == pytest.approx(0.0)
    assert stats.count == 2
