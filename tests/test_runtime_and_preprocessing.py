from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from src.config import load_typed_config
from src.misc.local_logger import LocalLogger
from src.scripts.preprocess_dataset import PreprocessCfg


def test_local_logger_preserves_existing_output(tmp_path: Path) -> None:
    output_dir = tmp_path / "local"
    output_dir.mkdir()
    sentinel = output_dir / "existing.txt"
    sentinel.write_text("keep", encoding="utf-8")

    logger = LocalLogger(output_dir)

    assert logger.root == output_dir
    assert sentinel.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize(
    ("config_name", "encoder", "source"),
    [
        ("va_re10k", "va", "re10k"),
        ("va_dl3dv", "va", "dl3dv"),
        ("videodc_re10k", "videodc", "re10k"),
        ("videodc_dl3dv", "videodc", "dl3dv"),
        ("wan_re10k", "wan", "re10k"),
        ("wan_dl3dv", "wan", "dl3dv"),
    ],
)
def test_preprocessing_configs_share_one_typed_pipeline(
    config_name: str,
    encoder: str,
    source: str,
) -> None:
    config_dir = Path(__file__).parents[1] / "config" / "scripts"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        raw = compose(
            config_name="preprocess_config",
            overrides=[f"dataset={config_name}"],
        )
    cfg = load_typed_config(raw, PreprocessCfg)

    assert cfg.dataset.encoder_name == encoder
    assert cfg.dataset.source_name == source
