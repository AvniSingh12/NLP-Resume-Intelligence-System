
import pytest
import yaml

from app import config as config_module


def test_load_config_returns_valid_settings():
    settings = config_module.load_config()

    assert settings["project"]["name"] == "NLP Resume Intelligence"
    assert sum(settings["matching"].values()) == pytest.approx(1.0)
    assert settings["limits"]["max_resume_chars"] > 0
    assert settings["limits"]["max_jd_chars"] > 0


def test_load_config_rejects_invalid_weights(tmp_path, monkeypatch):
    settings = config_module.load_config()

    settings["matching"]["keyword_weight"] = 0.50

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(settings),
        encoding="utf-8",
    )

    monkeypatch.setattr(config_module, "CONFIG_PATH", config_path)

    with pytest.raises(ValueError, match="add up to 1.0"):
        config_module.load_config()


def test_load_config_rejects_invalid_character_limits(tmp_path, monkeypatch):
    settings = config_module.load_config()

    settings["limits"]["max_resume_chars"] = 0

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(settings),
        encoding="utf-8",
    )

    monkeypatch.setattr(config_module, "CONFIG_PATH", config_path)

    with pytest.raises(ValueError, match="positive integer"):
        config_module.load_config()
