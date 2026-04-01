import sys

import pytest

from src.config_parser import ConfigParser


def test_parse_bool_override_false(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--config", "configs/sft_config.yaml", "--model.use_lora", "false"],
    )
    config = ConfigParser.parse_args("configs/sft_config.yaml")
    assert config["model"]["use_lora"] is False


def test_parse_none_default_override_to_int(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--config", "configs/sft_config.yaml", "--data.max_samples", "5"],
    )
    config = ConfigParser.parse_args("configs/sft_config.yaml")
    assert config["data"]["max_samples"] == 5
    assert isinstance(config["data"]["max_samples"], int)


def test_unknown_override_key_fails(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--config", "configs/sft_config.yaml", "--model.unknown_key", "5"],
    )
    with pytest.raises(SystemExit):
        ConfigParser.parse_args("configs/sft_config.yaml")
