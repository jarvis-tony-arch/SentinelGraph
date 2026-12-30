import pytest
from pydantic import ValidationError

from sentinelgraph.config.settings import (
    DEFAULT_CONFIG_FILE,
    PROJECT_ROOT,
    Settings,
    load_settings,
)


def test_default_yaml_matches_code_defaults():
    # configs/default.yaml documents the defaults; it must not drift from them.
    assert load_settings(DEFAULT_CONFIG_FILE) == Settings()


def test_relative_paths_resolve_against_repo_root():
    settings = Settings()
    assert settings.paths.auth_file == PROJECT_ROOT / "data/raw/auth.txt.gz"


def test_custom_yaml(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text("model:\n  contamination: 0.1\ndata:\n  nrows: 1000\n")
    settings = load_settings(path)
    assert settings.model.contamination == 0.1
    assert settings.data.nrows == 1000
    assert settings.rules.failed_login_threshold == 5  # untouched default


def test_env_overrides_yaml(tmp_path, monkeypatch):
    path = tmp_path / "exp.yaml"
    path.write_text("model:\n  contamination: 0.1\n")
    monkeypatch.setenv("SENTINELGRAPH_MODEL__CONTAMINATION", "0.3")
    assert load_settings(path).model.contamination == 0.3


@pytest.mark.parametrize(
    "yaml_text",
    [
        "model:\n  contamination: 0.9\n",  # out of range
        "model:\n  contamination: 0.1\n  contamnation: 0.2\n",  # typo -> unknown key
        "model:\n  features: [not_a_feature]\n",
        "data:\n  nrows: 0\n",
    ],
)
def test_invalid_config_rejected(tmp_path, yaml_text):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml_text)
    with pytest.raises(ValidationError):
        load_settings(path)


def test_non_mapping_yaml_rejected(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError, match="mapping"):
        load_settings(path)


def test_missing_config_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing.yaml")


def test_assignment_is_validated():
    settings = Settings()
    with pytest.raises(ValidationError):
        settings.model.contamination = -1
