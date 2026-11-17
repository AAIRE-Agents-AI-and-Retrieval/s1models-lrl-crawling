"""No fixed /home path in the code; data root and key file from env vars."""
import importlib
import os

import pytest


def test_data_root_from_env(monkeypatch, tmp_path):
    from src import paths
    monkeypatch.setenv("LRL_DATA", str(tmp_path))
    try:
        importlib.reload(paths)
        assert paths.data_path("models", "m.bin") == os.path.join(str(tmp_path), "models", "m.bin")
    finally:
        monkeypatch.delenv("LRL_DATA")
        importlib.reload(paths)
    assert paths.DATA == os.path.expanduser(os.path.join("~", "lrl-crawl-data"))


def test_relative_model_path_is_under_data_root(monkeypatch):
    from src.loop_crawler import load_config
    from src.paths import data_path
    monkeypatch.delenv("LRL_GLOTLID_MODEL", raising=False)
    assert load_config()["glotlid_model_path"] == data_path("models", "model_v3.bin")
    monkeypatch.setenv("LRL_GLOTLID_MODEL", "/x/model.bin")
    assert load_config()["glotlid_model_path"] == "/x/model.bin"


def test_key_only_from_env(monkeypatch, tmp_path):
    from src.jev_scorer import KEY_NAME, JevError, load_key
    monkeypatch.delenv(KEY_NAME, raising=False)
    monkeypatch.delenv("LRL_ENV_FILE", raising=False)
    with pytest.raises(JevError):
        load_key()  # no default key file
    f = tmp_path / "k.env"
    f.write_text("%s=fake-test-value\n" % KEY_NAME)
    monkeypatch.setenv("LRL_ENV_FILE", str(f))
    assert load_key() == "fake-test-value"
