from pathlib import Path

from node_runtime.detection.visual.ensemble import resolve_model_artifact_path


def test_resolve_user_model_cache_path_expands_home(monkeypatch, tmp_path):
    home = tmp_path / "edge-user"
    monkeypatch.setenv("HOME", str(home))
    resolved = resolve_model_artifact_path("~/.local/share/awarespan/models/general.onnx", tmp_path / "repo")
    assert resolved == home / ".local/share/awarespan/models/general.onnx"


def test_resolve_environment_model_cache_path(monkeypatch, tmp_path):
    cache = tmp_path / "model-cache"
    monkeypatch.setenv("AWARESPAN_MODEL_CACHE", str(cache))
    resolved = resolve_model_artifact_path("$AWARESPAN_MODEL_CACHE/general.onnx", tmp_path / "repo")
    assert resolved == cache / "general.onnx"


def test_resolve_repository_relative_path(tmp_path):
    repo = tmp_path / "repo"
    resolved = resolve_model_artifact_path("shared/models/yolov8n.pt", repo)
    assert resolved == repo / "shared/models/yolov8n.pt"
