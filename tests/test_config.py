from pydantic import ValidationError
import pytest

from src.config import Settings, settings


def test_settings_loads_from_repo_env():
    assert settings.google_api_key
    assert settings.groq_api_key
    assert settings.langfuse_secret_key
    assert settings.langfuse_public_key
    assert settings.langfuse_base_url
    assert settings.google_api_key not in repr(settings)
    assert settings.groq_api_key not in repr(settings)
    assert settings.langfuse_secret_key not in repr(settings)
    if settings.nvidia_api_key:
        assert settings.nvidia_api_key not in repr(settings)


def test_settings_supports_standard_and_legacy_env_keys(monkeypatch):
    for key in (
        "google_api_key",
        "Googel_api_key",
        "groq_api_key",
        "google_model",
        "googel_model",
        "groq_model",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("GOOGLE_API_KEY", "g-secret")
    monkeypatch.setenv("GROQ_API_KEY", "q-secret")
    monkeypatch.setenv("GOOGLE_MODEL", "gemini-test")
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-secret")
    monkeypatch.setenv("NVIDIA_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-8b")
    monkeypatch.setenv("GROQ_MODEL", "groq-test")
    monkeypatch.setenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    monkeypatch.setenv("CHUNKING_SIZE", "600")
    monkeypatch.setenv("CHUNKING_OVERLAP", "200")
    monkeypatch.setenv("SEMENTIC_SEARCH_K", "15")
    monkeypatch.setenv("KEYWORD_MATCHING_K", "10")
    monkeypatch.setenv("RERANKER_TOP_N", "8")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "lf-secret")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "lf-public")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://example.com")

    cfg = Settings(_env_file=None)
    assert cfg.google_api_key == "g-secret"
    assert cfg.google_model == "gemini-test"
    assert "g-secret" not in repr(cfg)


def test_settings_requires_secrets(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
