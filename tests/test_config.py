from memtraceai.config import Settings


def test_settings_read_memtrace_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MEMTRACE_BASE_URL", "http://model.local/v1")
    monkeypatch.setenv("MEMTRACE_API_KEY", "secret")
    monkeypatch.setenv("MEMTRACE_CHAT_MODEL", "chat-test")
    monkeypatch.setenv("MEMTRACE_EMBED_MODEL", "embed-test")
    monkeypatch.setenv("MEMTRACE_DATABASE_PATH", str(tmp_path / "custom.db"))
    monkeypatch.setenv("MEMTRACE_CHAT_BASE_URL", "http://chat.local/v1")
    monkeypatch.setenv("MEMTRACE_CHAT_API_KEY", "chat-secret")
    monkeypatch.setenv("MEMTRACE_EMBED_BASE_URL", "http://embed.local/v1")
    monkeypatch.setenv("MEMTRACE_EMBED_API_KEY", "embed-secret")
    settings = Settings(_env_file=None)
    assert settings.base_url == "http://model.local/v1"
    assert settings.api_key == "secret"
    assert settings.chat_model == "chat-test"
    assert settings.embed_model == "embed-test"
    assert settings.database_path == tmp_path / "custom.db"
    assert settings.chat_base_url == "http://chat.local/v1"
    assert settings.chat_api_key == "chat-secret"
    assert settings.embed_base_url == "http://embed.local/v1"
    assert settings.embed_api_key == "embed-secret"
    assert settings.model_retries == 2
