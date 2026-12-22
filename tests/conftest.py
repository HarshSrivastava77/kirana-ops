import pytest

from kirana.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None, app_env="test", kirana_api_key="test-key", session_secret="test-session"
    )
