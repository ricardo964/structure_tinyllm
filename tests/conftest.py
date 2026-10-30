import pytest

def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: downloads and runs real Hugging Face models")
