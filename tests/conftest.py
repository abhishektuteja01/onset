import pytest

from onset import config


@pytest.fixture(scope="session")
def cfg():
    return config.load()


def needs(path):
    """Skip a test when local data (not in git) is missing."""
    return pytest.mark.skipif(not path.exists(), reason=f"{path} not found; see 'Running it' in PROJECT.md")
