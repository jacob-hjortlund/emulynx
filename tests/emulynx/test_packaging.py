import emulynx


def test_version():
    """Check to see that we can get the package version"""
    assert emulynx.__version__ is not None
