"""Which library indexes vectors here: DiskANN where diskannpy installs, exact numpy search elsewhere."""

import importlib.machinery

from config import Config, get_logger

logger = get_logger(__name__)

DISKANN, EXACT = "diskann", "exact"
_warned = False


def diskann_available() -> bool:
    """Whether diskannpy is installed, without importing it.

    Searches sys.path, not sys.modules, so a stand-in a test put there does not count.
    """
    try:
        return importlib.machinery.PathFinder.find_spec("diskannpy") is not None
    except (ImportError, ValueError):
        return False


def vector_backend() -> str:
    """`Config.VECTOR_BACKEND` resolved: "auto" is DiskANN when installed; DiskANN asked for but missing is exact."""
    global _warned
    wanted = Config.VECTOR_BACKEND
    if wanted == EXACT:
        return EXACT
    if diskann_available():
        return DISKANN
    if wanted == DISKANN and not _warned:
        _warned = True
        logger.warning(
            "ATLAS_VECTOR_BACKEND=diskann, but diskannpy is not installed on this platform; "
            "using exact search"
        )
    return EXACT
