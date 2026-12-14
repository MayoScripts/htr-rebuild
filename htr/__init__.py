"""htr: algorithms-first handwriting recognition for English and Hindi."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("htr-rebuild")
except PackageNotFoundError:  # source tree that was never installed
    __version__ = "0.0.0"
