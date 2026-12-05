"""perfdigest — token-efficient access layer between profilers and LLM agents."""

from perfdigest.platform.runtime import get_server_version

__version__ = get_server_version()
__all__ = ["__version__"]
