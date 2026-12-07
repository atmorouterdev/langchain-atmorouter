"""LangChain integration for AtmoRouter (https://atmorouter.dev)."""

from langchain_atmorouter._version import __version__
from langchain_atmorouter.chat_models import DEFAULT_API_BASE, ChatAtmoRouter

__all__ = ["DEFAULT_API_BASE", "ChatAtmoRouter", "__version__"]
