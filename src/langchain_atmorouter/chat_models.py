"""AtmoRouter chat model for LangChain."""

from __future__ import annotations

import os
from typing import Any, Literal

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import LangSmithParams
from langchain_core.runnables import Runnable
from langchain_core.utils import from_env, secret_from_env
from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Self

from langchain_atmorouter._version import __version__

DEFAULT_API_BASE = "https://atmorouter.dev/v1"
API_KEY_ENV = "ATMOROUTER_API_KEY"
API_BASE_ENV = "ATMOROUTER_API_BASE"


class ChatAtmoRouter(BaseChatOpenAI):  # type: ignore[override]
    """Chat model for the AtmoRouter OpenAI-compatible API.

    Setup:
        ```bash
        pip install langchain-atmorouter
        export ATMOROUTER_API_KEY="..."   # create one at https://atmorouter.dev
        ```

    Example:
        ```python
        from langchain_atmorouter import ChatAtmoRouter

        model = ChatAtmoRouter(model="zai/glm-5.4", max_tokens=400)
        print(model.invoke("Say hello in Indonesian.").content)
        ```

    Model IDs use the `prefix/name` form shown in the catalog at
    https://atmorouter.dev/models (for example `zai/glm-5.4`,
    `grok/grok-4.6`, `ds/deepseek-flash`).

    Key params:
        model: AtmoRouter model ID.
        api_key / atmorouter_api_key: API key. Defaults to env `ATMOROUTER_API_KEY`.
        base_url: API base URL. Defaults to env `ATMOROUTER_API_BASE`, then
            `https://atmorouter.dev/v1`.
        temperature, max_tokens, timeout, max_retries, model_kwargs: as in
            `langchain_openai.ChatOpenAI`.
    """

    model_name: str = Field(default="zai/glm-5.4", alias="model")
    """AtmoRouter model ID, e.g. `zai/glm-5.4`."""

    openai_api_key: SecretStr | None = Field(  # type: ignore[assignment]
        alias="api_key",
        default_factory=secret_from_env(API_KEY_ENV, default=None),
    )
    """AtmoRouter API key. Read from `ATMOROUTER_API_KEY` if not passed."""

    openai_api_base: str | None = Field(
        alias="base_url",
        default_factory=from_env(API_BASE_ENV, default=DEFAULT_API_BASE),
    )
    """AtmoRouter API base URL."""

    stream_usage: bool | None = True
    """Request token usage in the final streamed chunk (on by default)."""

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def _resolve_atmorouter_api_key(cls, values: Any) -> Any:
        """Accept `atmorouter_api_key=`, fall back to env, and fail clearly.

        Runs before the parent validators so an unrelated `OPENAI_API_KEY` is
        never sent to AtmoRouter.
        """
        if not isinstance(values, dict):
            return values
        values = dict(values)
        alias_key = values.pop("atmorouter_api_key", None)
        key = values.get("api_key") or values.get("openai_api_key") or alias_key
        if key is None:
            key = os.environ.get(API_KEY_ENV) or None
        if isinstance(key, SecretStr) and not key.get_secret_value():
            key = None
        if not key:
            msg = (
                f"No AtmoRouter API key found. Set the {API_KEY_ENV} environment "
                "variable or pass api_key=... (create a key at https://atmorouter.dev)."
            )
            raise ValueError(msg)
        values.pop("openai_api_key", None)
        values["api_key"] = key
        return values

    @model_validator(mode="after")
    def _set_atmorouter_version(self) -> Self:
        """Record the package version (unique name so the parent's is kept)."""
        if hasattr(self, "_add_version"):  # langchain-core >= 1.x metadata hook
            self._add_version("langchain-atmorouter", __version__)
        return self

    @property
    def _llm_type(self) -> str:
        return "atmorouter-chat"

    @property
    def lc_secrets(self) -> dict[str, str]:
        return {"openai_api_key": API_KEY_ENV}

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        return ["langchain_atmorouter", "chat_models"]

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @property
    def lc_attributes(self) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        if self.openai_api_base and self.openai_api_base != DEFAULT_API_BASE:
            attrs["openai_api_base"] = self.openai_api_base
        return attrs

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> LangSmithParams:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "atmorouter"
        return params

    def with_structured_output(  # type: ignore[override]
        self,
        schema: Any = None,
        *,
        method: Literal["function_calling", "json_mode", "json_schema"] = "function_calling",
        include_raw: bool = False,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        """Return a runnable that formats output to match `schema`.

        Same as `ChatOpenAI.with_structured_output`, except the default
        `method` is `"function_calling"` (tool calling), which works across
        the widest range of AtmoRouter models. `"json_schema"` and
        `"json_mode"` are still available for models that support them.
        """
        return super().with_structured_output(
            schema, method=method, include_raw=include_raw, strict=strict, **kwargs
        )

    def _use_responses_api(self, payload: dict) -> bool:
        # AtmoRouter serves the Chat Completions API; only use the Responses
        # API when explicitly requested.
        return bool(self.use_responses_api)
