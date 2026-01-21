# -*- coding: utf-8 -*-
"""OpenRouter Chat model class (OpenAI-compatible).

This wrapper initializes the OpenAI AsyncClient with OpenRouter-specific
base URL and API key while reusing the OpenAIChatModel's request/parse logic.
"""

import os
from typing import Any, Literal

from ._openai_model import OpenAIChatModel
from ._model_base import ChatModelBase
from ..types import JSONSerializableObject


class OpenRouterChatModel(OpenAIChatModel):
    """OpenRouter chat model built on top of OpenAI compatibility.

    It only overrides client initialization to set `base_url` and read
    credentials from `OPENROUTER_API_KEY` and `OPENROUTER_BASE_URL`.
    """

    def __init__(
        self,
        model_name: str,
        api_key: str | None = None,
        stream: bool = True,
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
        organization: str | None = None,
        client_args: dict | None = None,
        generate_kwargs: dict[str, JSONSerializableObject] | None = None,
    ) -> None:
        """Initialize the OpenRouter client with OpenAI compatibility.

        Args:
            model_name (str): Target model name on OpenRouter.
            api_key (str | None): API key; falls back to `OPENROUTER_API_KEY`.
            stream (bool): Enable streaming output.
            reasoning_effort (Literal["low","medium","high"] | None):
                Optional reasoning effort for compatible models.
            organization (str | None): Optional organization identifier.
            client_args (dict | None): Extra kwargs forwarded to client.
            generate_kwargs (dict[str, JSONSerializableObject] | None):
                Extra generation kwargs, e.g. temperature.
        """

        # Call the parent initializer to set base fields and defaults
        super().__init__(
            model_name=model_name,
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY"),
            stream=stream,
            reasoning_effort=reasoning_effort,
            organization=organization,
            client_args=client_args,
            generate_kwargs=generate_kwargs,
        )

        # Reconstruct the client with OpenRouter base URL
        import openai

        base_url = os.environ.get(
            "OPENROUTER_BASE_URL",
            "https://openrouter.ai/api/v1",
        )

        # Ensure the API key is sourced from provided arg or env
        effective_api_key = api_key or os.environ.get("OPENROUTER_API_KEY")

        self.client = openai.AsyncClient(
            api_key=effective_api_key,
            organization=organization,
            base_url=base_url,
            **(client_args or {}),
        )