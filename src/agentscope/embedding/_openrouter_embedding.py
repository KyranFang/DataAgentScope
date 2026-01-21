# -*- coding: utf-8 -*-
"""The OpenRouter embedding model class."""
import os
from typing import Any

from ._openai_embedding import OpenAITextEmbedding
from ._cache_base import EmbeddingCacheBase


class OpenRouterEmbedding(OpenAITextEmbedding):
    """OpenRouter embedding model class.

    This wrapper initializes the OpenAI AsyncClient with OpenRouter-specific
    base URL and API key while reusing the OpenAITextEmbedding's request logic.
    """

    def __init__(
        self,
        model_name: str,
        api_key: str | None = None,
        dimensions: int = 1024,
        embedding_cache: EmbeddingCacheBase | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the OpenRouter embedding model class.

        Args:
            model_name (`str`):
                The name of the embedding model.
            api_key (`str`, defaults to `None`):
                The OpenRouter API key. If not provided, it will be retrieved
                from the environment variable `OPENROUTER_API_KEY`.
            dimensions (`int`, defaults to 1024):
                The dimension of the embedding vector.
            embedding_cache (`EmbeddingCacheBase | None`, defaults to `None`):
                The embedding cache class instance.
            **kwargs (`Any`):
                Additional arguments to pass to the OpenAI AsyncClient.
        """
        # Ensure the API key is sourced from provided arg or env
        effective_api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not effective_api_key:
            raise ValueError(
                "OpenRouter API key is required. Please provide it as an "
                "argument or set the `OPENROUTER_API_KEY` environment variable.",
            )

        base_url = os.environ.get(
            "OPENROUTER_BASE_URL",
            "https://openrouter.ai/api/v1",
        )

        # Pass base_url via kwargs to OpenAITextEmbedding which passes it to
        # openai.AsyncClient
        kwargs["base_url"] = base_url

        super().__init__(
            api_key=effective_api_key,
            model_name=model_name,
            dimensions=dimensions,
            embedding_cache=embedding_cache,
            **kwargs,
        )
