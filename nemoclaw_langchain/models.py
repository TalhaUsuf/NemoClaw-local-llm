# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM and embedding model setup using OpenAI-compatible endpoints."""

from __future__ import annotations

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from nemoclaw_langchain.config import (
    DEFAULT_EMBEDDING_BASE_URL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
)


def get_llm(
    base_url: str = DEFAULT_LLM_BASE_URL,
    model: str = DEFAULT_LLM_MODEL,
    temperature: float = 0,
    api_key: str = "not-needed",
) -> ChatOpenAI:
    """Create a ChatOpenAI instance pointing at the production qwen3-235b endpoint."""
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
    )


def get_embeddings(
    base_url: str = DEFAULT_EMBEDDING_BASE_URL,
    model: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str = "not-needed",
) -> OpenAIEmbeddings:
    """Create an OpenAIEmbeddings instance pointing at the production Nexus endpoint."""
    return OpenAIEmbeddings(
        model=model,
        base_url=base_url,
        api_key=api_key,
        check_embedding_ctx_length=False,
    )
