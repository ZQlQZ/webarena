"""Legacy WebArena LLM helpers.

Keep optional provider dependencies lazy so the browser environment and exact
evaluators do not require an HF text-generation client or the legacy OpenAI
SDK at import time.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "generate_from_openai_completion",
    "generate_from_openai_chat_completion",
    "generate_from_huggingface_completion",
    "call_llm",
]


def __getattr__(name: str) -> Any:
    if name == "generate_from_huggingface_completion":
        from .providers.hf_utils import generate_from_huggingface_completion

        return generate_from_huggingface_completion
    if name in {
        "generate_from_openai_completion",
        "generate_from_openai_chat_completion",
    }:
        from .providers.openai_utils import (
            generate_from_openai_chat_completion,
            generate_from_openai_completion,
        )

        return {
            "generate_from_openai_completion": generate_from_openai_completion,
            "generate_from_openai_chat_completion": generate_from_openai_chat_completion,
        }[name]
    if name == "call_llm":
        from .utils import call_llm

        return call_llm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
