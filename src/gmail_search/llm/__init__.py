"""Local-LLM backend abstraction.

`summarize.py` (and any other caller) asks for a `Backend` via
`get_backend()` and calls `backend.chat(...)` without caring whether
the transport is Ollama, vLLM, or something else. Each backend handles
its own HTTP, request shaping, response parsing, and lifecycle.

Select the backend via the LLM_BACKEND env var:
    export LLM_BACKEND=vllm     # default
    export LLM_BACKEND=ollama
"""

from __future__ import annotations

import os

from gmail_search.llm.backend import Backend


def get_backend() -> Backend:
    """Return the configured backend instance (fresh each call — cheap,
    stateless configuration). Lifecycle (spawn/teardown) is opt-in per
    backend via the context-manager protocol on the returned object.
    """
    from gmail_search.manifest import manifest_config_from_env

    if manifest_config_from_env() is not None:
        from gmail_search.llm.manifest import ManifestBackend

        return ManifestBackend()
    name = os.environ.get("LLM_BACKEND", "vllm").lower()
    if name == "ollama":
        from gmail_search.llm.ollama import OllamaBackend

        return OllamaBackend()
    if name == "vllm":
        from gmail_search.llm.vllm import VLLMBackend

        return VLLMBackend()
    if name == "openrouter":
        from gmail_search.llm.openrouter import OpenRouterBackend

        return OpenRouterBackend()
    raise ValueError(f"unknown LLM_BACKEND: {name!r} (expected 'vllm', 'ollama', or 'openrouter')")


__all__ = ["Backend", "get_backend"]


def generate_background_text(prompt: str, *, json_format: bool = False) -> str:
    """Generate background labels/rankings with unchanged legacy defaults."""
    from gmail_search.manifest import manifest_config_from_env, manifest_complete

    if manifest_config_from_env() is not None:
        return manifest_complete(
            [{"role": "user", "content": prompt}],
            max_tokens=8192,
            json_format=json_format,
        )
    from google import genai

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key) if api_key else genai.Client()
    response = client.models.generate_content(
        model="gemini-3.1-flash-lite-preview", contents=prompt
    )
    return response.text
