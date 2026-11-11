"""Manifest generation backend retaining existing summary cache labels."""

import os

from gmail_search.manifest import manifest_complete, manifest_config_from_env


class ManifestBackend:
    def __init__(self):
        manifest_config_from_env()
        name = os.environ.get("LLM_BACKEND", "vllm").lower()
        if name == "vllm":
            from gmail_search.llm.vllm import DEFAULT_MODEL
        elif name == "ollama":
            from gmail_search.llm.ollama import DEFAULT_MODEL
        elif name == "openrouter":
            from gmail_search.llm.openrouter import DEFAULT_MODEL
        else:
            raise ValueError("Unknown LLM backend")
        self.model_id = (
            os.environ.get("PROP_LLM_MODEL", DEFAULT_MODEL)
            if name == "openrouter"
            else DEFAULT_MODEL
        )

    def chat(self, client, messages, *, max_tokens, json_format=False):
        return manifest_complete(
            messages, max_tokens=max_tokens, json_format=json_format, client=client
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None
