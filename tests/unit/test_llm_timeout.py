from __future__ import annotations

import pytest

from config.settings import settings
from llm.factory import build_llm

TIMEOUT = 123.0


@pytest.fixture(autouse=True)
def _offline_credentials(monkeypatch):
    for name, value in {
        "llm_timeout_seconds": TIMEOUT,
        "azure_openai_endpoint": "https://example.openai.azure.com",
        "azure_openai_api_key": "test-key",
        "foundry_endpoint": "https://example.services.ai.azure.com",
        "foundry_api_key": "test-key",
        "deepseek_api_key": "test-key",
        "anthropic_api_key": "test-key",
        "groq_api_key": "test-key",
    }.items():
        monkeypatch.setattr(settings, name, value)


def test_ollama_recebe_o_timeout_do_cliente():
    llm = build_llm("ollama/qwen2.5:7b")

    assert llm.client_kwargs["timeout"] == TIMEOUT


@pytest.mark.parametrize(
    ("model", "field"),
    [
        ("azure/gpt-4o-mini", "request_timeout"),
        ("foundry/gpt-4o-mini", "request_timeout"),
        ("deepseek/deepseek-chat", "request_timeout"),
        ("groq/llama-3.3-70b-versatile", "request_timeout"),
        ("anthropic/claude-haiku-4-5", "default_request_timeout"),
    ],
)
def test_providers_remotos_recebem_o_timeout(model: str, field: str):
    llm = build_llm(model)

    assert getattr(llm, field) == TIMEOUT
