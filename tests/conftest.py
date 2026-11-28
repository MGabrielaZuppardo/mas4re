from pathlib import Path

import pytest
import typer.rich_utils

from config.settings import settings
from datasets.promise import PromiseAdapter

SAMPLE_N = 15


@pytest.fixture(autouse=True)
def plain_cli_output(monkeypatch):
    """O Typer força cores no GitHub Actions; sem isso a CLI emite escapes ANSI nas mensagens."""
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")


@pytest.fixture(scope="session")
def priorespa_csv() -> Path:
    """O PrioReSpa.csv não é versionado (licença não confirmada); testes que o leem são pulados."""
    path = Path(settings.priorespa_dataset_path)
    if not path.exists():
        pytest.skip(f"PrioReSpa.csv ausente em {path}")
    return path


@pytest.fixture(scope="session")
def promise_adapter():
    return PromiseAdapter(path=settings.promise_dataset_path)


@pytest.fixture(scope="session")
def promise_sample(promise_adapter):
    """15 requisitos reais do PROMISE NFR+ para testes de integração."""
    return promise_adapter.load_sample(n=SAMPLE_N, seed=42)


@pytest.fixture(scope="session")
def promise_full(promise_adapter):
    """Dataset completo — apenas testes pesados."""
    return promise_adapter.load()
