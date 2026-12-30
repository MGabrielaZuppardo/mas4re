"""Which dataset a run uses, and in which language its text is read.

`dataset_name` selects the adapter; `data_lang` selects the text column. The prompt language of
a run is independent of both (`RunConfig.lang`), so a Spanish text can be processed with Portuguese
prompts.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from config.settings import settings
from datasets.base import DatasetAdapter
from datasets.integrity import DeclaredHash, verify
from datasets.priorespa import PrioReSpaAdapter
from datasets.promise import PromiseAdapter
from datasets.promise_plus import PromisePlusAdapter
from domain.enums import Lang

PROMISE = "promise"
PROMISE_PLUS = "promise_plus"
PRIORESPA = "priorespa"

DATASET_NAMES = (PROMISE, PROMISE_PLUS, PRIORESPA)

_DEFAULT_DATA_LANG: dict[str, Lang] = {
    PROMISE: Lang.PT,
    PROMISE_PLUS: Lang.EN,
    PRIORESPA: Lang.ES,
}

# The exact files the study declares. A file with another content is refused before any model call.
# Promise+: written by scripts/prepare_promise_plus.py. PrioReSpa: Zenodo record 15552978, which
# publishes an MD5. The Portuguese files are derived locally and have no declared hash.
_DECLARED_HASHES: dict[tuple[str, Lang], DeclaredHash] = {
    (PROMISE_PLUS, Lang.EN): DeclaredHash(
        "sha256", "c56cfeb61c57747bc8932c288430be748c8788bf1a1fd3accd297f3f44ba931d"
    ),
    (PRIORESPA, Lang.ES): DeclaredHash("md5", "050ba11f931d1f8354291831b5a50b0d"),
}


def default_data_lang(dataset_name: str) -> Lang:
    """The language the dataset's own text is in (what a run reads unless told otherwise)."""
    _require_known(dataset_name)
    return _DEFAULT_DATA_LANG[dataset_name]


def default_path(dataset_name: str, data_lang: Lang | None = None) -> str:
    _require_known(dataset_name)
    if dataset_name == PROMISE:
        return settings.promise_dataset_path
    if dataset_name == PROMISE_PLUS:
        return settings.promise_plus_dataset_path
    language = data_lang or default_data_lang(dataset_name)
    if language is Lang.PT:
        return settings.priorespa_pt_dataset_path
    return settings.priorespa_dataset_path


def declared_hash(dataset_name: str, data_lang: Lang | None = None) -> DeclaredHash | None:
    _require_known(dataset_name)
    return _DECLARED_HASHES.get((dataset_name, data_lang or default_data_lang(dataset_name)))


def build_adapter(
    dataset_name: str, path: str | Path | None = None, data_lang: Lang | None = None
) -> DatasetAdapter:
    """The reader of a dataset. Raises DatasetHashError if the file is not the declared one."""
    _require_known(dataset_name)
    language = data_lang or default_data_lang(dataset_name)
    resolved = path or default_path(dataset_name, language)
    builders: dict[str, Callable[[], DatasetAdapter]] = {
        PROMISE: lambda: _promise(resolved, language),
        PROMISE_PLUS: lambda: PromisePlusAdapter(resolved, language),
        PRIORESPA: lambda: PrioReSpaAdapter(resolved, language),
    }
    adapter = builders[dataset_name]()
    verify(resolved, declared_hash(dataset_name, language))
    return adapter


def _promise(path: str | Path, data_lang: Lang) -> DatasetAdapter:
    if data_lang is not Lang.PT:
        raise ValueError(f"The PROMISE file used here has its text in PT, not {data_lang!r}")
    return PromiseAdapter(path=path)


def _require_known(dataset_name: str) -> None:
    if dataset_name not in DATASET_NAMES:
        raise ValueError(f"Unknown dataset {dataset_name!r}. Available: {list(DATASET_NAMES)}")
