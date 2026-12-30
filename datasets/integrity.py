"""Refuses a dataset file whose content is not the one the study declares."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


class DatasetHashError(ValueError):
    """The dataset file differs from the declared one."""


@dataclass(frozen=True)
class DeclaredHash:
    algorithm: str
    digest: str

    def of(self, path: Path) -> str:
        return hashlib.new(self.algorithm, path.read_bytes(), usedforsecurity=False).hexdigest()


def verify(path: str | Path, declared: DeclaredHash | None) -> None:
    """Raise unless the file has the declared hash. A missing file is left to the reader, whose
    error says how to get it."""
    path = Path(path)
    if not path.exists():
        return
    if declared is None:
        logger.warning("Dataset sem hash declarado, conteúdo não conferido | path=%s", path)
        return
    found = declared.of(path)
    if found != declared.digest:
        raise DatasetHashError(
            f"{path} não é o arquivo declarado: {declared.algorithm} {found}, "
            f"esperado {declared.digest}"
        )
