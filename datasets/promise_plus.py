from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from datasets.base import DatasetAdapter
from domain.enums import Lang, NFRCategory, RequirementType
from domain.models import Requirement

logger = logging.getLogger(__name__)

SOURCE = "PROMISE_PLUS"

_REQUIRED = {
    "id",
    "ProjectID",
    "grupo_projeto",
    "origem",
    "ambiente",
    "tipo_software",
    "RequirementText",
    "tipo",
    "class",
    "amostra",
}
_SAMPLE_FLAG = {"True": True, "False": False}


class PromisePlusAdapter(DatasetAdapter):
    """Promise+ in English, from the clean file of scripts/prepare_promise_plus.py.

    `load()` returns the fixed sample of the study (column `amostra`), the same requirements in the
    same order for every condition, model and run.

    Metadata used by the analysis: `project_group` is the unit the bootstrap resamples, and
    `population_weight` restores the F/NF proportion of the whole clean file, since the sample
    keeps every NF but only part of the F.

    Reference: Silva et al. (2024), SBES, doi:10.5753/sbes.2024.3427. Data: Zenodo 12805484.
    """

    def __init__(self, path: Path | str, data_lang: Lang = Lang.EN) -> None:
        if data_lang is not Lang.EN:
            raise ValueError(f"Promise+ has its text in EN, not {data_lang!r}")
        self.path = Path(path)
        logger.info("PromisePlusAdapter inicializado | path=%s", self.path)

    @property
    def name(self) -> str:
        return "Promise+"

    def load(self) -> list[Requirement]:
        df = self._read()
        sample = df[df["amostra"]]
        weights = (df["tipo"].value_counts() / sample["tipo"].value_counts()).to_dict()
        requirements = [self._to_requirement(row, weights) for _, row in sample.iterrows()]
        logger.info("Promise+ carregado | amostra=%d de %d", len(requirements), len(df))
        return requirements

    def _read(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(
                f"Promise+ não encontrado: {self.path}\n"
                "Gere o arquivo com: python -m scripts.prepare_promise_plus"
            )
        # Everything is read as text: project ids such as "49b" and blank fields stay as written.
        df = pd.read_csv(self.path, encoding="utf-8", dtype=str, keep_default_na=False)
        if missing := _REQUIRED - set(df.columns):
            raise ValueError(
                f"Colunas obrigatórias ausentes em {self.path.name}: {sorted(missing)}"
            )
        if not df["id"].is_unique:
            raise ValueError("id deve ser único: ele identifica o requisito em todas as execuções")
        if unknown := set(df["amostra"]) - set(_SAMPLE_FLAG):
            raise ValueError(f"amostra deve ser True ou False, há também {sorted(unknown)}")
        df["amostra"] = df["amostra"].map(_SAMPLE_FLAG).astype(bool)
        return df

    @staticmethod
    def _to_requirement(row: pd.Series, weights: dict[str, float]) -> Requirement:  # type: ignore[type-arg]
        # Both enums raise on an unknown label: a class is never dropped or merged in silence.
        requirement_type, category = RequirementType(row["tipo"]), NFRCategory(row["class"])
        if (requirement_type is RequirementType.FUNCTIONAL) != (category is NFRCategory.FUNCTIONAL):
            raise ValueError(
                f"{row['id']}: tipo {row['tipo']} não combina com classe {row['class']}"
            )
        return Requirement(
            id=row["id"],
            text=row["RequirementText"],
            source=SOURCE,
            metadata={
                "label_type": requirement_type.value,
                "label_category": category.value,
                "ground_truth_type": requirement_type,
                "ground_truth_category": category,
                "project": row["ProjectID"],
                "project_group": row["grupo_projeto"],
                "origin": row["origem"],
                "environment": row["ambiente"] or None,
                "software_type": row["tipo_software"] or None,
                "population_weight": weights[row["tipo"]],
            },
        )
