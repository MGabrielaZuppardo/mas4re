"""F/NF, NFR category and NFR group metrics: failures and wrong types count as errors."""

from __future__ import annotations

import pytest
from sklearn.metrics import f1_score, matthews_corrcoef

from domain.enums import NFRCategory, NFRGroup, RequirementType
from domain.models import ClassifiedRequirement, Requirement
from evaluation.metrics.classification import (
    compute_classification_metrics,
    compute_group_metrics,
    compute_subcategory_metrics,
)


def _gold(labels: list[str], weights: dict[str, float] | None = None) -> list[Requirement]:
    return [
        Requirement(
            id=str(i),
            text="The system shall work.",
            metadata={"label_type": (kind := "F" if c == "F" else "NF"), "label_category": c}
            | ({"population_weight": weights[kind]} if weights else {}),
        )
        for i, c in enumerate(labels)
    ]


def _answers(categories: list[str | None]) -> list[ClassifiedRequirement]:
    """ "F", an NF category, "NF" (no category) or None (the item failed)."""
    return [
        ClassifiedRequirement(
            id=str(i),
            text="The system shall work.",
            requirement_type=RequirementType.FUNCTIONAL if c == "F" else "NF",
            nfr_category=None if c in ("F", "NF") else c,
        )
        for i, c in enumerate(categories)
        if c is not None
    ]


class TestType:
    def test_sem_falha_confere_com_o_scikit_learn(self):
        gold, answers = ["F", "F", "F", "SE", "PE", "L"], ["F", "F", "SE", "SE", "F", "L"]
        y_true = ["F" if c == "F" else "NF" for c in gold]
        y_pred = ["F" if c == "F" else "NF" for c in answers]

        result = compute_classification_metrics(_answers(answers), _gold(gold))

        assert result["mcc"] == round(matthews_corrcoef(y_true, y_pred), 4)
        assert result["f1_macro"] == round(f1_score(y_true, y_pred, average="macro"), 4)
        assert (result["n_evaluated"], result["n_failed"]) == (6, 0)
        assert "mcc_original_proportion" not in result

    def test_falha_conta_como_erro_sem_dar_falso_positivo_a_outra_classe(self):
        result = compute_classification_metrics(
            _answers(["F", None, "SE", "PE"]), _gold(["F", "F", "SE", "PE"])
        )

        assert (result["n_evaluated"], result["n_failed"]) == (4, 1)
        assert result["accuracy"] == 0.75
        assert result["per_class"]["F"]["recall"] == 0.5
        assert result["per_class"]["NF"]["precision"] == 1.0
        assert result["confusion_matrix"]["F"] == {"F": 1, "FAILURE": 1}
        assert result["mcc"] < 1.0
        # Macro F1 is over F and NF only; the failure column is not a class with F1 = 0.
        assert result["f1_macro"] == pytest.approx((2 / 3 + 1) / 2, abs=1e-4)

    def test_classe_ausente_da_amostra_nao_reduz_o_macro_f1(self):
        result = compute_classification_metrics(_answers(["F", "F"]), _gold(["F", "F"]))
        assert result["f1_macro"] == 1.0

    def test_tudo_falhou_vale_zero_em_vez_de_sumir(self):
        result = compute_classification_metrics([], _gold(["F", "SE"]))
        assert (result["accuracy"], result["f1_macro"], result["mcc"]) == (0.0, 0.0, 0.0)

    def test_peso_equivale_a_repetir_os_requisitos(self):
        gold, answers = ["F", "F", "SE", "PE", "US"], ["F", "SE", "SE", "F", "US"]

        weighted = compute_classification_metrics(
            _answers(answers), _gold(gold, {"F": 3.0, "NF": 1.0})
        )
        repeated = compute_classification_metrics(
            _answers(answers + ["F", "SE"] * 2), _gold(gold + ["F", "F"] * 2)
        )

        assert weighted["mcc_original_proportion"] == repeated["mcc"] != weighted["mcc"]


class TestCategory:
    def test_nf_previsto_como_f_e_falha_reduzem_o_recall(self):
        """The old version said 1.0 here: it looked only at what was predicted NF."""
        result = compute_subcategory_metrics(_answers(["SE", "F", None]), _gold(["SE", "SE", "SE"]))
        assert result["SE"]["recall"] == pytest.approx(1 / 3, abs=1e-4)
        assert (result["SE"]["precision"], result["SE"]["support"]) == (1.0, 3)

    def test_f_que_recebeu_subtipo_reduz_a_precisao(self):
        result = compute_subcategory_metrics(_answers(["SE", "SE"]), _gold(["SE", "F"]))
        assert result["SE"]["precision"] == 0.5

    def test_macro_so_com_as_classes_presentes_e_legal_a_parte_de_lf(self):
        result = compute_subcategory_metrics(_answers(["L", "LF"]), _gold(["L", "L"]))
        assert result["L"]["recall"] == result["macro_avg"]["recall"] == 0.5
        assert result["LF"]["support"] == 0

    def test_sem_nf_de_referencia_nao_ha_metrica(self):
        assert compute_subcategory_metrics(_answers(["F"]), _gold(["F"])) == {}


class TestGroup:
    def test_os_seis_grupos_do_gqm(self):
        members: dict[str, set[str]] = {}
        for category in NFRCategory:
            if group := NFRGroup.of(category.value):
                members.setdefault(group.value, set()).add(category.value)
        assert members == {
            "usability": {"US", "LF"},
            "security": {"SE"},
            "performance": {"PE"},
            "reliability": {"A", "FT"},
            "portability": {"PO"},
            "maintainability": {"MN"},
        }

    def test_acerto_de_grupo_com_subtipo_diferente(self):
        result = compute_group_metrics(_answers(["LF", "FT", "SE"]), _gold(["US", "A", "SE"]))
        assert (result["mcc"], result["f1_macro"]) == (1.0, 1.0)

    def test_l_o_sc_e_f_de_referencia_ficam_fora(self):
        result = compute_group_metrics(
            _answers(["SE", "PE", "L", "O", "SC", "SE"]), _gold(["SE", "PE", "L", "O", "SC", "F"])
        )
        assert result["n_evaluated"] == 2 and result["mcc"] == 1.0
        assert compute_group_metrics(_answers(["L"]), _gold(["L"])) == {}

    def test_f_falha_e_resposta_fora_dos_grupos_sao_erros(self):
        gold = ["SE", "SE", "SE", "SE", "SE", "PE"]
        answers = ["SE", "F", None, "L", "NF", "PE"]
        result = compute_group_metrics(_answers(answers), _gold(gold))

        assert (result["n_predicted_functional"], result["n_failed"]) == (1, 1)
        assert result["per_class"]["security"]["recall"] == 0.2
        assert result["confusion_matrix"]["security"] == {
            "security": 1,
            "F": 1,
            "FAILURE": 1,
            "L": 1,
            "NONE": 1,
        }
        y_true = ["s"] * 5 + ["p"]
        assert result["mcc"] == round(matthews_corrcoef(y_true, ["s"] + ["x"] * 4 + ["p"]), 4)
