"""Reader of the clean Promise+ and the refusal of a file that is not the declared one."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from config.settings import PROJECT_ROOT, settings
from datasets.integrity import DatasetHashError, DeclaredHash, verify
from datasets.promise_plus import PromisePlusAdapter
from datasets.registry import build_adapter, declared_hash, default_data_lang, default_path
from domain.enums import Lang, NFRCategory
from domain.nfr_normalization import normalize_nfr_category
from scripts.prepare_promise_plus import EXPECTED_CSV_SHA256

_REAL = Path(settings.promise_plus_dataset_path)
_needs_real_file = pytest.mark.skipif(not _REAL.exists(), reason="Promise+ limpo não está aqui")


def _row(id_: str, label: str = "F", sample: str = "True", **overrides: str) -> dict[str, str]:
    row = {
        "id": id_,
        "linha_original": "1",
        "ProjectID": "49b",
        "grupo_projeto": "49b",
        "origem": "novos_2024",
        "ambiente": "",
        "tipo_software": "Web",
        "RequirementText": f"The system shall do {id_}.",
        "tipo": "F" if label == "F" else "NF",
        "class": label,
        "amostra": sample,
    }
    return row | overrides


def _write(path: Path, rows: list[dict[str, str]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestAdapter:
    def test_carrega_so_a_amostra_na_ordem_do_arquivo(self, tmp_path):
        rows = [_row("b"), _row("fora", sample="False"), _row("a", "SE")]

        loaded = PromisePlusAdapter(_write(tmp_path / "p.csv", rows)).load()

        assert [r.id for r in loaded] == ["b", "a"]

    def test_metadados_da_analise(self, tmp_path):
        rows = [_row("a", "L", grupo_projeto="46+67"), _row("b"), _row("c", sample="False")]

        legal, functional = PromisePlusAdapter(_write(tmp_path / "p.csv", rows)).load()

        assert legal.text == "The system shall do a." and legal.source == "PROMISE_PLUS"
        assert legal.metadata["label_type"] == "NF" and legal.metadata["label_category"] == "L"
        assert legal.metadata["ground_truth_category"] is NFRCategory.LEGAL
        assert legal.metadata["project"] == "49b" and legal.metadata["project_group"] == "46+67"
        assert legal.metadata["origin"] == "novos_2024"
        assert legal.metadata["software_type"] == "Web" and legal.metadata["environment"] is None
        assert legal.metadata["population_weight"] == 1.0
        assert functional.metadata["population_weight"] == 2.0

    @pytest.mark.parametrize(
        ("rows", "error"),
        [
            ([_row("a", "XX", tipo="NF")], "XX"),
            ([_row("a", "SE", tipo="F")], "não combina"),
            ([_row("a"), _row("a")], "único"),
            ([_row("a", sample="talvez")], "amostra"),
        ],
    )
    def test_recusa_dado_inconsistente(self, tmp_path, rows, error):
        with pytest.raises(ValueError, match=error):
            PromisePlusAdapter(_write(tmp_path / "p.csv", rows)).load()

    def test_coluna_ausente_e_arquivo_ausente(self, tmp_path):
        row = _row("a")
        del row["grupo_projeto"]
        with pytest.raises(ValueError, match="grupo_projeto"):
            PromisePlusAdapter(_write(tmp_path / "p.csv", [row])).load()
        with pytest.raises(FileNotFoundError, match="prepare_promise_plus"):
            PromisePlusAdapter(tmp_path / "nada.csv").load()

    def test_registro(self):
        assert default_data_lang("promise_plus") is Lang.EN
        assert default_path("promise_plus") == settings.promise_plus_dataset_path
        with pytest.raises(ValueError, match="EN"):
            build_adapter("promise_plus", data_lang=Lang.PT)

    @_needs_real_file
    def test_arquivo_real_tem_os_numeros_do_gqm(self):
        loaded = build_adapter("promise_plus").load()

        meta = [r.metadata for r in loaded]
        assert len(loaded) == len({r.id for r in loaded}) == 2074
        assert Counter(m["label_type"] for m in meta) == {"F": 700, "NF": 1374}
        assert Counter(m["label_category"] for m in meta)["L"] == 208
        assert len({m["project_group"] for m in meta}) == 86
        assert Counter(m["origin"] for m in meta) == {
            "promise_original": 451,
            "expansao_2019": 211,
            "novos_2024": 1412,
        }
        # The weights bring back the 3,553 requirements of the clean file.
        assert round(sum(m["population_weight"] for m in meta)) == 3553


class TestIntegrity:
    def test_aceita_o_declarado_e_recusa_um_byte_diferente(self, tmp_path):
        path = tmp_path / "d.csv"
        path.write_bytes(b"abc")
        declared = DeclaredHash("sha256", hashlib.sha256(b"abc").hexdigest())
        verify(path, declared)

        path.write_bytes(b"abd")
        with pytest.raises(DatasetHashError, match="não é o arquivo declarado"):
            verify(path, declared)

    def test_sem_hash_declarado_avisa(self, tmp_path, caplog):
        path = tmp_path / "d.csv"
        path.write_bytes(b"abc")
        verify(path, None)
        assert "sem hash declarado" in caplog.text

    @pytest.mark.parametrize("name", ["promise_plus", "priorespa"])
    def test_os_dois_datasets_do_gqm_recusam_outro_arquivo(self, tmp_path, name):
        other = tmp_path / "outro.csv"
        other.write_text("id\n1\n", encoding="utf-8")
        with pytest.raises(DatasetHashError):
            build_adapter(name, other)

    def test_hash_do_promise_plus_e_o_mesmo_do_script_que_gera_o_arquivo(self):
        declared = declared_hash("promise_plus")
        assert declared is not None and declared.digest == EXPECTED_CSV_SHA256


class TestLegalIsNeverLost:
    def test_nao_vira_look_and_feel_nem_nulo(self):
        # Read as text: importing the script needs a translator that the project does not install.
        script = (PROJECT_ROOT / "scripts" / "convert_promisse.py").read_text(encoding="utf-8")
        assert '"L": "L",' in script and '"L": "LF"' not in script
        for raw in ("L", "l", "Legal", "conformidade legal"):
            assert normalize_nfr_category(raw) == "L"
