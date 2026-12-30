"""Limpeza do Promise+ e sorteio da amostra fixa (dados sintéticos, sem rede)."""

from __future__ import annotations

import csv
import hashlib
import io

import pytest

from scripts import prepare_promise_plus as pp

_HEADER = "@RELATION nfr\n%University={65}\n@DATA\n"


def _rows(*lines: str) -> list[pp.Row]:
    return pp.parse_arff(_HEADER + "\n".join(lines))


def test_reads_rows_with_and_without_the_comma_before_the_class():
    rows = _rows("1,'The system shall log in.'PE", "60,'It shall print, then stop. ',F")
    assert [(r.classe, r.tipo) for r in rows] == [("PE", "NF"), ("F", "F")]
    assert rows[1].RequirementText == "It shall print, then stop."


@pytest.mark.parametrize("line", ["1,'No class at all'", "1,'Unknown class',XX", "no project"])
def test_unreadable_row_is_an_error_and_not_a_silent_loss(line: str):
    with pytest.raises(ValueError, match="Linha 4"):
        _rows(line)


def test_legal_stays_its_own_class():
    assert _rows("1,'It shall comply with the law.'L")[0].classe == "L"


def test_leftover_encoding_becomes_the_right_character():
    assert pp.clean_text(r"the user\92s \93main\94  page") == "the user’s “main” page"


def test_second_project_49_is_renamed():
    first = pp._build_row(978, "49", "a", "F")
    second = pp._build_row(979, "49", "b", "F")
    assert (first.ProjectID, first.origem) == ("49", "expansao_2019")
    assert (second.ProjectID, second.origem) == ("49b", "novos_2024")


def test_overlapping_projects_share_a_group():
    rows = _rows("46,'a',F", "67,'b',F", "58,'c',F", "59,'d',F", "60,'e',F")
    assert [r.grupo_projeto for r in rows] == ["46+67", "46+67", "58+59", "58+59", "60"]


def test_repeated_text_keeps_the_first_and_conflicting_labels_are_dropped():
    rows = _rows(
        "1,'Shall print reports.'F",
        "2,'shall print  reports',F",
        "46,'Shall be fast.',PE",
        "67,'Shall be fast',US",
        "3,'Unique.',SE",
    )
    kept, repeated, conflicts = pp.deduplicate(rows)
    assert [r.linha_original for r in kept] == [4, 8]
    assert repeated == 2
    assert [[r.linha_original for r in group] for group in conflicts] == [[6, 7]]


def test_removed_rows_are_listed_with_the_reason():
    rows = _rows("1,'Same.',F", "2,'same',F", "46,'Fast.',PE", "67,'Fast.',US", "3,'Other.',F")
    kept, _, _ = pp.deduplicate(rows)
    data = pp.removed_csv_bytes(rows, kept).decode("utf-8")
    listed = [(r["id"], r["motivo"], r["id_mantido"]) for r in csv.DictReader(io.StringIO(data))]
    assert listed == [
        ("promise-plus-0005", "repetido", "promise-plus-0004"),
        ("promise-plus-0006", "classe_conflitante", ""),
        ("promise-plus-0007", "classe_conflitante", ""),
    ]


def test_quotas_add_up_and_follow_project_size():
    assert pp.proportional_quotas({"a": 50, "b": 30, "c": 20}, 7) == {"a": 4, "b": 2, "c": 1}
    with pytest.raises(ValueError):
        pp.proportional_quotas({"a": 1}, 2)


def test_sample_has_every_nf_and_does_not_depend_on_row_order():
    rows = _rows(*[f"{1 + i % 2},'req {i}',{'SE' if i % 5 == 0 else 'F'}" for i in range(40)])
    sample = {r.id for r in pp.mark_sample(rows, functional=10) if r.amostra}
    again = {r.id for r in pp.mark_sample(rows[::-1], functional=10) if r.amostra}
    assert sample == again
    assert len(sample) == 8 + 10
    assert {r.id for r in rows if r.tipo == "NF"} <= sample
    other_seed = {r.id for r in pp.mark_sample(rows, functional=10, seed=1) if r.amostra}
    assert sample != other_seed


def test_counts_that_differ_from_the_gqm_are_refused():
    with pytest.raises(ValueError, match="limpo: obtido 1, GQM 2"):
        pp.check_counts({"limpo": 1}, {"limpo": 2})


def test_a_different_source_file_is_refused(tmp_path):
    path = tmp_path / "other.arff"
    path.write_bytes(b"@DATA\n")
    with pytest.raises(ValueError, match="MD5"):
        pp.read_source(path)


def test_csv_round_trip():
    rows = _rows("1,'Says \"ok\", then stops',F")
    data = pp.to_csv_bytes(rows)
    record = next(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    assert record["RequirementText"] == 'Says "ok", then stops'
    assert (record["class"], record["amostra"]) == ("F", "False")
    assert b"\r\n" not in data


@pytest.mark.skipif(not pp.ARFF_PATH.exists(), reason="Promise+ original não baixado")
def test_real_file_reproduces_the_gqm():
    rows, counts = pp.prepare(pp.read_source(pp.ARFF_PATH))
    pp.check_counts(counts, pp.EXPECTED)
    assert hashlib.sha256(pp.to_csv_bytes(rows)).hexdigest() == pp.EXPECTED_CSV_SHA256
