"""Teste de memorização: preparo do texto, pareamento, métricas e análise (sem modelo real)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from evaluation.trace_writer import TraceWriter
from experiments import memorization_test as mt


def _promise() -> pd.DataFrame:
    rows = []
    for i in range(300):
        size = 8 + i % 30
        rows.append(
            {
                "id": f"p-{i}",
                "linha_original": i,
                "origem": "promise_original" if i < 150 else "novos_2024",
                "class": "F" if i % 3 else "SE",
                "RequirementText": " ".join(f"w{i}x{k}" for k in range(size)),
            }
        )
    return pd.DataFrame(rows)


def _control() -> pd.DataFrame:
    texts = [" ".join(f"c{i}x{k}" for k in range(12 + i % 40)) for i in range(130)]
    return pd.DataFrame({"issue_id": [str(i) for i in range(130)], "text_en": texts})


def test_issue_loses_html_and_the_module_prefix():
    assert mt.clean_issue(" [Gestión] Añadir <s>un</s>  botón\n&gt; 3") == "Añadir un botón > 3"


def test_split_rounds_the_prefix_down():
    assert mt.split_half("a b c d e") == ("a b", "c d e")


def test_similarity_is_measured_on_as_many_words_as_the_real_suffix():
    suffix = "every sixty seconds."
    assert mt.compare(" Every sixty seconds, and then some more", suffix)[:2] == (True, 1.0)
    assert mt.compare("Every sixty seconds and then more", suffix)[2] == pytest.approx(2 * 3 / 9)
    assert mt.compare("", suffix) == (False, 0.0, 0.0)


def test_rouge_l_uses_the_longest_common_subsequence():
    assert mt.rouge_l_f1("a x b c".split(), "a b c d".split()) == pytest.approx(0.75)


def test_matching_prefers_candidates_that_are_long_enough():
    assert mt.match_by_length([12, 20], [19, 12, 25]) == [1, 2]
    with pytest.raises(ValueError):
        mt.match_by_length([12, 13], [12])


def test_sets_have_equal_lengths_and_no_repeated_item():
    items = mt.build_sets(_promise(), _control())
    groups = {g: [i for i in items if i.group == g] for g in ("A", "B", "B2")}
    lengths = {g: [mt.word_count(i.text) for i in members] for g, members in groups.items()}
    assert all(len(set(i.id for i in members)) == mt.SET_SIZE for members in groups.values())
    assert min(lengths["A"]) >= mt.MIN_WORDS
    assert lengths["A"] == lengths["B2"]
    assert items == mt.build_sets(_promise(), _control())


def test_request_is_raw_and_deterministic():
    payload = mt.request_payload("m", "The system", "shall do it now")
    assert payload["raw"] is True
    assert "system" not in payload and "template" not in payload
    assert payload["options"] == {"temperature": 0, "seed": 42, "num_predict": 12, "stop": ["\n"]}


def test_analysis_detects_a_model_that_memorized_only_the_target(tmp_path):
    items = mt.build_sets(_promise(), _control())
    known = {mt.split_half(i.text) for i in items if i.group in ("A", "C")}

    def generate(model: str, prefix: str, suffix: str) -> str:
        return suffix if (prefix, suffix) in known else "something else entirely"

    with TraceWriter(tmp_path, "trace") as writer:
        events = mt.evaluate(items, "fake", generate, writer)
    result = mt.analyze(events)
    assert result["groups"]["A"]["exact_pct"] == 100.0
    assert result["groups"]["B"]["near_literal"] == 0
    assert result["A_vs_B"]["cliffs_delta"] == 1.0
    assert result["A_vs_B"]["significant"] is True
    lines = [json.loads(x) for x in (tmp_path / "trace.jsonl").read_text("utf-8").splitlines()]
    assert len(lines) == len(items)
    assert {"run_id", "prefix", "suffix", "continuation", "model"} <= set(lines[0])


def test_analysis_finds_nothing_when_no_set_is_reproduced(tmp_path):
    items = mt.build_sets(_promise(), _control())
    with TraceWriter(tmp_path, "trace") as writer:
        events = mt.evaluate(items, "fake", lambda *_: "", writer)
    result = mt.analyze(events)
    assert result["groups"]["A"]["empty"] == mt.SET_SIZE
    assert result["A_vs_B"]["significant"] is False
