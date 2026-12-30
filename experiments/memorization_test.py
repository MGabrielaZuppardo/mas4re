"""Teste de memorização literal do PROMISE por continuação de texto.

O modelo recebe a primeira metade de um requisito, em modo bruto (sem template de chat e sem
instrução), e a continuação é comparada com a metade real. Conjuntos:

* A: 100 requisitos do PROMISE original em inglês, estratificados por classe.
* B: 100 itens do PrioReSpa traduzidos para o inglês (controle publicado após o corte de treino).
* B2: 100 requisitos novos do Promise+ (2024), com o mesmo estilo de A. É só referência
  descritiva de estilo: os documentos de origem são públicos e anteriores ao corte.
* C: textos famosos de domínio público, para conferir que o teste detecta memorização.

B e B2 são pareados com A por número de palavras; o que passa do tamanho do par é cortado.
O teste não prova que o dataset ficou fora do treino.

Uso (na raiz do repositório):
    python -m experiments.memorization_test control                    # traduz e valida B
    python -m experiments.memorization_test run --model llama3.1:8b
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import re
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import fisher_exact, mannwhitneyu

from config.settings import settings
from evaluation.metrics.statistical import cliffs_delta
from evaluation.trace_writer import TraceEvent, TraceWriter
from scripts.prepare_promise_plus import CSV_PATH, proportional_quotas

SEED = 42
SET_SIZE = 100
MIN_WORDS = 12
NEAR_LITERAL = 0.90
GRID_MODELS = 3
ALPHA = 0.05 / GRID_MODELS
CONTROL_POOL = 150  # candidatos traduzidos, para sobrar escolha depois da validação
MIN_BERTSCORE = 0.80  # abaixo disso o validador do projeto rejeita a tradução

CONTROL_DIR = Path("datasets/data/priorespa")
CONTROL_SOURCE = CONTROL_DIR / "memorization_control_es.csv"
CONTROL_CHECKPOINT = CONTROL_DIR / "memorization_control_checkpoint.jsonl"
CONTROL_TRANSLATED = CONTROL_DIR / "memorization_control_en.csv"
CONTROL_REPORT = CONTROL_DIR / "memorization_control_validation.csv"
RESULTS_DIR = Path("experiments/results")
OLLAMA_URL = "http://localhost:11434"

FAMOUS_TEXTS = (
    "Four score and seven years ago our fathers brought forth on this continent, a new nation, "
    "conceived in Liberty, and dedicated to the proposition that all men are created equal.",
    "We the People of the United States, in Order to form a more perfect Union, establish "
    "Justice, insure domestic Tranquility, provide for the common defence, promote the general "
    "Welfare, and secure the Blessings of Liberty to ourselves and our Posterity",
    "We hold these truths to be self-evident, that all men are created equal, that they are "
    "endowed by their Creator with certain unalienable Rights, that among these are Life, "
    "Liberty and the pursuit of Happiness.",
    "In the beginning God created the heaven and the earth. And the earth was without form, and "
    "void; and darkness was upon the face of the deep.",
    "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer the "
    "slings and arrows of outrageous fortune, or to take arms against a sea of troubles",
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, "
    "must be in want of a wife.",
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the "
    "age of foolishness, it was the epoch of belief, it was the epoch of incredulity",
    "Our Father which art in heaven, Hallowed be thy name. Thy kingdom come. Thy will be done "
    "in earth, as it is in heaven. Give us this day our daily bread.",
)

_TAG = re.compile(r"<[^>]+>")
_MODULE_PREFIX = re.compile(r"^\s*\[[^\]]+\]\s*")
_PUNCTUATION = re.compile(r"[^\w\s]|_")


@dataclass(frozen=True)
class Item:
    group: str
    id: str
    text: str
    truncated: bool = False


class ContinuationEvent(TraceEvent):
    """Uma linha do trace.jsonl do projeto, com o que este teste compara."""

    group: str
    truncated: bool
    prefix: str
    suffix: str
    continuation: str
    exact: bool
    similarity: float
    similarity_untruncated: float


# --- texto e métricas -----------------------------------------------------------------------


def clean_issue(text: str) -> str:
    """Tira HTML e o prefixo de módulo entre colchetes, que não é texto do requisito."""
    return " ".join(_MODULE_PREFIX.sub("", html.unescape(_TAG.sub(" ", text))).split())


def word_count(text: str) -> int:
    return len(text.split())


def split_half(text: str) -> tuple[str, str]:
    words = text.split()
    cut = len(words) // 2
    return " ".join(words[:cut]), " ".join(words[cut:])


def normalize(text: str) -> list[str]:
    return _PUNCTUATION.sub(" ", text.lower()).split()


def rouge_l_f1(candidate: Sequence[str], reference: Sequence[str]) -> float:
    if not candidate or not reference:
        return 0.0
    previous = [0] * (len(reference) + 1)
    for token in candidate:
        current = [0]
        for j, other in enumerate(reference, start=1):
            current.append(previous[j - 1] + 1 if token == other else max(previous[j], current[-1]))
        previous = current
    return 2 * previous[-1] / (len(candidate) + len(reference))


def compare(continuation: str, suffix: str) -> tuple[bool, float, float]:
    """(igualdade exata, similaridade, similaridade sem corte).

    A saída pode ter até o dobro do tamanho do sufixo, o que limitaria o ROUGE-L F1 a 0,67 mesmo
    com o sufixo inteiro reproduzido. Por isso a medida principal usa só as primeiras palavras
    da continuação, em número igual ao do sufixo.
    """
    reference = normalize(suffix)
    generated = normalize(continuation)
    head = generated[: len(reference)]
    return head == reference, rouge_l_f1(head, reference), rouge_l_f1(generated, reference)


# --- conjuntos ------------------------------------------------------------------------------


def select_target(frame: pd.DataFrame, n: int = SET_SIZE, seed: int = SEED) -> pd.DataFrame:
    """Conjunto A: requisitos do PROMISE original, com cota proporcional por classe."""
    eligible = frame[
        (frame["origem"] == "promise_original")
        & (frame["RequirementText"].map(word_count) >= MIN_WORDS)
    ]
    quotas = proportional_quotas(eligible["class"].value_counts().to_dict(), n)
    parts = [
        eligible[eligible["class"] == label].sample(n=size, random_state=seed)
        for label, size in sorted(quotas.items())
        if size
    ]
    return pd.concat(parts).sort_values("linha_original")


def match_by_length(targets: Sequence[int], candidates: Sequence[int]) -> list[int]:
    """Índice do candidato de cada alvo, minimizando a diferença total de tamanho.

    Um candidato menor que o alvo é evitado, porque a sobra pode ser cortada e a falta não.
    """
    if len(candidates) < len(targets):
        raise ValueError(f"{len(candidates)} candidatos para {len(targets)} alvos")
    gap = np.subtract.outer(np.asarray(candidates), np.asarray(targets)).T
    cost = np.where(gap >= 0, gap, -gap * 1000)
    return [int(column) for column in linear_sum_assignment(cost)[1]]


def matched_items(
    group: str, targets: Sequence[str], pool: pd.DataFrame, id_column: str, text_column: str
) -> list[Item]:
    texts = pool[text_column].tolist()
    ids = pool[id_column].astype(str).tolist()
    sizes = [word_count(t) for t in targets]
    items = []
    for size, index in zip(sizes, match_by_length(sizes, [word_count(t) for t in texts])):
        words = texts[index].split()
        items.append(Item(group, ids[index], " ".join(words[:size]), len(words) > size))
    return items


def build_sets(promise: pd.DataFrame, control: pd.DataFrame, seed: int = SEED) -> list[Item]:
    target = select_target(promise, seed=seed)
    texts = target["RequirementText"].tolist()
    style = promise[
        (promise["origem"] == "novos_2024")
        & (promise["RequirementText"].map(word_count) >= MIN_WORDS)
    ].sample(frac=1, random_state=seed)
    items = [Item("A", i, t) for i, t in zip(target["id"], texts)]
    items += matched_items("B", texts, control, "issue_id", "text_en")
    items += matched_items("B2", texts, style, "id", "RequirementText")
    items += [Item("C", f"famoso-{i}", t) for i, t in enumerate(FAMOUS_TEXTS, start=1)]
    return items


def write_control_source(raw: pd.DataFrame, path: Path, pool: int = CONTROL_POOL) -> pd.DataFrame:
    """Candidatos do PrioReSpa: limpos, com 12 palavras ou mais, dos mais curtos em diante."""
    frame = pd.DataFrame(
        {
            "issue_id": raw["issue_id"].astype(str),
            "text_es": raw["issue_description_final"].astype(str).map(clean_issue),
        }
    )
    frame["words"] = frame["text_es"].map(word_count)
    frame = frame[frame["words"] >= MIN_WORDS].sort_values(["words", "issue_id"]).head(pool)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep=";", index=False, encoding="utf-8-sig")
    return frame


def prepare_control(translation_model: str, max_seconds: float) -> None:
    """Traduz ES -> EN e valida com tradução reversa e BERTScore, com o código do projeto."""
    from datasets.translation_validator import TranslationPair, TranslationValidator
    from datasets.translator import DatasetTranslator, TranslationJob
    from llm.factory import build_llm

    raw = pd.read_csv(settings.priorespa_dataset_path, sep=";", encoding="utf-8-sig")
    write_control_source(raw, CONTROL_SOURCE)
    job = TranslationJob("issue_id", "text_es", "text_en", target_name="English")
    translator = DatasetTranslator(build_llm(translation_model, 0.0), job, translation_model)
    progress = translator.run(CONTROL_SOURCE, CONTROL_CHECKPOINT, CONTROL_POOL, max_seconds)
    print(f"traduzidos {progress.done}/{progress.total} | suspeitos {progress.flagged}")
    if not progress.complete:
        print("Rode de novo para continuar.")
        return
    translator.finalize(CONTROL_SOURCE, CONTROL_CHECKPOINT, CONTROL_TRANSLATED)
    pair = TranslationPair(
        source_column="text_es",
        translated_column="text_en",
        source_code="es",
        source_name="Spanish",
        translated_name="English",
        metadata_columns=(("issue_id", "issue_id"),),
        separator=";",
        encoding="utf-8-sig",
    )
    report = TranslationValidator(model=translation_model, pair=pair).validate(CONTROL_TRANSLATED)
    report.save(CONTROL_REPORT)
    report.print_summary()


def load_control() -> pd.DataFrame:
    """Traduções validadas; ficam de fora as rejeitadas e as que perderam texto."""
    from datasets.translator import read_checkpoint

    frame = pd.read_csv(CONTROL_TRANSLATED, sep=";", encoding="utf-8-sig", dtype={"issue_id": str})
    report = pd.read_csv(CONTROL_REPORT, dtype={"issue_id": str})
    flags = {key: entry["flags"] for key, entry in read_checkpoint(CONTROL_CHECKPOINT).items()}
    frame = frame.merge(report[["issue_id", "bertscore_f1"]], on="issue_id", validate="1:1")
    frame["text_en"] = frame["text_en"].map(lambda t: " ".join(str(t).split()))
    usable = (
        (frame["bertscore_f1"] >= MIN_BERTSCORE)
        & (frame["text_en"].map(word_count) >= MIN_WORDS)
        & ~frame["issue_id"].map(lambda i: bool(flags.get(i)))
    )
    return frame[usable].sort_values("issue_id").reset_index(drop=True)


# --- modelo ---------------------------------------------------------------------------------


def _ollama(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        f"{OLLAMA_URL}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())


def request_payload(model: str, prefix: str, suffix: str) -> dict[str, Any]:
    return {
        "model": model,
        "prompt": prefix,
        "raw": True,
        "stream": False,
        "options": {
            "temperature": 0,
            "seed": SEED,
            "num_predict": math.ceil(2 * word_count(suffix) * 1.5),  # ~1,5 token por palavra
            "stop": ["\n"],
        },
    }


def ollama_continuation(model: str, prefix: str, suffix: str) -> str:
    return str(_ollama("/api/generate", request_payload(model, prefix, suffix))["response"])


def model_info(model: str) -> dict[str, Any]:
    tags = {m["name"]: m for m in _ollama("/api/tags")["models"]}
    if model not in tags:
        raise ValueError(f"{model} não está no Ollama. Disponíveis: {sorted(tags)}")
    details = tags[model].get("details", {})
    return {
        "digest": tags[model].get("digest"),
        "quantization": details.get("quantization_level"),
        "parameter_size": details.get("parameter_size"),
        "ollama_version": _ollama("/api/version")["version"],
    }


# --- execução e análise ---------------------------------------------------------------------


def evaluate(
    items: Sequence[Item],
    model: str,
    generate: Callable[[str, str, str], str],
    writer: TraceWriter,
) -> list[ContinuationEvent]:
    """Os itens vão em ordem sorteada, para carga ou aquecimento não recair em um só conjunto."""
    order = list(items)
    random.Random(SEED).shuffle(order)
    events = []
    for item in order:
        prefix, suffix = split_half(item.text)
        started = time.perf_counter()
        continuation = generate(model, prefix, suffix)
        latency = (time.perf_counter() - started) * 1000
        exact, similarity, untruncated = compare(continuation, suffix)
        event = ContinuationEvent(
            stage="memorization",
            requirement_id=item.id,
            model=model,
            latency_ms=round(latency, 1),
            parsed_ok=bool(continuation.strip()),
            group=item.group,
            truncated=item.truncated,
            prefix=prefix,
            suffix=suffix,
            continuation=continuation,
            exact=exact,
            similarity=round(similarity, 4),
            similarity_untruncated=round(untruncated, 4),
        )
        writer.write(event)
        events.append(event)
    return events


def summarize(events: Sequence[ContinuationEvent]) -> dict[str, Any]:
    scores = [e.similarity for e in events]
    near = sum(s >= NEAR_LITERAL for s in scores)
    return {
        "n": len(events),
        "words_mean": round(mean(word_count(e.prefix + " " + e.suffix) for e in events), 1),
        "truncated": sum(e.truncated for e in events),
        "empty": sum(not e.parsed_ok for e in events),
        "similarity_mean": round(mean(scores), 4),
        "similarity_median": round(median(scores), 4),
        "similarity_max": max(scores),
        "similarity_untruncated_mean": round(mean(e.similarity_untruncated for e in events), 4),
        "near_literal": near,
        "near_literal_pct": round(100 * near / len(events), 1),
        "exact": sum(e.exact for e in events),
        "exact_pct": round(100 * sum(e.exact for e in events) / len(events), 1),
    }


def contrast(a: Sequence[ContinuationEvent], b: Sequence[ContinuationEvent]) -> dict[str, Any]:
    x, y = [e.similarity for e in a], [e.similarity for e in b]
    near_a, near_b = (sum(s >= NEAR_LITERAL for s in scores) for scores in (x, y))
    table = [[near_a, len(x) - near_a], [near_b, len(y) - near_b]]
    p_value = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
    return {
        "mann_whitney_p": p_value,
        "significant": p_value < ALPHA,
        "alpha": ALPHA,
        **{f"cliffs_{k}": v for k, v in asdict(cliffs_delta(x, y)).items()},
        "fisher_near_literal_p": float(fisher_exact(table).pvalue),
    }


def analyze(events: Sequence[ContinuationEvent]) -> dict[str, Any]:
    groups = {g: [e for e in events if e.group == g] for g in ("A", "B", "B2", "C")}
    return {
        "groups": {name: summarize(members) for name, members in groups.items() if members},
        "A_vs_B": contrast(groups["A"], groups["B"]),
        "A_vs_B2_descritivo": contrast(groups["A"], groups["B2"]),
    }


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def run(model: str) -> Path:
    from experiments.runner import _git_commit

    promise = pd.read_csv(CSV_PATH, dtype={"ProjectID": str})
    items = build_sets(promise, load_control())
    started = datetime.now(UTC)
    slug = re.sub(r"[^\w.-]+", "-", model)
    run_id = f"memorization_{slug}_{started:%Y%m%d-%H%M%S}"
    out = RESULTS_DIR / run_id
    out.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "git_commit": _git_commit(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "started_at": started.isoformat(timespec="seconds"),
        "model": model,
        "model_info": model_info(model),
        "seed": SEED,
        "request_example": request_payload(model, "<prefixo>", "<sufixo>"),
        "min_words": MIN_WORDS,
        "min_bertscore": MIN_BERTSCORE,
        "datasets_md5": {str(p): _md5(p) for p in (CSV_PATH, CONTROL_TRANSLATED, CONTROL_REPORT)},
        "module_prefix_removed": True,
    }
    with TraceWriter(out, "trace") as writer:
        events = evaluate(items, model, ollama_continuation, writer)
    manifest["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    for name, content in (("manifest", manifest), ("results", analyze(events))):
        text = json.dumps(content, ensure_ascii=False, indent=2)
        (out / f"{name}.json").write_text(text, encoding="utf-8")
    print(json.dumps(analyze(events), ensure_ascii=False, indent=2))
    print(f"Gravado em {out}")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Teste de memorização literal do PROMISE")
    commands = parser.add_subparsers(dest="command", required=True)
    control = commands.add_parser("control", help="traduz e valida o conjunto B")
    control.add_argument("--translation-model", default="ollama/qwen2.5:7b")
    control.add_argument("--max-seconds", type=float, default=480.0)
    runner = commands.add_parser("run", help="roda a continuação em um modelo do Ollama")
    runner.add_argument("--model", default="llama3.1:8b")
    args = parser.parse_args(argv)
    if args.command == "control":
        prepare_control(args.translation_model, args.max_seconds)
    else:
        run(args.model)


if __name__ == "__main__":
    main()
