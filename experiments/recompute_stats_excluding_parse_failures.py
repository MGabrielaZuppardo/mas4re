"""
MAS4RE — Recompute RQ1/RQ2/RQ3 excluding parse-failure fallbacks

Context: agents/classifier.py, agents/prioritizer.py, agents/baseline.py and
agents/two_call_baseline.py silently default unparseable LLM JSON output to
RequirementType.FUNCTIONAL with confidence=0.0 (the only pre-existing signal
of the failure in the archived grid data — a later fix added an explicit
parse_failed flag going forward, but does not retroactively touch this
grid's results.json files). compute_stats.py and compute_ablation_stats.py
count that fallback as a genuine, usually-wrong prediction instead of
excluding it, which contaminates 4 of 18 runs in the grid behind the SBQS26
submission's Tables 2, 3 and the ablation table: 33/625 in
baseline/llama3.1:8b/en, 2/625 in pipeline/qwen2.5:7b/pt, 1/625 in
pipeline/mistral:7b/en, 2/625 in two_call_baseline/mistral:7b/en.

This script recomputes accuracy/F1/MCC and the RQ1 (Wilcoxon + Cohen's h),
RQ2 (Mann-Whitney U + Cohen's h) and RQ3 ablation (paired Wilcoxon on
pipeline vs. two-call) statistics excluding confidence==0.0 predictions,
mirroring the exact methodology of compute_stats.py and
compute_ablation_stats.py with that one exclusion added, and prints an
original-vs-corrected diff for every touched cell. It produced the
corrected numbers used in the SBQS26 grace-period revision (2026-07-15) of
Tables 2, 3 and the prompt-specialisation ablation table, and the RQ2
finding that the corrected baseline/llama3.1:8b language-effect comparison
crosses the Bonferroni threshold ($p<0.001$) though it did not before
correction.

Read-only: does not modify anything under experiments/results/.

Usage (from repo root):
    python experiments/recompute_stats_excluding_parse_failures.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

BASE_DIR = Path(__file__).parent.parent
RESULTS_DIR = BASE_DIR / "experiments" / "results"
ABLATION_DIR = RESULTS_DIR / "ablation_20260601T232947"
GRID_CSV = RESULTS_DIR / "grid_summary_nfull_20260524T184454.csv"

MODELS = ["qwen2.5:7b", "llama3.1:8b", "mistral:7b"]
LANGS = ["pt", "en"]

# The 4 (strategy, model, lang) conditions with any confidence==0.0
# prediction, discovered by scanning all 18 runs' results.json files.
AFFECTED = {
    ("baseline", "llama3.1:8b", "en"),
    ("pipeline", "mistral:7b", "en"),
    ("pipeline", "qwen2.5:7b", "pt"),
    ("two_call_baseline", "mistral:7b", "en"),
}


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions (Cohen, 1988)."""

    def clamp(x: float) -> float:
        return max(0.0, min(1.0, x))

    return 2 * math.asin(math.sqrt(clamp(p1))) - 2 * math.asin(math.sqrt(clamp(p2)))


def load_runs() -> dict[tuple[str, str, str], list[dict]]:
    """Load predictions for all 18 (strategy, model, lang) conditions."""
    files: dict[tuple[str, str, str], Path] = {}
    with open(GRID_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["strategy"], row["model"].replace("ollama/", ""), row["lang"])
            files[key] = RESULTS_DIR / row["run_id"] / "results.json"
    for model in MODELS:
        slug = "ollama-" + model.replace(":", "-")
        for lang in LANGS:
            cands = sorted(ABLATION_DIR.glob(f"two_call_baseline_{slug}_{lang}_*"))
            if cands:
                files[("two_call_baseline", model, lang)] = cands[-1] / "results.json"
    return {k: json.loads(p.read_text(encoding="utf-8"))["predictions"] for k, p in files.items()}


def clean(preds: list[dict]) -> list[dict]:
    """Drop parse-failure fallbacks (confidence == 0.0)."""
    return [p for p in preds if p.get("confidence", 1.0) != 0.0]


def metrics(preds: list[dict]) -> dict[str, float]:
    """Mirrors evaluation/metrics/classification.py::compute_classification_metrics
    but operates directly on results.json's raw prediction dicts."""
    y_true = [p["metadata"]["label_type"] for p in preds]
    y_pred = [p["requirement_type"] for p in preds]
    return {
        "n": len(preds),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
    }


def correct_binary(pred: dict) -> int | None:
    """Mirrors compute_stats.py::correct_binary exactly."""
    gt = pred.get("metadata", {}).get("label_type", "").upper()
    rt = pred.get("requirement_type", "").upper()
    if not gt or not rt:
        return None
    return int(gt == rt)


def report_condition_metrics(runs: dict) -> None:
    print("=" * 100)
    print(
        "1) PER-CONDITION METRICS: original vs. excluding confidence==0.0 (parse-failure fallback)"
    )
    print("=" * 100)
    for key in sorted(AFFECTED):
        preds = runs[key]
        orig = metrics(preds)
        corr = metrics(clean(preds))
        print(f"\n{key}")
        print(
            f"  original : n={orig['n']:4d}  acc={orig['accuracy']:.4f}  "
            f"f1_macro={orig['f1_macro']:.4f}  mcc={orig['mcc']:.4f}"
        )
        print(
            f"  corrected: n={corr['n']:4d}  acc={corr['accuracy']:.4f}  "
            f"f1_macro={corr['f1_macro']:.4f}  mcc={corr['mcc']:.4f}"
        )
        print(
            f"  delta    :          delta_acc={corr['accuracy'] - orig['accuracy']:+.4f}  "
            f"delta_f1={corr['f1_macro'] - orig['f1_macro']:+.4f}  "
            f"delta_mcc={corr['mcc'] - orig['mcc']:+.4f}"
        )


def report_rq1(runs: dict) -> None:
    print("\n" + "=" * 100)
    print("2) TABLE 2 (RQ1) rows touched: baseline vs pipeline, paired Wilcoxon + Cohen's h")
    print("=" * 100)
    for model, lang in [("llama3.1:8b", "en"), ("mistral:7b", "en"), ("qwen2.5:7b", "pt")]:
        for exclude in (False, True):
            base_run = {p["text"]: p for p in runs[("baseline", model, lang)]}
            pipe_run = {p["text"]: p for p in runs[("pipeline", model, lang)]}
            if exclude:
                base_run = {t: p for t, p in base_run.items() if p.get("confidence", 1.0) != 0.0}
                pipe_run = {t: p for t, p in pipe_run.items() if p.get("confidence", 1.0) != 0.0}
            common = sorted(set(base_run) & set(pipe_run))
            pairs = [
                (correct_binary(base_run[t]), correct_binary(pipe_run[t]))
                for t in common
                if correct_binary(base_run[t]) is not None
                and correct_binary(pipe_run[t]) is not None
            ]
            bs, ps = [p[0] for p in pairs], [p[1] for p in pairs]
            mean_b, mean_p = float(np.mean(bs)), float(np.mean(ps))
            h = cohens_h(mean_p, mean_b)
            try:
                _, pval = stats.wilcoxon(ps, bs, alternative="two-sided", zero_method="wilcox")
            except ValueError:
                pval = 1.0
            tag = "corrected" if exclude else "original "
            print(
                f"  {model:<12} {lang.upper()} [{tag}]  n={len(pairs):4d}  base={mean_b:.4f}  "
                f"pipe={mean_p:.4f}  delta={mean_p - mean_b:+.4f}  h={h:+.4f}  p={pval:.4g}"
            )


def report_rq3_ablation(runs: dict) -> None:
    print("\n" + "=" * 100)
    print("3) TABLE 3 (RQ3 ablation) rows touched: Base/2Call/Pipe F1, dp, ds")
    print("   (paired Wilcoxon, pipeline vs two-call)")
    print("=" * 100)
    for model, lang in [("llama3.1:8b", "en"), ("mistral:7b", "en"), ("qwen2.5:7b", "pt")]:
        for exclude in (False, True):
            base_p = runs[("baseline", model, lang)]
            pipe_p = runs[("pipeline", model, lang)]
            call_p = runs[("two_call_baseline", model, lang)]
            if exclude:
                base_p, pipe_p, call_p = clean(base_p), clean(pipe_p), clean(call_p)
            f1_base = metrics(base_p)["f1_macro"]
            f1_call = metrics(call_p)["f1_macro"]
            f1_pipe = metrics(pipe_p)["f1_macro"]
            dp, ds = f1_call - f1_base, f1_pipe - f1_call

            call_run = {p["text"]: p for p in call_p}
            pipe_run = {p["text"]: p for p in pipe_p}
            common = sorted(set(call_run) & set(pipe_run))
            call_vec = np.array([correct_binary(call_run[t]) or 0 for t in common])
            pipe_vec = np.array([correct_binary(pipe_run[t]) or 0 for t in common])
            if not np.all(call_vec == pipe_vec):
                _, pval = stats.wilcoxon(pipe_vec, call_vec, alternative="two-sided")
            else:
                pval = 1.0
            h = cohens_h(pipe_vec.mean(), call_vec.mean())
            tag = "corrected" if exclude else "original "
            print(
                f"  {model:<12} {lang.upper()} [{tag}]  base={f1_base:.4f}  2call={f1_call:.4f}  "
                f"pipe={f1_pipe:.4f}  dp={dp:+.4f}  ds={ds:+.4f}  h(state)={h:+.4f}  "
                f"p(state,two-sided)={pval:.4g}  n={len(common)}"
            )


def report_rq2(runs: dict) -> None:
    print("\n" + "=" * 100)
    print("4) TABLE RQ2 language-effect rows touched: unpaired Mann-Whitney")
    print("=" * 100)
    for strategy, model in [
        ("baseline", "llama3.1:8b"),
        ("pipeline", "mistral:7b"),
        ("two_call_baseline", "mistral:7b"),
        ("pipeline", "qwen2.5:7b"),
    ]:
        for exclude in (False, True):
            pt_run = runs[(strategy, model, "pt")]
            en_run = runs[(strategy, model, "en")]
            if exclude:
                pt_run, en_run = clean(pt_run), clean(en_run)
            pt_scores = [correct_binary(p) for p in pt_run if correct_binary(p) is not None]
            en_scores = [correct_binary(p) for p in en_run if correct_binary(p) is not None]
            _, pval = stats.mannwhitneyu(pt_scores, en_scores, alternative="two-sided")
            mean_pt, mean_en = float(np.mean(pt_scores)), float(np.mean(en_scores))
            h = cohens_h(mean_pt, mean_en)
            tag = "corrected" if exclude else "original "
            print(
                f"  {strategy:<18} {model:<12} [{tag}]  PT={mean_pt:.4f}  EN={mean_en:.4f}  "
                f"h={h:+.4f}  p={pval:.4g}  n_pt={len(pt_scores)} n_en={len(en_scores)}"
            )


def main() -> None:
    runs = load_runs()
    report_condition_metrics(runs)
    report_rq1(runs)
    report_rq3_ablation(runs)
    report_rq2(runs)


if __name__ == "__main__":
    main()
