# MAS4RE — Multi-Agent System for Requirements Engineering

MSc dissertation project (Centro de Informática, UFPE). It evaluates an LLM-based **multi-agent pipeline** that classifies software requirements as functional or non-functional (FR/NFR) and prioritises them with MoSCoW, and compares it with single-agent approaches. Two specialised agents (a classifier and a prioritizer, each an autonomous ReAct-style agent) work in sequence; how they coordinate (protocols P0, P2 and P3) is studied as a design decision of the pipeline. The benchmark is PrioReSpa, whose labels are the benchmark's automatic reference criteria, not independent human truth: agreement means agreement with the benchmark.

The pipeline can run fully locally via [Ollama](https://ollama.com), with no external API calls.

> **Status.** The code on `develop` implements the autonomous agents, the three coordination protocols, the frozen confirmatory design (v2) and its analysis. The evaluation design is being revised so that the architecture comparison (pipeline versus single agent) becomes the central question and coordination a design decision; that change will be recorded in an ADR once it is validated. Items marked *planned* are not implemented yet.

---

## Architecture

```
[Input: requirement text]
        ↓
  Classifier agent       ← FR / NFR + NFR category (11 PROMISE categories) + confidence
        ↓   typed message (inform)
  Prioritizer agent      ← MoSCoW priority + score
        ↓
  Cross-check            ← flags conflicts, e.g. a critical NFR with a low priority
        ↓
[Output: backlog.csv + per-run logs]
```

Each agent is autonomous (observe → decide → act loop): the model chooses its tools and when to finish. The prioritizer learns about the classification only through a typed message (`domain/messages.py`). What separates P0, P2 and P3 is who may send what to whom, and when; the rules are data in `pipeline/protocol_spec.py` and each run is checked against them.

### Strategies

`python -m cli.main run --strategy <name>`:

| Strategy | Description |
|---|---|
| `baseline` | Single LLM call: classification and prioritisation in one JSON answer |
| `pipeline` | Two specialised agents in a fixed LangGraph code path (non-agentic workflow, ADR-011); external architectural control |
| `pipeline_mediated` | Condition B of the submitted paper (ADR-009): blind resubmission of the whole batch; kept as history |
| `pipeline_agentic` (P0, fixed) | The two roles as autonomous agents, one-way handoff: the prioritizer has no way to ask back (ADR-012) |
| `pipeline_agentic_p2` (P2, peers) | P0 plus one round of dialogue: the prioritizer may ask the classifier to reconsider, the classifier agrees or refuses, and the prioritizer decides again (ADR-013) |
| `pipeline_agentic_p3` (P3, mediated) | P0 plus a mediator (environment code, not an agent) that reads the finished backlog and sends typed requests with evidence; the prioritizer agrees or refuses each one (ADR-013, ADR-017) |

*Planned:* `pipeline_agentic_single`, a single ReAct agent that classifies and prioritises in one episode, so that the multi-agent division of labour can be isolated from the ReAct loop itself. `agents/two_call_baseline.py` exists but is not exposed in the CLI.

### Evaluation design (planned, pending validation)

A ladder of architectures in which each rung adds one thing: `baseline` → `pipeline` (decomposition into two steps) → single ReAct agent (autonomy) → P0 (specialisation) → P2 and P3 (coordination). Fixed for all rungs: PrioReSpa ES/ES (N=401), `qwen2.5:7b`, temperature 0, seed 42, at least three repetitions per rung. Quality, cost, latency, reliability and coordination behaviour are reported separately, without a scalar index. A PROMISE F/NF-only run is planned as a sensitivity check with human-annotated labels. The frozen design that exists today is `experiments/configs/confirmatory.yml` (protocols only).

---

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) (local inference) **or** keys for a hosted provider (see *Supported LLM providers*)
- Docker + Docker Compose (optional, for containerised runs)
- NVIDIA GPU recommended (RTX 3050 6 GB or equivalent); CPU-only is slow but functional

---

## Setup

### 1. Clone and install

```bash
git clone <repository-url>
cd mas4re
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Configure the environment

```bash
cp .env.example .env
```

`.env.example` lists every variable that `config/settings.py` reads, with its default. Fill in only what you use. Note that the CLI's default `--model` and `--pri-model` are `azure/gpt-5-nano`; for local runs pass `--model ollama/qwen2.5:7b --pri-model ollama/qwen2.5:7b`, or use `--arm`, which takes the model from the frozen spec.

### 3. Pull models (Ollama)

```bash
make pull-models
# or manually:
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
ollama pull mistral:7b
```

### 4. Place the datasets

Neither dataset is versioned in this repository.

**PrioReSpa** (401 requirements in Spanish with type, PROMISE category and an automatic MoSCoW reference label; Zenodo 10.5281/zenodo.15552978, licence still to be confirmed) goes at:

```
datasets/data/priorespa/PrioReSpa.csv
```

The Portuguese version (`PrioReSpa_pt.csv`) is produced and checked by two scripts, in batches of at most 100 items (each command stays under 10 minutes and resumes from a checkpoint):

```bash
python scripts/translate_priorespa.py --model ollama/qwen2.5:7b --limit 25   # first batch
python scripts/validate_translation.py --pair priorespa                       # back-translation + BERTScore
python scripts/translate_priorespa.py                                         # the rest, repeat until done
```

**[PROMISE NFR](http://promise.site.uottawa.ca/SERepository/)** (625 requirements with human-annotated FR/NFR and category, no MoSCoW) goes at:

```
datasets/data/promise_nfr/promise_nfr_en.csv   # English original
datasets/data/promise_nfr/promise_nfr_pt.csv   # Portuguese (machine-translated)
```

Unit tests that need `PrioReSpa.csv` are skipped when it is absent, which is what happens in CI.

---

## Running experiments

### Individual runs

```bash
# 10-item smoke run of each strategy on PrioReSpa, primary cell (data ES, prompts ES), local model
python -m cli.main run --strategy pipeline_agentic    --dataset-name priorespa --data-lang es --lang es --n 10 --model ollama/qwen2.5:7b --pri-model ollama/qwen2.5:7b
python -m cli.main run --strategy pipeline_agentic_p2 --dataset-name priorespa --data-lang es --lang es --n 10 --model ollama/qwen2.5:7b --pri-model ollama/qwen2.5:7b
python -m cli.main run --strategy pipeline_agentic_p3 --dataset-name priorespa --data-lang es --lang es --n 10 --model ollama/qwen2.5:7b --pri-model ollama/qwen2.5:7b
python -m cli.main run --strategy pipeline            --dataset-name priorespa --data-lang es --lang es --n 10 --model ollama/qwen2.5:7b --pri-model ollama/qwen2.5:7b
python -m cli.main run --strategy baseline            --dataset-name priorespa --data-lang es --lang es --n 10 --model ollama/qwen2.5:7b
```

### Frozen arms

Switching the experiment's model is one edit: the `model:` field of `experiments/configs/confirmatory.yml` (`<provider>/<name>`, e.g. `ollama/qwen2.5:7b` or `foundry/gpt-4.1-mini`; providers are registered in `llm/factory.py` with `@provider`, so a new one needs no other change). Check a model before a long run, then run each arm exactly as frozen in the spec (`run` also checks the model first; `--no-preflight` skips it):

```bash
python -m cli.main check-model <provider>/<name>
python -m cli.main run --arm p0        # p0 | p0-repeat | p2 | p3 | control
```

### Output artifacts

Each run produces files under `experiments/results/{run_id}/`:

```
manifest.json   — frozen parameters (model, seed, temperature, dataset name and hash, data and
                  prompt language, git commit, information_regime, coordination protocol)
results.json    — classification and prioritisation metrics + full predictions
backlog.csv     — classification + priority of every processed requirement, best first
failed.csv      — requirements the agents could not process, with the recorded reason
                  (only written when there is at least one)
actions.jsonl   — one episode per agent and requirement (goal, beliefs, the actions the agent
                  chose and the ones on offer, tokens); only for `pipeline_agentic*`
messages.jsonl  — every typed message exchanged (the classifier's report, the peer or mediator
                  requests with their evidence, the replies); only when there was any
decisions.jsonl — the first-pass and final decision of every requirement
```

A run also records, in `metrics`, the protocol `conformance`, `interaction_failures` and the cost by phase. The analysis reports an `architecture_claim` per arm (ADR-015), and any run can be re-checked from its logs alone:

```bash
python -m experiments.replay_metrics <run_dir>
```

Each run gets its own folder, `<strategy>_<models>_<data-lang>-<prompt-lang>_n<N>[_<tag>]_<YYYYMMDD-HHMMSS>` (the local start time; starting the same run twice in the same second fails instead of mixing files). `manifest.json` and `results.json` also record `started_at`/`executed_at` and `finished_at` (ISO 8601 with the time zone), and the trace file carries the same name. `--tag` labels a run in the folder name and in `manifest.json`; the second P0 run (the noise floor) must be run with `--tag p0-repeat`.

`backlog.csv` is UTF-8 with BOM and `;`-separated, so it opens correctly in Excel with Portuguese locale. One row per requirement: type, NFR category, confidence and justification from the classifier; priority, score and justification from the prioritizer; and, when the dataset has a gold label, `reference_type`, `reference_category` and `type_correct`. `failed.csv` adds the stage, mode and evidence from `failure_detections`, plus every detection recorded for that requirement.

```bash
python -m cli.main run --strategy pipeline --n 50 --backlog-delimiter "," --no-reference-labels
python -m cli.main backlog experiments/results/<run_id>          # rebuild it for a finished run
```

`pipeline_agentic*` runs take `--max-steps` (step budget of each episode, default 8). Their `results.json` carries an `agent_activity` block per agent: valid and invalid actions, tools called, episodes ended by budget instead of by the agent, entropy of the action sequences and tokens; the `manifest.json` records each agent's budget and tools. `interaction` counts the requests, agreements and refusals between agents, and `mediator` (P3) the findings and the Must share before and after. On a dataset with MoSCoW reference labels, `prioritization` reports accuracy next to the majority-class baseline, Macro-F1, nominal and weighted kappa, rank correlations, per-class precision/recall, the confusion matrix and coverage.

Languages: `--data-lang` picks the requirement text (`es` or `pt`) and `--lang` the prompts (`pt`, `en` or `es`). ES/ES is the primary cell; ES/PT and PT/PT are sensitivity checks, and strategies are only compared inside one cell.

### Exploratory studies

Kept apart from the confirmatory design (ADR-016): they write to `experiments/exploratory/`, their manifests say `exploratory`, and they never enter `analyze_protocols`.

```bash
python -m cli.main explore --list
python -m cli.main explore --variant x2-mediator-active --arm p3
python -m cli.main explore --variant x4-llama31 --arm p0
python -m experiments.analyze_exploratory --warmup
python -m experiments.analyze_exploratory --variant x2-mediator-active
```

### Analysis and diagnostics

Every script below is run from the repository root, writes a JSON with a manifest (git commit, dataset hash, library versions, parameters and `information_regime`) to `experiments/results/analysis/`, and can be re-run to reproduce the reported numbers.

Confirmatory analysis of the three protocols (ADR-014; needs the frozen design and the tagged second P0 run). It finds the confirmatory run of each arm in `--results-dir` (default `experiments/results`) and refuses to guess when an arm is missing or ambiguous; explicit `--p0/--p2/--p3/--p0-repeat` paths take precedence:

```bash
python -m experiments.analyze_protocols
```

Agency and coordination, on real runs of one language cell (ADR-013, ADR-015):

```bash
python -m experiments.analyze_agency \
    --agentic experiments/results/<p0_run> --agentic experiments/results/<p2_run> \
    --agentic experiments/results/<p3_run> --workflow experiments/results/<pipeline_run>
```

It reports C1/C2/C4 from the logs, C5 (does an observation change the next action) as an association test, and C7 (agents against the workflow on the same items, paired by id) with cost and coverage beside the quality figures. It refuses to mix language cells.

Historical analysis, no LLM calls (reads the archived full-dataset runs, `--generation historical`):

```bash
python -m experiments.analyze_error_signals        # which signals predict F/NF errors
python -m experiments.analyze_coordination_power   # cross_check conflicts and Must share per run
python -m experiments.analyze_verifier_oracle      # classical verifier (hybrid, exploratory)
```

Diagnostics that call the LLM (keep other Ollama work idle while they run):

```bash
python -m experiments.diagnose_classifier_variants   # pre-ADR-011 / current / no critique / no memory
python -m experiments.diagnose_prioritizer_variants  # Must-Have inflation by component
python -m experiments.diagnose_retry_determinism     # does a blind retry reproduce pass 1?
```

### Result generations

`experiments/results/` is for **new** runs (agents from ADR-011 onward). Everything produced before ADR-011 and the critique fix lives in `experiments/results/archive_pre_adr011_20260920/` (see its `ARCHIVE.md`). The scripts read it through `experiments/paths.py` and take `--generation historical|active`, so runs from different generations are never analysed together by accident. The statistics and grid scripts of the submitted paper (PROMISE, three models) are no longer on `develop`: they live on the branches `artifact/sbqs-camera-ready` and `feat/rebuttal-sbqs`.

`information_regime` is `zero_shot` for everything except `analyze_verifier_oracle`, which trains on labelled data and is stamped `hybrid_exploratory` so it is never mixed with zero-shot results. Note that the agents have a `recall` tool over an episodic memory of items already processed in the same batch (their own outputs, never the reference labels).

---

## Docker

```bash
# Unit tests only
make test

# App + Ollama (downloads models on first run)
make up-local
# or:
docker compose --profile local up

# Jupyter Lab at http://localhost:8888
docker compose --profile notebook up

# Full stack: app + Ollama + Jupyter
docker compose --profile local,notebook up

# Run specific tests inside the container
docker compose run --rm app pytest tests/unit -v
```

---

## Development

```bash
make lint          # ruff check + format check
make lint-fix      # auto-fix lint issues
make typecheck     # mypy over agents config domain evaluation llm prompts pipeline
make test-local    # pytest tests/unit (local venv, no Docker)
make test-integ    # integration tests (requires Ollama running)
```

CI (`.github/workflows/ci.yml`, on push and pull request to `main` and `develop`) runs two jobs: *Lint & Typecheck* (ruff and mypy) and *Testes Unitários* (`pytest tests/unit`). Work happens on short-lived branches cut from `develop` and delivered by pull request.

Pre-commit hooks run on every commit: ruff lint + format, secret detection, YAML/TOML validation. Direct commits to `main` are blocked.

```bash
pip install pre-commit
pre-commit install
```

---

## Supported LLM providers

Models are written `<provider>/<name>`; providers are registered in `llm/factory.py` with `@provider`.

| Model prefix | Provider | Example |
|---|---|---|
| `ollama/<name>` | Ollama (local) | `ollama/qwen2.5:7b` |
| `azure/<deployment>` | Azure OpenAI | `azure/gpt-4o-mini` |
| `foundry/<deployment>` | Azure AI Foundry | `foundry/gpt-4.1-mini` |
| `deepseek/<model>` | DeepSeek API (OpenAI-compatible; needs `DEEPSEEK_API_KEY`) | `deepseek/deepseek-chat` |
| `anthropic/<model>` | Anthropic (needs `ANTHROPIC_API_KEY`) | `anthropic/claude-haiku-4-5` |
| `groq/<model>` | Groq (needs `GROQ_API_KEY`) | `groq/llama-3.3-70b-versatile` |

Bare names still work: `claude*` goes to Anthropic, and `llama*`, `qwen*`, `mixtral*`, `gemma*` go to Groq. Switch providers by changing the model in `.env` or on the command line; no code changes are required.

---

## Project structure

```
mas4re/
├── agents/          # BaseAgent, classic agents (classification, prioritization, baseline, two-call),
│                    #   episodic memory; agentic/ holds the autonomous ReAct agents (runtime, toolkit)
├── cli/             # Typer app: run, explore, check-model, backlog, eval, compare
├── config/          # Pydantic settings (loaded from .env), logging
├── datasets/        # DatasetAdapter ABC, PROMISE and PrioReSpa adapters, registry, ES→PT translation
├── docs/adr/        # Architecture decision records (ADR-000 to ADR-017)
├── domain/          # Requirement, PipelineState, typed messages, agent actions, enums, failures
├── evaluation/      # Metrics, protocol conformance, agent activity, cross-agent check, failure detectors
├── experiments/     # Runner, strategies, confirmatory.py + configs/, analysis scripts
├── llm/             # Provider factory, JSON parser, preflight
├── notebooks/       # Exploratory notebooks
├── pipeline/        # LangGraph graph and nodes; protocols.py (P0/P2/P3), protocol_spec.py, mediation.py
├── prompts/         # v1 (workflow) and v2 (autonomous agents, mediator) prompt builders, PT/EN/ES
├── scripts/         # Dataset conversion, ES→PT translation and validation
└── tests/           # unit (pytest), integration (needs Ollama), helpers (scripted LLM), fixtures
```

---

## Metrics

Classification, prioritisation and cost are reported separately, never as one index.

**Implemented**

| Dimension | Metrics |
|---|---|
| Classification (FR/NFR) | Macro-F1, accuracy, MCC, F1 per class; F1 per PROMISE category |
| Prioritisation (MoSCoW) | Accuracy next to the majority-class baseline, Macro-F1, nominal kappa; weighted kappa and rank correlations only once the ordinal mapping is verified (`ORDINAL_MAPPING_VERIFIED`); per-class precision/recall, confusion matrix, coverage |
| Inference | Paired by `requirement_id`: permutation test, bootstrap, exact McNemar, Wilcoxon, Friedman, Holm |
| Cost and reliability | LLM calls, tokens and latency per requirement; coverage, episodes ended by budget, failures per 100 calls |
| Coordination | Requests, agreements, refusals, entropy of action sequences, protocol conformance, architecture verdict (`supported`, `minimal`, `not_supported`) |

**Planned**

- MoSCoW primary set for PrioReSpa (Must 182, Should 205, Could 13, Won't 1): Could and Won't collapsed into one class, multiclass MCC and Must-versus-rest MCC next to kappa; four-class Macro-F1 kept as descriptive only, because the Won't class has a single item.
- Cohen's g with an exact confidence interval for McNemar, paired bootstrap of the kappa and MCC differences, Fleiss' kappa across repetitions.
- Tokens and retries in the non-agentic arms, so cost is comparable across all architectures.

---

## License

Not yet defined for the code. The licence of the PrioReSpa dataset on Zenodo is still to be confirmed; check it before redistributing the data.
