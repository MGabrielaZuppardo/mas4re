# MAS4RE

LLM agents that classify software requirements (functional or non-functional) and prioritize them
(MoSCoW). The study compares a multi-agent pipeline with single-agent approaches and with different
coordination protocols.

| Strategy | What it is |
|---|---|
| `baseline` | one LLM call |
| `pipeline` | two steps, no agent autonomy |
| `pipeline_agentic` | two agents, one-way handoff (P0) |
| `pipeline_agentic_p2` | two agents, the prioritizer can ask the classifier to reconsider (P2) |
| `pipeline_agentic_p3` | two agents, a rule-based mediator asks for revisions (P3) |

## Setup

Requires Python 3.11+ and [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env
ollama pull qwen2.5:7b
```

Download `PrioReSpa.csv` from [Zenodo](https://doi.org/10.5281/zenodo.15552978) (CC BY 4.0) into
`datasets/data/priorespa/`. Its labels are benchmark references, not independent human truth.

### Promise+

The study does not read the original Promise+ file ([Zenodo](https://doi.org/10.5281/zenodo.12805484),
CC BY 4.0). It reads a clean version, which this command generates (it downloads the original if it is
missing):

```bash
python -m scripts.prepare_promise_plus
```

The clean version is needed because the original has:

| Problem in the original | Why it matters | What the script does |
|---|---|---|
| 969 rows have no comma before the class | a strict ARFF reader fails or loses them | reads both formats and stops at any row it does not recognize |
| 116 rows repeat a text already in the file | the same requirement would count more than once | keeps the first occurrence |
| 4 texts (8 rows) have two different classes | the right label is unknown | removes them |
| number 49 is used by two projects | resampling by project would mix them | renames the second one to `49b` |
| projects 46 and 67, and 58 and 59, share requirements | they are not independent | gives each pair one `grupo_projeto` (88 projects, 86 groups) |
| 37 texts have encoding leftovers (`\92` for an apostrophe) | the model would read text nobody wrote | restores the characters |

The result has 3,553 of the 3,677 original requirements. The column `amostra` marks the fixed sample of
2,074 (all 1,374 non-functional and 700 functional, seed 20261223), the same for every condition, model
and run, so that the comparisons are paired. The removed rows and the reason for each are in
`promise_plus_removidos.csv`.

The files stay in `datasets/data/promise_plus/`, outside Git. The script only writes them if the
original's MD5, the expected counts and the SHA-256 of the result all match, and a run with
`--dataset-name promise_plus` refuses a file with any other content.

## Run

Quick test with 10 requirements:

```bash
python -m cli.main run --strategy pipeline_agentic --dataset-name priorespa --data-lang es --lang es \
    --n 10 --model ollama/qwen2.5:7b --pri-model ollama/qwen2.5:7b
```

Full runs, exactly as frozen in `experiments/configs/confirmatory.yml`:

```bash
python -m cli.main run --arm p0       # p0 | p0-repeat | p2 | p3 | control
python -m experiments.analyze_protocols
```

Results go to `experiments/results/`. Other commands: `python -m cli.main --help`.

## Develop

```bash
make test-local
make lint
make typecheck
```

## License

MIT
