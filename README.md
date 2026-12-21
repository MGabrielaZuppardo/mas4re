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
