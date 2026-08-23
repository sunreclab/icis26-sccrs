# unified-crs-eval

A unified evaluation framework for conversational recommender systems (CRS)
based on the iEvaLM multi-turn LLM user-simulation protocol, reproducing and
benchmarking MACRS, CRAVE and SCCRS side by side.

## Directory Layout

```
unified-crs-eval/
├── core/       # shared infrastructure: LLM client, data loading, user simulator, metrics, Ollama watchdog
├── methods/    # the three CRS methods: base (interface), macrs, crave, sccrs
├── scripts/    # entry-point scripts (run from the project root)
├── iEvaLM-CRS-main/
│   └── data/   # datasets (redial, redial_eval, opendialkg, opendialkg_eval)
└── requirements.txt
```

## Getting Started

1. **Install dependencies**

   ```
   pip install -r requirements.txt
   ```

2. **Data**: the datasets live in `iEvaLM-CRS-main/data/` (bundled with this
   repo — no setup needed). Each dataset folder contains `entity2id.json`,
   `id2info.json` and the `*_eval` test splits. LLM backend: Ollama by default
   (model `qwen3.5:9b`; override via `OLLAMA_MODEL` etc., see `core/config.py`).

3. **Smoke test** (no real LLM required; verifies the environment and data loading)

   ```
   python scripts/smoke_test.py
   ```

## Entry-point Scripts

| Command | Purpose |
|---|---|
| `python scripts/simulate.py --dataset redial_eval --method macrs` | Main evaluation driver: multi-turn LLM-user-simulated dialogues, saved under `save_{turn_num}/` |
| `python scripts/evaluate.py --turn_num 15 --dataset redial_eval --method macrs` | Compute recall@k, hit_rate@k, success_rate@k, average_turns from saved dialogues |
| `python scripts/sample_run.py` | Pilot run: sample N dialogues per test set, run all methods, print a comparison table (`save_sample{N}/`) |
| `python scripts/interactive.py` | Interactive chat: a human plays the user against any method live (saved under `save_interactive/`) |
| `python scripts/socratic_eval.py --turn_num 15` | SCCRS Socraticness evaluation: LLM judge scores the five-criterion rubric and prints a comparison table |
| `python scripts/exp_bank.py --dataset redial_eval --max_samples 500` | Warm up the SCCRS collaborative experience bank from training splits (`exp/{kg_dataset}_bank.jsonl`) |
| `python scripts/exp_gain.py --dataset redial_eval --role cot --max_samples 200` | CRAVE verbalized-experience generation from training splits (cot/dca roles) |
| `python scripts/smoke_test.py` | Offline smoke test: FakeLLM end-to-end check of data loading, simulation loop, saving and metrics |

All scripts accept `--dataset` (`redial_eval` / `opendialkg_eval`), `--method`
(`macrs` / `crave_cot` / `crave_dca` / `sccrs` / `sccrs_no_sa` / `sccrs_no_er`),
`--backend` (`ollama` / `deepseek`) and more; see `python scripts/xxx.py --help`.
