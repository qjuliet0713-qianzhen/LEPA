# LEPA

Official reproduction package for **LEPA: LLM-Efficient Preference Alignment
for Text-Attributed Graph Anomaly Detection** (anonymous AAAI submission).

This directory contains only source code and configuration. Datasets,
pretrained checkpoints, LLM caches, and API credentials are intentionally
excluded.

## What is released

The code follows the final paper pipeline:

1. Stage I trains a two-layer residual GCN node-context detector and averages
   the last 50% of checkpoints with SWA.
2. Offline acquisition selects a sublinear number of graph-aware node pairs,
   calls an OpenAI-compatible `deepseek-v4-flash` endpoint, filters and weights
   preferences by confidence, retains the prompt's graded endpoint scores, then
   constructs propagated and weak-anchor relations.
3. Alignment freezes every Stage-I parameter and trains only the
   context-deviation fusion module for three epochs.
4. Inference integrates backbone and aligned scores using label-free Spearman
   rank agreement. No test-time LLM call is needed.

Research-only branches from development—M1/M3 fusion, residual adapters,
Bradley–Terry fitting, score teachers, alternative readouts, and oracle
selection—are not included in the public CLI.

## Repository layout

```text
LEPA/
├── data/                    # User-provided benchmark files
├── checkpoints/             # Generated Stage-I checkpoints
├── cache/                   # Optional request/response JSONL caches
├── outputs/                 # Generated alignment and evaluation artifacts
├── lepa/
│   ├── pretrain.py          # Stage-I pretraining and stochastic scoring
│   ├── prompts.py           # Exact dataset-aware prompt templates
│   ├── configs/             # Shared method config + dataset overrides
│   ├── acquisition.py       # Seed selection and pair construction
│   ├── llm_client.py        # Resumable API/cache transport
│   ├── preferences.py       # Reliability, propagation, anchors, aggregation
│   ├── alignment.py         # Alignment training, readout, orchestration
│   ├── model.py             # Backbone and context-deviation fusion
│   ├── evaluate.py          # Label-isolated final evaluation
│   └── cli.py               # Curated command-line interface
├── scripts/                 # Reproduction helpers
└── tests/                   # Unit and release-integrity checks
```

## Environment

The paper used Python 3.10.20, PyTorch 1.12.1, CUDA 11.6,
PyTorch Geometric 2.1.0, DGL 1.1.1, and one NVIDIA RTX 3090 per graph run.
The release removes the runtime DGL/PyG extension dependency and implements the
paper's default unweighted GCN normalization directly in PyTorch, while keeping
checkpoint-compatible parameter names. Install the CUDA-specific PyTorch wheel
before installing the remaining packages.

```bash
conda create -n lepa python=3.10.20 -y
conda activate lepa

# Install the PyTorch 1.12.1 + CUDA 11.6 wheel first.
pip install -r requirements.txt
pip install -e .
python -m lepa config --dataset Cora
```

Datasets, checkpoints, caches, and outputs are not distributed. Commands create
their output directories automatically. Prepare the benchmark inputs as:

```text
data/processed/
├── Cora/Cora.{mat,csv}
├── Pubmed/Pubmed.{mat,csv}
├── History/History.{mat,csv}
└── Arxiv/Arxiv.{mat,csv}
```

Each MAT file must contain `Network` (or `A`), `Attributes` (or `X`), and
`Label` (or `gnd`). Each CSV file must contain zero-based integer `node_id` and
string `text` columns aligned with the MAT rows. The reported experiments use
frozen `BAAI/bge-base-en-v1.5` embeddings as the attribute matrix and follow
the CoLL anomaly-construction protocol. LEPA never updates the text encoder.

The paper's target metrics are listed in
[docs/EXPECTED_RESULTS.md](docs/EXPECTED_RESULTS.md).
Exact implementation details that should be reflected in the camera-ready
notation are documented in
[docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md).

## Reproduction

All method hyperparameters are stored in `lepa/configs/default.yaml`; the four
dataset files override only Stage-I learning rate, epochs, and batch size.
`python -m lepa config` prints the fully resolved and validated configuration.

### Framework
![Framework](./framework.png)

### 1. Stage-I pretraining

```bash
python -m lepa pretrain \
  --dataset Cora \
  --seed 1 \
  --device cuda:0
```

The default checkpoint is `checkpoints/Cora_seed1.pt`. Repeat with seeds 1–5
when reproducing Stage-I statistics. Main alignment runs use the selected
Stage-I checkpoint stated in the paper protocol and reuse one fixed LLM cache.

### 2. Prepare the offline comparison cache

```bash
python -m lepa align \
  --stage prepare \
  --dataset Cora \
  --checkpoint checkpoints/Cora_seed1.pt \
  --requests-file cache/requests/Cora.jsonl \
  --output-dir outputs/Cora/acquisition \
  --device cuda:0
```

The paper budgets are computed by
`clip(round(2.5 * sqrt(N)), 240, 1000)`: 240, 351, 510, and 1,000 pairs for
Cora, Pubmed, History, and Arxiv, respectively.

### 3. Call the LLM

```bash
export RUNAPI_API_KEY="..."
python -m lepa align \
  --stage call \
  --dataset Cora \
  --requests-file cache/requests/Cora.jsonl \
  --responses-file cache/responses/Cora.jsonl \
  --output-dir outputs/Cora/acquisition
```

The default endpoint is `https://runapi.co/v1/chat/completions` (formed from
the configured base URL) with model name `deepseek-v4-flash`. The key is read
only from the configured environment variable and is never written to a
manifest. Calls are resumable: successful response IDs already in the JSONL
cache are skipped.

The same explicit cache paths must be supplied consistently to the `prepare`,
`call`, and `train` stages. Omitting them stores both JSONL files inside the
selected output directory instead.

### 4. Train alignment from the frozen cache

```bash
python -m lepa align \
  --stage train \
  --dataset Cora \
  --checkpoint checkpoints/Cora_seed1.pt \
  --requests-file cache/requests/Cora.jsonl \
  --responses-file cache/responses/Cora.jsonl \
  --output-dir outputs/Cora/seed_1 \
  --seed 1 \
  --device cuda:0
```

Run seeds 1–5 against the same response cache. Alignment never extracts anomaly
labels. It writes the final score vector to
`outputs/<dataset>/seed_<seed>/checkpoints/<dataset>_cycle_01_final_score.npy`.
`--strict-deterministic` is available for environments whose PyTorch/CUDA
kernels support deterministic indexed reductions; CPU smoke tests use it.

For a fresh end-to-end run, `--stage run` combines prepare, call, and train.

### 5. Evaluate saved scores

```bash
python -m lepa evaluate \
  --dataset Cora \
  --score-file outputs/Cora/seed_1/checkpoints/Cora_cycle_01_final_score.npy \
  --output outputs/Cora/seed_1/metrics.json
```

This is the only alignment/readout command that extracts ground-truth labels.
Aggregate seeds 1–5 with the sample standard deviation (`ddof=1`).

```bash
python scripts/summarize_metrics.py outputs/Cora/seed_*/metrics.json
```

## Reproducibility safeguards

- The release config rejects changes to the final fusion, frozen-backbone,
  one-round, confidence-calibration, or rank-agreement protocol.
- Every alignment run records the resolved config, non-secret arguments,
  runtime versions, and SHA-256 hashes of input checkpoints.
- A partial response cache fails closed and cannot silently change the query
  budget used by an alignment run.
- The fusion residual coefficient is initialized to zero. If no three-epoch
  checkpoint improves the label-free objective, the initial alignment state is
  retained.
- Final metrics are separated from training; no anomaly label participates in
  pair acquisition, preference construction, optimization, checkpoint
  selection, or score integration.

## Tests

```bash
python -m unittest discover -v
python -m compileall -q lepa
```

## License and citation

Code is released under the MIT License. Citation metadata will be added soon.
