# Gated activation functions in small Transformers

Erick Lascano · NLP final project · December 2026

## AI disclosure

I developed the project idea and research questions and wrote the original proposal. I used OpenAI Codex to generate all the project code, run the experiments, and analyze the results.

## What was measured

The experiment compares GELU/GEGLU, SiLU/SwiGLU and ReLU/ReGLU on TinyStories, WikiText-2 raw and the language-modeling version of Penn Treebank. Each of 90 CPU training runs uses 326,592 parameters and 384 updates. The three initial seeds (17, 43, 89) were supplemented with two more (101, 131) for all conditions. The metric is final validation perplexity on corpus-specific byte BPE tokens. No test data was used. The small prefixes, tokenization, context and schedule limit comparisons with published full-corpus numbers.

- [summary.csv](results/summary.csv) contains means, sample standard deviations, medians and ranges.
- [paired_final.csv](results/paired_final.csv) compares paired seeds. A negative change favors the first model. The percentage is 100 times the ratio of perplexities minus 100, computed per seed and then averaged. The first three contrasts per corpus give 36 wins in 45 comparisons. SwiGLU versus GEGLU gives 8 in 15.
- [curves.csv](results/curves.csv) has every evaluation, including initialization. Training NLL is the average over batches since the last evaluation. Validation NLL uses the current weights over all 16,384 target tokens. Times include validation and depend on parallelism.
- [activation_order.csv](results/activation_order.csv) checks the comparison motivated by [Kunc and Kléma (2024)](https://arxiv.org/abs/2402.09092). It records the SiLU minus GELU and SwiGLU minus GEGLU differences. Opposite signs indicate that gating reversed the ranking, which happened in 4 of 15 seed and dataset pairs.
- [paired_curves.csv](results/paired_curves.csv) traces each comparison over eight evaluations.
- [baselines.csv](results/baselines.csv) and [diagnostics.csv](results/diagnostics.csv) give the count baselines, fixed equal-weight mixtures and log-score differences on seen and unseen pairs. A positive log gain favors the neural model. The split uses the observed target and serves only for analysis.
- Local files in results/runs contain a CSV, a vector of 256 final block losses (.npy), and a model state dictionary (.pt) per run. The repository includes CSVs and block losses. Model weights, token streams and raw corpora stay local.

## Reproduce

Use the project root as the working directory. The runs used Python 3.14.0, PyTorch 2.15.0 and macOS on Apple M2 Max. Versions are pinned in requirements.txt. Install curl and Make. Library versions and CPU kernels can affect exact floating-point results.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
make all JOBS=6
```

This downloads the data, rebuilds tokenizers, runs the tests, trains missing models, rescores all checkpoints, and regenerates tables and figures. Each worker uses one PyTorch thread by default. Lower JOBS for a smaller machine. Existing complete runs are skipped. A fresh clone retrains all runs because the checkpoints are omitted. Keep an unchanged copy of the original results when comparing reruns.

To regenerate the summaries, tables and plots without training, run `python3 analyze.py`. The script reads the supplied CSVs and writes summaries to `results/` and figures to `report/figures/`.

To run one new model separately, use the following commands.

```sh
make test
python3 train.py --jobs 1 --corpora tiny --activations GEGLU --seeds 17 --out tmp/retest
```

For a fresh full grid in a separate location, pass `--out tmp/fresh/runs` to train.py and run `python3 audit.py --checkpoints --runs tmp/fresh/runs`. The analysis script reads the standard results directory. Use separate output locations for modified configurations because the resume check uses corpus, activation and seed filenames.

## Implementation and data

- [download.py](download.py) fetches public Hugging Face files for [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) and [PTB](https://huggingface.co/datasets/ptb-text-only/ptb_text_only). It retrieves only the first 4,000,000 bytes per TinyStories split and discards the partial final story. WikiText and PTB use Parquet. The PTB conversion branch can change, so the reference checksums matter. Consult the respective dataset terms before redistributing any data.
- [prepare.py](prepare.py) strips outer whitespace, skips empty rows and inserts a record separator. BPE uses the full byte alphabet and a training-only prefix, with record boundaries excluded from merges. [data/reference.json](data/reference.json) pins file and token hashes.
- [model.py](model.py) defines the tied-embedding decoder. The two gated input projections share one concatenated linear layer. [train.py](train.py) fixes training and evaluation budgets, seeds, optimizer and schedule.
- [test_project.py](test_project.py) checks causality, gate math, matched budgets and initialization, batch alignment and data integrity. [audit.py](audit.py) reloads all 90 checkpoints, uses log-softmax and indexed targets in batches of 16 to check saved losses, then computes count-based diagnostics. [analyze.py](analyze.py) validates the complete grid and creates the summaries and vector plots.
