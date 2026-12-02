# Part 2 — Results and Part 3 Handoff

**Part 2 is complete.** This folder contains the code, recorded results, and integration guide for our local **Qwen3-8B MLX 4-bit** experiments on the Krillion benchmark.

## Start here

| Looking for… | Open |
| --- | --- |
| Results, comparisons, and limitations | [RESULTS_EN.md](RESULTS_EN.md) |
| How to connect Part 3 | [PART3_HANDOFF.md](PART3_HANDOFF.md) |
| Code, environment, and run instructions | [runtime/README.md](runtime/README.md) |
| Per-answer results and call records | [evidence/README.md](evidence/README.md) |

Small summary tables are available for the [main test](reports/data/main_test_summary.csv) and the [development supplement](reports/data/supplement_summary.csv).

## Main test results

We used **475 development prompts** to select decoding settings, froze the configuration, and evaluated **476 test prompts**, with two repeats per method.

| Method | Mean game points | Answer-sheet matching |
| --- | ---: | ---: |
| Direct, temperature 1.0 | 11.2868 | 73.424% |
| Selected decoding, temperature 1.3 | 11.4286 | 72.164% |
| Uncommon-answer prompting | 21.1502 | 49.580% |

Temperature 1.3 gave a **1.26%** increase in mean points, but the confidence interval included zero, so the gain is not clearly established. Asking for uncommon answers produced a much higher score, with fewer answers matching the answer sheet.

Mean points include invalid and failed answers as zeros. Matching rate measures acceptance by the saved answer sheet; it is not independently verified factual accuracy.

## Additional development experiment

We also completed **19,000 calls**: 475 development prompts × five repeats × eight decoding settings. The highest mean was only **0.63% above this experiment's Direct baseline**, with no clear score advantage after accounting for uncertainty.

This supplement was run **after the original test results were viewed**. It is exploratory development work, not a new test result. The original test configuration and results remain fixed.

## For Part 3

Start with [PART3_HANDOFF.md](PART3_HANDOFF.md). It explains the model interface, benchmark split, scoring rules, and baseline files.

- Reuse the raw-generation interface in `runtime/` for candidate generation.
- Use [baseline_dev.csv](handoff/baseline_dev.csv) and [baseline_test.csv](handoff/baseline_test.csv) for final-answer comparisons. These single-answer files are **not VS candidate pools**.
- Part 3 still needs its own candidate parsing, verification, selection, and full call/token accounting.
- Choose Part 3 settings on development data before evaluating them on test, and disclose that the shared test results have already been viewed.

## Quick checks — no model calls

From the **repository root**, with Python 3.11 or newer:

```bash
python3 part2_release/tools/verify_release.py
python3 part2_release/handoff/backend_contract_check.py
```

These check file integrity, saved-result consistency, and the backend interface. They do not load a model, download data, or call an API. They do not rerun the experiments.

Source information is in [provenance.json](provenance.json), and file hashes are in [CHECKSUMS.sha256](CHECKSUMS.sha256). Please retain the [data notice](runtime/data/raw/DATA-NOTICE.md) with the benchmark.
