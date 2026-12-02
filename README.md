# One in a Krillion

CS 571 (NLP) final project. Team: Hakan Tatari, Jason Park, Zhuoxi Han.

Krillion is a daily trivia game in which every prompt ("Name a bird of prey") accepts many answers, and rarer valid
answers score more points. This project asks whether large language models can give answers that are both **correct**
and **rare**, and whether filtering a model's candidate answers reduces made-up answers.

This repository contains the benchmark, the scorer, the baseline experiments, and the verification methods.

## Repository structure

| Path | Contents |
|---|---|
| `data/processed/` | Benchmark files (prompt table, dev/test split, metadata) |
| `data/raw/` | Answer-sheet snapshots (not tracked in git; see [Data source](#data-source-and-caveats)) |
| `scripts/` | Data pipeline, benchmark builder, scorer, Opus 5.5 runner |
| `results/` | Results files from the Opus 5.5 experiment |
| `part2_release/` | Part 2: Qwen3-8B baselines and decoding experiments ([results](part2_release/RESULTS_EN.md)) |
| `part3/` | Part 3: verbalized sampling and verification methods ([details](part3/README.md)) |

## Setup

Python 3.11 or newer. The benchmark and scorer use only the standard library.

```bash
python scripts/update_snapshot.py
```

This downloads the answer data into `data/raw/`. The benchmark in `data/processed/` is built from snapshot
`krillion-answers_20261128T084012Z_008cde3.csv.gz`. `update_snapshot.py` always fetches the newest snapshot, so
results must use the snapshot the benchmark was built from (the scorer checks its hash).

## Benchmark (v2)

| File | Contents |
|---|---|
| `prompts_v2.csv` | One row per daily prompt: `prompt_id, date, round, prompt, category, n_answers`, and answer counts per tier |
| `split_v2.csv` | `prompt_id, group_id, split` (`dev` or `test`) |
| `benchmark_v2.json` | Snapshot name and sha256, test cutoff date, counts |

- **951 prompts** from 136 daily dives (2026-07-16 to 2026-11-28): **475 dev, 476 test.**
- **Prompt IDs** have the form `<date>_r<round>`, e.g. `2026-11-18_r3`.
- **Split:** dives before 2026-09-22 (the release date of Claude Opus 5.5) are dev; dives on or after it are test.
  Prompts with identical normalized text share a `group_id`, and no group crosses the split.
- **Protocol:** all choices (prompts, decoding settings, method parameters, matching rules) are made on dev. Test is
  evaluated once, with frozen settings.
- **v1** (`*_v1.*`, newest 20% of dives as test) is kept for reference only. Results across versions are not comparable.

## Scoring

The scorer reads a CSV with one answer per row:

```
prompt_id,model,method,run,answer
2026-07-16_r2,example-model,direct,0,Kenya
```

An empty `answer` marks a failed or unparseable run and scores 0.

```bash
python scripts/score.py results/<file>.csv
```

The scorer writes `<file>_scored.csv` (adding `valid, tier, points, matched, rule`) and reports, per split, model and
method:

| Metric | Definition |
|---|---|
| Validity (`valid%`) | Share of answers found on the official answer sheet |
| Mean score (`mean`) | Average points over all answers, with invalid answers counted as 0 |
| Mean valid points (`mean\|valid`) | Average points of valid answers only |
| `by rule` | Number of valid answers matched by a fallback rule |

**Points** follow the game: One in a Krillion 100, Deep Cut 85, Rare 60, Schooler 30, Too Clever 15, Plankton 10.

**Matching.** Answers are matched exactly after normalization (case, accents, punctuation and a leading "the" are
ignored; `scripts/common.py: norm`). If no exact match exists, three fallback rules try alternative spellings. Each
rule can only match an answer already on that prompt's sheet:

| Rule | Example |
|---|---|
| `title` | "King Tupou VI of Tonga" → "Tupou VI" |
| `category word` | "Stop sign" → "Stop" (road signs); "Solar" → "Solar energy" (types of energy) |
| `first name` | "Chandler Bing" → "Chandler" (character prompts only) |

The rules were selected on dev; every rule-based match in the development pilot was checked by hand. There is no
general alias or typo handling. Validity therefore measures agreement with the official sheet, not factual accuracy:
correct answers missing from the sheet, or spelled differently, score 0.

**Python interface:**

```python
import sys; sys.path.insert(0, "scripts")
from score import Scorer
Scorer("v2").score("2026-07-16_r2", "Kenya")   # (True, 'plankton', 10, 'Kenya', 'exact')
```

`scripts/example_baselines.py` produces a model-free results file for testing the pipeline end to end.

## Experiments

### Baselines

Two baseline methods are evaluated against the benchmark:

- **Direct:** the prompt as written.
- **Uncommon:** the prompt plus an instruction to give an uncommon answer that is still correct.

**Main results (Qwen3-8B, test set, 476 prompts × 2 samples).** See [Part 2](part2_release/RESULTS_EN.md) for
decoding experiments and confidence intervals.

| Method | Validity | Mean score |
|---|---|---|
| Direct | 73.4% | 11.3 |
| Uncommon | 49.6% | 21.2 |

**Exploratory experiment (Claude Opus 5.5, 50 dev prompts × 10 samples).** A pilot with a stronger API model. It
uses dev data only and is not a test result.

| Method | Validity | Mean score |
|---|---|---|
| Direct | 96.4% | 10.9 |
| Uncommon | 88.8% | 62.6 |

To reproduce the Opus experiment (requires the `anthropic` package and an `ANTHROPIC_API_KEY` environment variable):

```bash
python scripts/run_opus.py --method direct --limit 50
python scripts/run_opus.py --method uncommon --limit 50
python scripts/score.py results/opus_direct_dev_n50s0.csv
```

The runner gives the model no tools, so it has no web access. Refusals and truncated replies are recorded as failed
runs (score 0) and are not re-run on another model. API errors are not recorded, so a rerun retries them; completed
runs are never repeated. Claude models do not accept temperature or top-p, so the decoding experiments use Qwen3-8B.

### Verbalized sampling and verification

[Part 3](part3/README.md) implements verbalized sampling (the model lists candidates with stated probabilities) and two
filters applied to the same candidate pools: a Wikidata check and a model self-check.

## Data source and caveats

- **Source:** [Microhx/krillion-answers](https://github.com/Microhx/krillion-answers), an unofficial dataset derived
  from Krillion's public answer reveals. The dataset's code is MIT-licensed; the game content (prompts, answers,
  tiers) belongs to Krillion's creator and is used here for non-commercial research. Snapshots are not tracked in git,
  and `data/raw/DATA-NOTICE.md` must accompany any copy.
- **Sheets are captured once, around each dive's release.** Krillion adds answers after release, so some correct
  answers score 0.
- **No aliases:** alternative names and spellings match only through the fallback rules above.
- **Non-Latin answers** cannot be matched, because normalization keeps Latin characters only.
- **Missing data:** 2026-07-30 round 3 is absent from the source.
- **Near-duplicate grouping** uses normalized text only; reworded repeats of the same question are not grouped.
- **Contamination:** Claude Opus 5.5's training data ends in June 2026, before Krillion's first dive. Each additional
  model's training cutoff should be checked against the benchmark dates.
