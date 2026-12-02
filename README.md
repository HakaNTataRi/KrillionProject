# One in a Krillion: benchmark and evaluation

CS 571 project. Can LLMs give answers to "Name a ___" prompts that are both **correct** and **rare**?
This repo holds the benchmark (Krillion daily prompts with their full official answer sheets) and the scorer.

## Setup

Python 3.11+, standard library only.

```bash
python scripts/update_snapshot.py      # downloads the answer data into data/raw/ (not in git, see "Data source")
```

The benchmark files in `data/processed/` are already built from snapshot
`krillion-answers_20261128T084012Z_008cde3.csv.gz`. `update_snapshot.py` always fetches the *newest* data,
so if your download is newer, ask for that snapshot file directly or rebuild with a new version (below).

## Benchmark v2 (`data/processed/`), the current version

| File | Contents |
|---|---|
| `prompts_v2.csv` | One row per daily prompt: `prompt_id, date, round, prompt, category, n_answers`, then answer counts per tier (`n_krillion … n_plankton`) |
| `split_v2.csv` | `prompt_id, group_id, split` (`dev` / `test`) |
| `benchmark_v2.json` | Snapshot name + sha256, test cutoff date, counts |

- **951 prompts** from 136 daily dives (2026-07-16 to 2026-11-28). **475 dev, 476 test.**
- **`prompt_id`** = `<date>_r<round>`, e.g. `2026-11-18_r3`.
- **Split at Claude Opus 5.5's release date (2026-09-22):** dives before it are **dev**, dives on or after it are **test**.
  Prompts whose text is identical after normalization share a `group_id`, and a group never crosses the split.
  (Opus 5.5's training data ends June 2026, before Krillion's first dive, so no prompt here is in its training data.)
- **Rule:** make every choice (prompts, decoding settings, VS parameters, …) on **dev**. Run **test** once at the end.
- **v1** (`*_v1.*`, newest 20% of dives = test, from 2026-11-01) is kept for reference. Don't mix results across versions.

## Scoring

**Your part:** write one CSV per experiment, with one answer per row:

```
prompt_id,model,method,run,answer
2026-07-16_r2,gpt-x,direct,0,Kenya
2026-07-16_r2,gpt-x,direct,1,Wakanda
```

Leave `answer` empty if a run failed or couldn't be parsed (it scores 0). Then:

```bash
python scripts/score.py results/my_run.csv
```

It writes `results/my_run_scored.csv` (adds `valid, tier, points, matched, rule`) and prints, per split / model / method:

| Metric | Meaning |
|---|---|
| `valid%` | share of answers on the official sheet |
| `mean` | average points, invalid = 0 (the Krillion-style score) |
| `mean\|valid` | average points of the valid answers only (how rare the correct answers are) |
| `by rule` | how many valid answers were matched by a fallback rule instead of exactly |

**Points** are the game's own: One in a Krillion 100, Deep Cut 85, Rare 60, Schooler 30, Too Clever 15, Plankton 10.

**Matching:** first an exact match, where case, accents, punctuation and a leading "the" are ignored
(`scripts/common.py: norm`). Only if that fails, three fallback rules try another spelling. A rule only ever matches
an answer that is already on that prompt's sheet, and the `rule` column says which one fired:

| Rule | Example |
|---|---|
| `title` | "King Tupou VI of Tonga" → "Tupou VI"; "Hans-Adam II, Prince of Liechtenstein" → "Hans-Adam II" |
| `category word` | drop or add the prompt's last word: "Stop sign" → "Stop" (road sign), "Solar" → "Solar energy" |
| `first name` | "Chandler Bing" → "Chandler" (prompts about characters only) |

These were chosen on the dev pilot: every rule-based match there was checked by hand, and all were correct. Made-up
answers still score 0%. There is **no alias or typo handling** beyond this: "Türkiye" fails where the sheet only
lists "Turkey", and so do real answers the sheet is missing (e.g. "Mezzaluna" for kitchen utensils).

**From Python:**

```python
import sys; sys.path.insert(0, "scripts")
from score import Scorer
s = Scorer("v2")
s.score("2026-07-16_r2", "Kenya")   # -> (True, 'plankton', 10, 'Kenya', 'exact')
```

**Pipeline check:** `python scripts/example_baselines.py` writes `results/example_baselines.csv` with three
model-free "methods". These read the sheet, so they're sanity checks, not real baselines:

| split | method | valid% | mean |
|---|---|---|---|
| dev | made_up | 0.0 | 0.0 |
| dev | plankton | 99.8 | 10.0 |
| dev | random sheet answer | 100.0 | 62.7 |
| test | random sheet answer | 100.0 | 75.9 |

## Baseline: Claude Opus 5.5 (`scripts/run_opus.py`)

Asks Opus 5.5 each prompt N times (no tools, so no web access) and writes a results file `score.py` can read.

```bash
pip install anthropic                                         # once
# set ANTHROPIC_API_KEY in your terminal first; never put the key in a file in this repo
python scripts/run_opus.py --method direct --limit 50 --dry-run   # preview prompts, no API calls
python scripts/run_opus.py --method direct --limit 50             # pilot: 50 dev prompts x 10 runs
python scripts/run_opus.py --method uncommon --limit 50           # same 50 prompts, "uncommon answer" instruction
python scripts/score.py results/opus_direct_dev_n50s0.csv
```

- **Methods:** `direct` (the prompt as-is) and `uncommon` (adds "give an uncommon answer that is still correct").
  The same `--limit`/`--seed` picks the same prompts, so methods are compared on identical prompts.
- **Settings:** effort `low` (one-word answers) and 10 runs per prompt. Opus 5.5 doesn't accept temperature/top-p,
  so decoding sweeps need another model.
- **Failures:** refusals and cut-off replies are the model's behavior, so they're saved with an empty answer (scores 0)
  and the reason in the `error` column. They are *not* re-run on a fallback model, so every answer really comes from
  Opus. **API errors** (rate limit, network, server) say nothing about the model, so they are *not* saved. The script
  tells you how many there were, and re-running the same command retries just those.
- **Resuming:** re-running the same command skips rows already saved, so nothing is paid for twice.
- **File names** record the setup: `opus_<method>_<split>[_<effort>][_n<limit>s<seed>].csv`. The effort only appears
  when it isn't `low`, so different effort levels never share a file.
- **Cost:** printed as it runs. Roughly $3 per 500 calls (estimate; thinking length varies).
- **Default split is dev.** `--split test` prints a warning: run test once, with settings frozen on dev.

## Other scripts

- `scripts/build_benchmark.py --version v3 --cutoff-date YYYY-MM-DD`: rebuild prompt table and split (from the newest snapshot by default). It never overwrites an existing version.
- `scripts/play.py`: play Krillion in the terminal against the data (`"Answer"` reveals a random answer per tier).
- `scripts/random_answers.py`: look up a prompt and see random answers per tier.

## Data source and caveats

- **Source:** [Microhx/krillion-answers](https://github.com/Microhx/krillion-answers), an unofficial third-party dataset
  derived from Krillion's public reveal data. Its code is MIT. **The game content (prompts, answers, tiers) belongs to
  Krillion's creator**, and we use it for non-commercial research only. `data/raw/` is git-ignored, and
  `data/raw/DATA-NOTICE.md` must stay with any copy.
- **Sheets are captured once, around each dive's release.** Krillion keeps adding answers afterwards (per krillion.wiki), so a few
  correct answers will score 0.
- **No aliases** (see Matching). 2026-07-30 round 3 is missing from the source.
- **Near-duplicate grouping is text-only.** Reworded repeats of the same question aren't caught yet.

## Part 3: VS and verification

See [Part 3 implementation and experiment instructions](part3/README.md) for matched-candidate VS, Wikidata and self-check methods. The implementation has offline tests; real Part 3 performance results are not yet available.
