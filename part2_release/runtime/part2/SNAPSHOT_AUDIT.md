# Pinned benchmark integration audit

Part 2 uses teammate A's existing **benchmark v2**: 951 daily prompts, 475 dev and 476 test, with 950 normalized-text groups. The exact raw snapshot missing from the uploaded archive was recovered and verified. No replacement benchmark or newer snapshot was substituted.

## Source identity

- Source repository: [Microhx/krillion-answers](https://github.com/Microhx/krillion-answers).
- Full source commit: `008cde307aa13288f48dc7b55408807d6768f72f` (GitHub commit timestamp `2026-11-29T05:44:14Z`).
- Source manifest generation time: `2026-11-28T08:40:12.325Z`.
- [Exact raw source](https://raw.githubusercontent.com/Microhx/krillion-answers/008cde307aa13288f48dc7b55408807d6768f72f/data/krillion-answers.csv.gz).
- [Exact source manifest](https://raw.githubusercontent.com/Microhx/krillion-answers/008cde307aa13288f48dc7b55408807d6768f72f/data/manifest.json).
- [Exact data notice](https://raw.githubusercontent.com/Microhx/krillion-answers/008cde307aa13288f48dc7b55408807d6768f72f/DATA-NOTICE.md).
- Local snapshot: `data/raw/krillion-answers_20261128T084012Z_008cde3.csv.gz` (20,397,247 compressed bytes).
- Snapshot SHA256: `1c6149c69405b9d27c37c1e51078305e0819722179a60dd406ff8084fb0f4e1f`.
- Original manifest SHA256: `79f1d59b4f940756b8fd08272ed5bdca803a63c2126329c2d10d3673d84741a9`.
- Data notice SHA256: `3d3eb8117d40ee4ec1c215af619865fe0105be90d9fa454fe9db9c5b6060591d`.

The raw digest agrees with both A's `benchmark_v2.json` and the manifest at the full commit. The existing `data/raw/DATA-NOTICE.md` was byte-identical and preserved. The adjacent `.part2-provenance.json` records the pinned download URLs, hashes, byte counts, and retrieval times. The manifest companion records the full commit rather than only its seven-character prefix.

## Full data audit

The entire gzip was streamed and checked, including all 2,703,169 answer rows. Its columns are `mode, game_id, round, prompt, category, answer, tier, score`.

| Mode | Answer rows | Prompts | Games |
| --- | ---: | ---: | ---: |
| daily | 2,700,335 | 951 | 136 |
| geography | 301 | 7 | 1 |
| movies | 426 | 7 | 1 |
| sports | 360 | 7 | 1 |
| unlimited | 1,747 | 7 | 1 |

Only the daily mode enters A's benchmark. Its date range is July 16–November 28, 2026. Every daily prompt's text, category, date, round, answer count, and six tier counts agree with A's processed CSV. Tier scores are krillion=100, deepcut=85, rare=60, schooler=30, tooclever=15, and plankton=10. The split cutoff is September 22, 2026; A moves whole repeated-text groups to dev. No normalized-text group crosses dev and test. The machine-readable audit is `part2/audits/snapshot_validation.json`.

## Prompting and scoring compatibility

The adapter uses the exact system message, direct/uncommon templates, and output cleaner in `scripts/run_opus.py`. The model receives only the prompt text and template; answer counts, answer sheets, tier labels, dates, groups, and split metadata are never included. The Scorer is loaded from integrated `scripts/score.py`, with A's exact/fallback policy and tuple `(valid, tier, points, matched, rule)`.

One three-line correctness fix was made to the integrated scorer: after normalizing the response, an empty key immediately returns `(False, "", 0, "", "")`. The original source archive was not changed. The raw sheet contains exactly one non-ASCII answer whose existing ASCII normalizer produces the empty string, at prompt `2026-11-22_r2`. Without this guard, a failed/empty model response would incorrectly earn 85 points for that prompt. The guard also covers whitespace, punctuation-only replies, and any other reply that normalizes empty. A synthetic regression fixture tests this behavior; no held-out model generation or parameter selection is involved. See `part2/audits/empty_normalization_audit.json`.

No other normalization or fallback policy was changed. In particular, that non-ASCII-only accepted answer cannot be matched under the current ASCII normalization. A broader Unicode-aware change would be a separate scoring-policy revision and would require rescoring all models consistently. A's original results, if any, should be checked for empty responses to the affected prompt before numerical comparisons.

## Reproduction and pin checks

```sh
python scripts/prepare_part2_snapshot.py          # restores this exact commit if needed
python scripts/prepare_part2_snapshot.py --offline  # verifies existing bytes; never fetches
python -m unittest discover -s tests/part2 -p 'test_benchmark.py' -q
```

Do not use `scripts/update_snapshot.py` to repair a missing v2 snapshot: that A utility follows the upstream latest state. The Part 2 helper instead pins the full commit and refuses data with the wrong SHA256. It never silently overwrites a differing snapshot or companion. The adapter validates all processed prompt IDs, split memberships, counts, exact normalized grouping, cutoff policy, and the raw SHA in benchmark metadata. The fingerprint always includes the expected raw hash, even before download, and hashes the processed files plus `common.py`, `score.py`, and `run_opus.py`. `get_scorer()` additionally requires verified raw data and a matching SHA sidecar.

Frozen integration identity:

- Benchmark fingerprint: `a284e51f128ed7d9f71e5f3e47999416925b9c419ccdef36e714284992c41c14`.
- `part2/benchmark.py` SHA256: `3bac75aaf7e772b862bbe48839f133a3f39301880bb20d140e6bd384d61355f3`.
- Integrated `scripts/score.py` SHA256: `e56e83d50955f0cb83727daef63c3bf71e53a00b6388fcc108223494df202e47`.

## Limits of what is established

This is an unofficial third-party collection of public game answer reveals, not a certified complete oracle or a license to redistribute unrestricted game content. Retain `data/raw/DATA-NOTICE.md`; the original notice controls attribution and source limitations. Exact recovery establishes agreement with the selected source snapshot, not the correctness or completeness of every upstream answer. Valid answers absent from the sheet may receive zero; spelling collisions use A's existing higher-score rule. Grouping prevents exact normalized prompt overlap, but does not establish semantic independence or absence of answer-set overlap across the temporal split. The audit makes no claim about a model's training-data cutoff or whether the public answers were in its training data.
