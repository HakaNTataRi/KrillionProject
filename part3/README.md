# Part 3: verbalized sampling and verification

Jason Park's Part C implementation uses the supplied Part 2 backend and unchanged benchmark v2. It adds candidate generation, strict parsing, lowest-probability selection, Wikidata filtering, self-check filtering, auditable calls, and scorer-compatible exports. **Real Part 3 model experiments have not been run. No performance improvement is claimed.**

## Policy v1

One generation requests five distinct answers and their model-verbalized probabilities. These are estimates, not measured token likelihoods, calibrated confidence, or Krillion rarity. Exactly five JSON entries must be present; invalid probabilities, extra schema fields, malformed or truncated replies fail the whole pool. Casefolded NFKC/whitespace duplicates retain their first occurrence and original ID. Probabilities are not renormalized. Ties retain generation order.

Three methods consume the identical parsed pool:

| Export method | Rule |
| --- | --- |
| `part3-v1_vs` | Lowest verbalized probability |
| `part3-v1_vs_kb` | Lowest probability among candidates matching cached labels/aliases |
| `part3-v1_vs_self` | Lowest probability among candidates explicitly accepted by the same model |

The self-check receives the prompt, candidate IDs and texts, without probabilities, gold answers or scores. It must return every ID exactly once with a boolean or null. Missing/malformed judgments fail the self-check branch. Unknown or rejected candidates cannot survive. No survivor produces an empty answer (zero under the frozen scorer); there is no hidden unverified fallback.

The initial KB rule covers only the exact prompt **Name a country in Africa**. It queries country instances/subclasses with continent Africa, preserving entity IDs and English labels/aliases. This is a pilot mapping, not coverage of all 951 prompts. Other prompts abstain in the KB branch. Report coverage and matched supported subsets; do not interpret whole-benchmark KB abstentions as factual errors. Entity existence alone is never sufficient. Extend mappings only on dev after auditing whether each relation actually implies its prompt. For example, a generic pasta entity set does not establish pasta *shapes* and is deliberately excluded.

Wikidata schema reference: [official SPARQL examples](https://www.wikidata.org/wiki/Wikidata:SPARQL_query_service/queries/examples). KB absence means unknown, not false. Ambiguous aliases and incomplete/historical facts remain limitations. Retrieval stores the query, timestamp, response hash, raw response and accepted entities; the freeze embeds the sets. These are independent external verifier sets, never the benchmark answer sheet.

## Offline checks (Python 3.11+; standard library)

Run from the repository root:

```sh
python3 -m unittest discover -s part3/tests -v
python3 part2_release/handoff/backend_contract_check.py
python3 -m part3.run --help
```

Tests inject a fake backend and do not produce scientific results. The supplied Part 2 checker still says Part 3 was not run because its original report is preserved.

## Real development experiment

Use the native Apple-silicon Python environment and MLX installation described in `part2_release/runtime/README.md`. The pinned model requires downloading weights if absent. The API adapter can instead be selected with `--models` and `--model-id`; this is a different model condition and may incur charges.

```sh
mkdir -p part3/artifacts
python3 -m part3.run cache-kb --cache part3/artifacts/kb
python3 -m part3.run freeze --cache part3/artifacts/kb --output part3/artifacts/dev-freeze.json
python3 -m part3.run run --freeze part3/artifacts/dev-freeze.json --output part3/artifacts/dev-pilot --limit 10
```

`cache-kb` makes real network requests. Freeze and help do not load the model or call an API. Missing caches are explicitly unsupported; populate them before freezing for a meaningful KB comparison. `run` loads the model and performs real inference. Each pool costs one generation plus one self-check if parsing succeeds; each call has a 512-token output cap, two repeats per prompt, and at most two attempts for retryable transport failures. Refusals, truncations and parse failures are not resampled. Seeds are stable hashes of prompt ID, repeat and seed 571; adapters record whether seeds are actually applied.

Outputs are `answers.csv`, `candidates.jsonl`, `calls.jsonl`, `runtime.json`, `freeze.json`, and `summary.json`. Every generation/judgment attempt, input, raw response, timing, parameters and available tokens are logged. The three methods share generation calls: never sum their per-method budgets. Unknown usage/cost remains null. External lookup cost is the cached query retrieval; selection makes no model calls. New output directories are mandatory; interrupted runs retain evidence but are not automatically resumed.

Scoring is a separate operation after selection, requiring the exact snapshot:

```sh
(cd part2_release/runtime && python3 scripts/prepare_part2_snapshot.py)
python3 -m part3.run score part3/artifacts/dev-pilot
```

This produces `answers_scored.csv` and `metrics.json`: answer-sheet validity, all-outcome mean points (including zero failures), and mean points among valid answers. Compare matching prompt IDs/repeats against `part2_release/handoff/baseline_dev.csv` after scoring it with the same scorer. Part 2 uses different output budgets/seeds; this is not an equal-cost comparison. Keep API pilot results separate from local Qwen results.

## Freeze and test discipline

Freeze hashes the method source, shared adapter source, configuration, model revision, benchmark and cached KB evidence. Source edits invalidate an existing freeze. After reviewing dev evidence, create a final freeze with `--dev-evidence` pointing to the dev freeze, call ledger and metrics files. Only such a freeze permits `--split test`. The evidence hashes provide provenance, not an automated judgment that a design is scientifically justified. Keep all choices on dev. The shared test set was already exposed during Part 2; disclose that limitation. An independent confirmation needs fresh data.

## Current delivery status

Implemented and verified offline: parser, stable selection, KB queries/cache loader, self-check contract, model adapter integration, shared candidate comparisons, failure/attempt ledger, budget summary, freeze guard, scoring integration and unit/integration tests.

Not executed: Wikidata retrieval, real candidate/self-check inference, scored Part 3 dev/test experiments, or a scientific results table. Model weights and the pinned raw grading snapshot are not bundled in the supplied archives. The initial KB mapping is intentionally limited. Complete those experiments before presenting Part 3 as an evaluated research result. Self-check is a selection method here, not teammate A's proposed supplementary factual grading metric.

### Handoff integrity note

The supplied release's `verify_release.py --strict-files` fails because its checksum list references `.gitignore` inside `part2_release/`, which is absent from the supplied ZIP. This is an existing packaging issue, not a Part 3 change. Every supplied Part 2 release file was compared byte-for-byte against the ZIP and preserved. Do not claim the original strict release checker passed.
