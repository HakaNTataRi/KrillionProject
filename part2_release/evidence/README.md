# Recorded evidence

These files come from the completed Mac experiments. Preparing this release made no model calls.

| Study and split | Scored CSV | Public call log | Outcomes | Unique calls |
| --- | --- | --- | ---: | ---: |
| Main development | [results_scored.csv](main/dev/results_scored.csv) | [calls.public.jsonl.gz](main/dev/calls.public.jsonl.gz) | 10,450 | 9,500 |
| Main test | [results_scored.csv](main/test/results_scored.csv) | [calls.public.jsonl.gz](main/test/calls.public.jsonl.gz) | 2,856 | 2,856 |
| Exploratory supplement development | [results_scored.csv](supplement/dev/results_scored.csv) | [calls.public.jsonl.gz](supplement/dev/calls.public.jsonl.gz) | 19,000 | 19,000 |

The CSVs are byte-identical to the archived `results_scored.csv` members. They contain the original final answers, raw text, seeds, call/outcome IDs, failures, and grades. The main development Direct and temperature-1.0 labels intentionally share 950 calls. Do not sum per-method call counts without deduplicating `call_id`.

The gzip call logs are derived public copies: machine-local `backend_metadata` is removed, and `record_sha256` is renamed to `source_record_sha256`. That value refers to the original full record, not to the edited public record. Each exported file has its own checksum in the release manifest. Use [runtime_observed.json](../handoff/runtime_observed.json) for model/runtime identity. All other call fields, including requested/effective decoding parameters and raw output, are preserved.

The main run includes one truncated development outcome and no failed test outcomes. The supplement includes 11 truncated outcomes, all from one prompt. Every failure remains in the denominator with zero points. A normally completed answer that does not match the sheet is distinct from a generation failure.

`handoff/frozen_baselines.json` is a read-only projection of the original freeze, not an executable replacement for `frozen_protocol.json`. Expanded plans and machine-local resume caches are intentionally absent. Re-running generation would be a new experiment, not a continuation of these archived results.

To check arithmetic and integrity from the repository root:

```bash
python3 part2_release/tools/verify_release.py
```

This reads stored scores and checks internal consistency. Re-grading requires the exact pinned answer snapshot and the bundled scorer; it should produce a separate comparison file rather than alter these evidence files.
