# Runtime source and reproducibility

This directory is a standalone source root for Part 2. It is nested to avoid replacing A's root-level scripts, benchmark files, or results in the team repository. Source hashes and copies are traced in [provenance.json](../provenance.json). The original inference code is unchanged; the supplemental `reference_runtime.json` only has its machine-local model-cache path redacted. No model, API, or native MLX run was performed while preparing this GitHub package.

## Read and validate existing results first

The completed results live outside this runtime in `../evidence/`. Viewing them does not require an environment or model. From the repository root:

```bash
python3 part2_release/tools/verify_release.py
python3 part2_release/handoff/backend_contract_check.py
```

To inspect a development plan without inference:

```bash
cd part2_release/runtime
python3 scripts/run_part2.py audit --version v2 --prompts-only
python3 scripts/run_part2.py plan --stage dev --models configs/part2/model_mac.json --protocol configs/part2/protocol_full.json --out results/part2/plan_review
```

The plan is written to a local ignored results directory. Planning does not execute any calls.

## Recorded environment

The experiments used native Apple-silicon macOS, the MLX GPU backend, `Qwen/Qwen3-8B-MLX-4bit` at revision `383413e909f3bc5303ce195ebbdf0339c5a1a2a3`, four-bit quantization with group size 128, and thinking disabled. The observed generation libraries were MLX 0.32.5, mlx-lm 0.32.2, huggingface-hub 1.33.0, and transformers 5.24.1. See [runtime metadata](../handoff/runtime_observed.json).

`requirements-observed-mac.txt` records those four versions. It is not a full transitive lockfile or a promise that future installations will be bitwise identical. The original `requirements-part2-mac.txt` and launchers are retained as source. Other backend adapters are reusable code, not additional models evaluated in the reported Mac experiments.

## Pinned raw snapshot for scoring or a new run

Only processed benchmark metadata is committed. The raw answer snapshot is deliberately excluded. From this runtime directory, the existing preparation command downloads and verifies the exact pinned source snapshot:

```bash
python3 scripts/run_part2.py prepare-data
python3 scripts/run_part2.py audit --version v2
```

Expected snapshot SHA-256: `1c6149c69405b9d27c37c1e51078305e0819722179a60dd406ff8084fb0f4e1f`. This is a data download, not a model call. Do not substitute a newly updated answer snapshot when comparing these scores. Preserve `data/raw/DATA-NOTICE.md` with any local copy.

For C's final answers, use `part2.benchmark.get_scorer(RUNTIME, version="v2")` or the bundled `scripts/score.py`. The scorer contains the documented empty-normalized-key guard. Keep grading separate from candidate generation and selection; the answer sheet is not verifier input.

## New inference is an explicit separate experiment

The source retains `run_part2_mac.command` and the main runner's `dev`, `freeze`, and `test` commands for reproducibility. Running the launcher without flags executes a complete experiment, including test after freeze. **It is unnecessary for reviewing or uploading this release.** The current evidence must not be overwritten or presented as newly generated.

For a deliberately requested new development smoke run on the original Mac, after preparing a compatible environment and data:

```bash
bash run_part2_mac.command --pilot --limit 2 --runs 1
```

That command does perform real inference. Preserve its separate output and do not label it as the original archived experiment.

The separate `part2_dev_supplement/` runner only supports development exploration. It expects `.venv-part2/bin/python` in this runtime directory and the exact original model already in the local cache. It also needs its own copy of the pinned raw snapshot. Once this runtime's verified snapshot exists, copy only that exact file:

```bash
cp data/raw/krillion-answers_20261128T084012Z_008cde3.csv.gz part2_dev_supplement/data/raw/
bash part2_dev_supplement/run_supplement_mac.command --plan-only
```

The plan-only command sends no requests. A subsequent `--smoke` or unflagged supplement command would run new generations. The portable source tree has a new local path and redacted reference-path metadata, so it cannot resume an old supplemental run by copying old identity files. Keep its new output separate.

## Integration entry points

- `part2.backends.load_models()` and `build_backend()` provide the configured model adapter.
- `backend.generate(messages, decoding, seed)` returns raw output, usage, completion status, runtime metadata, and effective parameters.
- `part2.benchmark.direct_messages()` and `clean_answer()` preserve A's single-answer protocol.
- Building an MLX backend loads weights and may download them. The handoff checker deliberately avoids backend construction.

Read [PART3_HANDOFF.md](../PART3_HANDOFF.md) before using a candidate-generation method. Single-answer result CSVs and single-answer cleaning are not a VS implementation.
