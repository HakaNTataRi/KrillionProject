#!/usr/bin/env python3
"""Inspect the Part 2 backend contract without constructing a backend or generating.

Intended location: part2_release/handoff/backend_contract_check.py.
Only Python standard-library dependencies are needed for these checks.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys


EXPECTED_SNAPSHOT = "krillion-answers_20261128T084012Z_008cde3.csv.gz"
EXPECTED_SNAPSHOT_SHA256 = "1c6149c69405b9d27c37c1e51078305e0819722179a60dd406ff8084fb0f4e1f"
EXPECTED_FINGERPRINT = "a284e51f128ed7d9f71e5f3e47999416925b9c419ccdef36e714284992c41c14"
EXPECTED_REVISION = "383413e909f3bc5303ce195ebbdf0339c5a1a2a3"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime",
        help="Path to the bundled Part 2 runtime directory",
    )
    args = parser.parse_args(argv)
    runtime = args.runtime.resolve()
    if not (runtime / "part2/backends.py").is_file():
        parser.error(f"Part 2 runtime is missing at {runtime}")
    sys.path.insert(0, str(runtime))

    # Importing these definitions does not construct an adapter. In particular,
    # MLX optional libraries and weights are loaded only in MLXBackend.__init__.
    from part2.backends import load_models, unsupported_reason, validate_decoding
    from part2.benchmark import load_benchmark, direct_messages, clean_answer
    from krillion_part2.mlx_backend import MLXBackend

    model = load_models(runtime / "configs/part2/model_mac.json", ["open_mac"])[0]
    if model["backend"] != "mlx" or model["model"] != "Qwen/Qwen3-8B-MLX-4bit":
        raise ValueError("The bundled local model identity differs from the handoff contract.")
    if model.get("revision") != EXPECTED_REVISION:
        raise ValueError("The bundled local model revision differs from the handoff contract.")
    if model.get("chat_template_kwargs", {}).get("enable_thinking") is not False:
        raise ValueError("This handoff expects the recorded non-thinking condition.")

    decoding = {
        "config_id": "contract_only_direct",
        "family": "part3",
        "temperature": 1.0,
        "top_p": 1.0,
        "min_p": 0.0,
        "top_k": 0,
        "max_new_tokens": 64,
        "do_sample": True,
        "repetition_penalty": 1.0,
    }
    controls = validate_decoding(decoding)
    reason = unsupported_reason(model, decoding)
    if reason is not None:
        raise ValueError(reason)
    signature = inspect.signature(MLXBackend.generate)
    if list(signature.parameters) != ["self", "messages", "decoding", "seed"]:
        raise ValueError(f"Unexpected MLX generate signature: {signature}")

    # Loads only the benchmark's local metadata / inspected Python scorer source.
    # require_raw=False never restores or downloads a missing raw snapshot.
    benchmark = load_benchmark(runtime, version="v2", require_raw=False)
    counts = {s: sum(r["split"] == s for r in benchmark["prompts"]) for s in ("dev", "test")}
    if counts != {"dev": 475, "test": 476}:
        raise ValueError(f"Unexpected split sizes: {counts}")
    manifest = benchmark["manifest"]
    if manifest["snapshot"] != EXPECTED_SNAPSHOT or manifest["snapshot_sha256"] != EXPECTED_SNAPSHOT_SHA256:
        raise ValueError("The benchmark snapshot identity differs from the handoff contract.")
    if benchmark["fingerprint"] != EXPECTED_FINGERPRINT:
        raise ValueError("Benchmark / scorer fingerprint differs; reconcile versions before comparisons.")

    # Metadata-only example, not a model request and not experiment evidence.
    dev_row = next(row for row in benchmark["prompts"] if row["split"] == "dev")
    messages = direct_messages(dev_row["prompt"], root=runtime)
    if len(messages) != 2 or messages[1]["content"] != dev_row["prompt"]:
        raise ValueError("Unexpected team direct-message contract.")
    if clean_answer("Answer: Mexico.", root=runtime) != "Mexico":
        raise ValueError("Unexpected team single-answer cleaning contract.")

    print(json.dumps({
        "status": "backend_contract_checked_without_execution",
        "runtime": str(runtime),
        "model_id": model["id"],
        "model": model["model"],
        "revision": model["revision"],
        "generate_signature": str(signature),
        "validated_reference_controls": controls,
        "split_counts": counts,
        "benchmark_fingerprint": benchmark["fingerprint"],
        "backend_instantiated": False,
        "generation_calls": 0,
        "model_downloads": 0,
        "network_calls": 0,
        "part3_implemented_or_run": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ImportError, ValueError, OSError) as exc:
        print(f"CONTRACT CHECK FAILED: {exc}", file=sys.stderr)
        raise SystemExit(2)
