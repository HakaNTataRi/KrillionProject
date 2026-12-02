"""Offline integration fixtures, never empirical model results.

Every generated artifact lives in a TemporaryDirectory. A GGUF configuration is
used only to exercise the real freeze boundary with an injected fake backend;
no weights, network, real project data, or project result directories are used.
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import types
import unittest
from unittest.mock import patch

from part2 import benchmark, report, runner
from part2.backends import AnthropicBackend

PROJECT = Path(__file__).resolve().parents[2]


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OfflineBackend:
    """Deliberately synthetic responses chosen to exercise A's scoring rules."""

    def __init__(self, cfg, observations):
        self.cfg = cfg
        self.observations = observations

    def describe(self):
        return {"backend": "gguf", "model": self.cfg["model"],
                "model_sha256": self.cfg["model_sha256"], "fixture_only": True}

    def generate(self, messages, decoding, seed):
        self.observations.append((messages, dict(decoding), seed))
        user = messages[-1]["content"]
        uncommon = "Give an uncommon answer" in user
        if "Africa" in user:
            raw = 'Final Answer: "Gabon."' if uncommon or decoding["temperature"] == .7 else "Kenya"
            stop = "stop"
        else:
            # The raw sheet contains empty-normalized answers with positive
            # scores. Neither punctuation nor a truncated valid answer may win.
            raw = "Stop" if uncommon else ("Stop sign" if decoding["temperature"] == .7 else "!!!")
            stop = "length" if uncommon else "stop"
        return {"raw_text": raw, "finish_reason": stop, "input_tokens": 11,
                "output_tokens": 3, "effective_params": dict(decoding),
                "backend_metadata": {"fixture_only": True}}


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="part2-offline-fixture-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        # Reuse raw-A fixture construction, but do not mock any benchmark or
        # scorer function. Copy the exact source files needed by provenance.
        helper = load_script("part2_e2e_fixture_helper", PROJECT / "tests/part2/test_benchmark.py")
        helper.make_fixture(self.root)
        for relative in runner.source_hashes(PROJECT):
            destination = self.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PROJECT / relative, destination)
        (self.root / "FIXTURE_ONLY.txt").write_text("Synthetic offline software test; not model evidence.\n")
        self.models = self.root / "models.json"
        self.protocol = self.root / "protocol.json"
        self.model = {"id": "offline_fixture", "backend": "gguf", "model": "not-a-real-model",
                      "model_sha256": "f" * 64}
        runner.write(self.models, {"models": [self.model]})
        reference = {"temperature": 1., "top_p": 1., "min_p": 0., "do_sample": True,
                     "top_k": 0, "repetition_penalty": 1., "max_new_tokens": 64,
                     "config_id": "temperature_1", "family": "temperature"}
        runner.write(self.protocol, {"benchmark_version": "v2", "repeats": 1, "max_tokens": 64,
                     "reference": reference, "decoding_grid": [
                         {**reference, "temperature": .7, "config_id": "temperature_0.7"}, reference]})
        self.out = self.root / "isolated_runs"
        self.observations = []
        self.cli = load_script("part2_e2e_cli", PROJECT / "scripts/run_part2.py")
        self.cli.ROOT = self.root
        self.launcher = load_script("part2_e2e_launcher", PROJECT / "scripts/run_part2_mac.py")

    def factory(self, cfg):
        return OfflineBackend(cfg, self.observations)

    def make_plan(self, stage="dev", **kwargs):
        return runner.plan(self.root, self.models, self.protocol, stage=stage,
                           frozen_path=self.out / "frozen_protocol.json" if stage == "test" else None,
                           **kwargs)

    def cli_all(self, *extra, factory=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(runner, "build_backend", side_effect=factory or self.factory), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = self.cli.main(["all", "--models", str(self.models), "--protocol", str(self.protocol),
                                  "--out", str(self.out), *extra])
        self.assertEqual(code, 0, stderr.getvalue())
        # A's unchanged scorer can emit file-handle ResourceWarnings; these are
        # not CLI failures and this integration test must not alter A's source.
        self.assertNotIn("ERROR:", stderr.getvalue())
        return stdout.getvalue()

    def test_real_runner_scorer_freeze_test_report_and_launcher_contract(self):
        dev = self.make_plan()
        self.assertEqual(len(dev["expected_outcomes"]), 4)
        self.assertEqual(dev["budget"]["generation_call_upper_bound"], 3)
        for call in dev["calls"]:
            self.assertNotIn("Gabon", json.dumps(call["messages"]))
            self.assertNotIn("krillion", json.dumps(call["messages"]))
        runner.run(dev, self.out / "dev", backend_factory=self.factory, progress=None)
        with self.assertRaises(FileNotFoundError):
            runner.freeze(self.out / "dev", self.root, self.models, self.protocol, self.out / "frozen_protocol.json")
        evaluation = report.evaluate_run(self.out / "dev", self.root)
        dev_rows = runner.csv_rows(evaluation["scored_csv"])
        self.assertEqual({r["method"]: int(r["points"]) for r in dev_rows},
                         {"decoding_temperature_0.7": 100, "decoding_temperature_1": 10,
                          "direct": 10, "uncommon": 100})
        self.assertEqual(evaluation["counts"]["actual_usage"]["attempts_total"], 3)
        frozen = runner.freeze(self.out / "dev", self.root, self.models, self.protocol,
                               self.out / "frozen_protocol.json")
        self.assertEqual(frozen["selected"]["offline_fixture"]["decoding"]["config_id"], "temperature_0.7")
        self.assertEqual(frozen["dev_evidence"]["evaluation_sha256"], runner.sha(evaluation["evaluation_json"]))
        self.assertEqual(frozen["dev_evidence"]["scored_sha256"], runner.sha(evaluation["scored_csv"]))
        test = self.make_plan("test")
        self.assertEqual({p["prompt_id"] for p in dev["prompts"]} &
                         {p["prompt_id"] for p in test["prompts"]}, set())
        runner.run(test, self.out / "test", backend_factory=self.factory, progress=None)
        self.assertEqual(len(self.observations), 6)
        scored = report.evaluate_run(self.out / "test", self.root)
        test_rows = {r["method"]: r for r in runner.csv_rows(scored["scored_csv"])}
        self.assertEqual(test_rows["decoding_temperature_0.7"]["rule"], "category word")
        self.assertEqual(test_rows["decoding_temperature_0.7"]["points"], "10")
        self.assertEqual(test_rows["direct"]["answer"], "!!!")
        self.assertEqual(test_rows["direct"]["points"], "0")
        self.assertEqual(test_rows["uncommon"]["answer"], "")
        self.assertEqual(test_rows["uncommon"]["failure_reason"], "truncated")
        self.assertEqual(test_rows["uncommon"]["points"], "0")
        self.assertEqual(scored["counts"]["failed_or_unsupported_outcomes"], 1)
        self.assertTrue(set(runner.RESULT_FIELDS).issubset(test_rows["direct"]))
        scorer = benchmark.get_scorer(self.root)
        self.assertIn("", scorer.sheet["2026-07-17_r1"])
        self.assertEqual(scorer.score("2026-07-17_r1", ""), (False, "", 0, "", ""))
        report.build_report(self.out, self.root)
        # This validates the interface only: the temp fixture uses a GGUF label
        # to cross the freeze guard and is never exported as empirical evidence.
        status = self.launcher.assert_report(self.out, pilot=False)
        self.assertTrue(status["both_stages_complete"])
        self.assertFalse(status["teammate_C_verifiers_completed"])
        self.assertEqual(status["counts"]["scored_outcomes"], 7)
        self.assertTrue(next(s for s in status["stages"] if s["stage"] == "test")["frozen_choice"]["before_test"])
        replay = runner.run(test, self.out / "test", backend_factory=lambda _: self.fail("completed test rerolled"), progress=None)
        self.assertTrue(replay["reused"])
        with self.assertRaisesRegex(ValueError, "already registered"):
            runner.run(test, self.out / "other_test", backend_factory=self.factory, progress=None)
        self.assertFalse((self.out / "other_test/.run.lock").exists())
        self.assertFalse((self.out / ".part2_execution.lock").exists())

    def test_cli_all_limit_stays_pilot_and_passes_only_pilot_status(self):
        self.cli_all("--limit", "1")
        self.assertEqual(len(self.observations), 3)
        self.assertFalse((self.out / "frozen_protocol.json").exists())
        self.assertFalse((self.out / "test").exists())
        self.launcher.assert_stage_complete(self.out, "dev")
        status = self.launcher.assert_report(self.out, pilot=True)
        self.assertTrue(status["pilot_only"])
        self.assertFalse(status["test_available"])
        with self.assertRaisesRegex(ValueError, "full dev/test"):
            self.launcher.assert_report(self.out, pilot=False)

    def test_real_anthropic_adapter_baseline_only_cli_flow_without_network(self):
        model = {"id": "offline_fixture", "backend": "anthropic", "model": "offline-api-fixture",
                 "effort": "low", "max_new_tokens": 4000}
        runner.write(self.models, {"models": [model]})
        requests = []

        def create(**payload):
            requests.append(payload)
            self.assertTrue({"temperature", "top_p", "min_p", "seed"}.isdisjoint(payload))
            prompt = payload["messages"][-1]["content"]
            answer = ("Gabon" if "uncommon" in prompt else "Kenya") if "Africa" in prompt else "Stop sign"
            return types.SimpleNamespace(model=model["model"], stop_reason="end_turn",
                content=[types.SimpleNamespace(type="text", text=answer)],
                usage=types.SimpleNamespace(input_tokens=11, output_tokens=3))

        def factory(cfg):
            backend = AnthropicBackend(cfg)
            backend._client = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))
            backend._sdk = types.SimpleNamespace(APIConnectionError=ConnectionError, APITimeoutError=TimeoutError)
            backend.preflight = lambda: {}  # No credentials, SDK, or external call.
            return backend

        self.cli_all("--max-api-calls", "4", factory=factory)
        self.assertEqual(len(requests), 4)
        frozen = runner.read(self.out / "frozen_protocol.json")
        self.assertIsNone(frozen["selected"]["offline_fixture"]["decoding"])
        self.assertEqual(frozen["selected"]["offline_fixture"]["api_returned_model"], model["model"])
        for stage in ("dev", "test"):
            rows = runner.csv_rows(self.out / stage / "results_scored.csv")
            self.assertEqual({r["method"] for r in rows}, {"direct", "uncommon"})
            self.assertTrue(all(r["stop_reason"] == "end_turn" and r["valid"] == "True" for r in rows))
        dev_calls = runner.rows(self.out / "dev/calls.jsonl")
        self.assertEqual(sum(c["status"] == "unsupported" for c in dev_calls), 2)
        self.assertTrue(all(c["attempt_count"] == 0 for c in dev_calls if c["status"] == "unsupported"))
        status = self.launcher.assert_report(self.out, pilot=False)
        self.assertEqual(len(status["unsupported_settings"]), 2)
        self.assertEqual(status["counts"]["scored_outcomes"], 4)


if __name__ == "__main__":
    unittest.main()
