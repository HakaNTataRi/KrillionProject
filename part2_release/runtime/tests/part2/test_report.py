"""Isolated fixtures for the Part B scorer/report bridge; no model execution."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from part2 import report


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def write_rows(path, values):
    path.write_text("".join(json.dumps(v, sort_keys=True) + "\n" for v in values), encoding="utf-8")


class FixtureScorer:
    def __init__(self):
        self.split = {"p0": "dev", "p1": "dev", "test0": "test"}
        self.calls = []

    def score(self, pid, answer):
        self.calls.append((pid, answer))
        if answer == "Alpha":
            return True, "deepcut", 85, "Alpha", "exact"
        if answer == "King Alpha":
            return True, "deepcut", 85, "Alpha", "title"
        return False, "", 0, "", ""


class Part2ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "scripts").mkdir()
        (self.root / "scripts/score.py").write_text("# isolated test scorer fixture\n")
        (self.root / "scripts/common.py").write_text("# isolated normalizer fixture\n")
        self.runs = self.root / "runs"
        self.run = self.runs / "dev"
        self.run.mkdir(parents=True)
        self.scorer = FixtureScorer()
        self.bundle = {"fingerprint": "fixture-fingerprint", "manifest": {"snapshot": "fixture.csv.gz", "snapshot_sha256": "fixture-only"}}
        patches = [patch.object(report, "_benchmark", return_value=self.bundle), patch.object(report, "_scorer", return_value=self.scorer)]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.make_run()

    def make_run(self, complete=True):
        calls = [{"call_id": "c0", "model_id": "fixture", "status": "ok", "is_mock": True, "attempt_count": 1,
                  "input_tokens": 10, "output_tokens": 2, "latency_seconds": None},
                 {"call_id": "c1", "model_id": "fixture", "status": "error", "is_mock": True, "attempt_count": 1,
                  "input_tokens": None, "output_tokens": None, "latency_seconds": None}]
        outcomes = []
        for method in ["direct", "decoding_temperature_1"]:
            for i in range(2):
                outcomes.append({"outcome_id": method + str(i), "prompt_id": "p" + str(i), "model": "fixture",
                                 "method": method, "run": "0", "answer": "King Alpha" if i == 0 else "",
                                 "raw": "King Alpha" if i == 0 else "", "call_id": "c" + str(i),
                                 "config_id": "temperature_1", "split": "dev", "group_id": "g" + str(i),
                                 "status": "ok" if i == 0 else "error", "failure_reason": "" if i == 0 else "runtime_error"})
        plan = {"plan_id": "test-plan", "stage": "dev", "pilot": True,
                "models": [{"id": "fixture", "backend": "mock"}], "dataset": {"fingerprint": "fixture-fingerprint"},
                "calls": [{"call_id": c["call_id"]} for c in calls],
                "expected_outcomes": [{k: r[k] for k in ["outcome_id", "prompt_id", "model", "method", "run", "call_id", "config_id", "split", "group_id"]} for r in outcomes],
                "unsupported_settings": [{"model": "fixture_api", "method": "decoding_min_p_0.1", "config_id": "min_p_0.1", "reason": "unsupported"}]}
        manifest = {"plan_id": "test-plan", "created_at": "2026-11-29T10:00:00+00:00", "execution_status": "complete" if complete else "incomplete", "hashes": {}}
        write_json(self.run / "plan.json", plan)
        write_json(self.run / "manifest.json", manifest)
        report._write_csv(self.run / "results.csv", outcomes)
        write_rows(self.run / "calls.jsonl", calls)
        starts = [{"attempt_id": "a" + str(i), "call_id": "c" + str(i)} for i in range(2)]
        write_rows(self.run / "attempts.jsonl", starts)
        write_rows(self.run / "attempt_results.jsonl", [{**r, "status": "ok" if i == 0 else "error"} for i, r in enumerate(starts)])
        self.hashes()

    def hashes(self):
        manifest = report._json(self.run / "manifest.json")
        manifest["hashes"] = {name: report._sha(self.run / name) for name in ["results.csv", "calls.jsonl", "attempts.jsonl", "attempt_results.jsonl"]}
        write_json(self.run / "manifest.json", manifest)

    def test_exact_scorer_used_and_failures_remain_in_denominator(self):
        result = report.evaluate_run(self.run, self.root)
        self.assertEqual(len(self.scorer.calls), 4)
        self.assertEqual(len(result["summary"]), 2)
        for row in result["summary"]:
            self.assertEqual(row["n"], 2)
            self.assertEqual(row["valid_percent"], 50)
            self.assertEqual(row["mean_score"], 42.5)
            self.assertEqual(row["mean_valid_points"], 85)
            self.assertEqual(row["by_rule"], 1)
            self.assertEqual(row["failed_or_unsupported_outcomes"], 1)
        scored, _ = report._csv(result["scored_csv"])
        self.assertEqual(scored[0]["matched"], "Alpha")
        self.assertEqual(scored[0]["rule"], "title")
        self.assertEqual(scored[1]["points"], "0")

    def test_shared_reference_call_is_not_double_charged(self):
        result = report.evaluate_run(self.run, self.root)
        usage = result["counts"]["actual_usage"]
        self.assertEqual(result["counts"]["scored_outcomes"], 4)
        self.assertEqual(usage["unique_logical_calls"], 2)
        self.assertEqual(usage["attempts_total"], 2)
        self.assertEqual(usage["input_tokens_known_sum"], 10)
        self.assertEqual(usage["input_tokens_unknown_calls"], 1)
        self.assertIsNone(usage["input_tokens_total"])

    def test_missing_planned_row_is_rejected(self):
        values, fields = report._csv(self.run / "results.csv")
        report._write_csv(self.run / "results.csv", values[:-1], fields)
        self.hashes()
        with self.assertRaisesRegex(ValueError, "planned denominator"):
            report.evaluate_run(self.run, self.root)

    def test_tampered_csv_hash_is_rejected(self):
        with (self.run / "results.csv").open("a") as target:
            target.write("\n")
        with self.assertRaisesRegex(ValueError, "Changed or unhashed"):
            report.evaluate_run(self.run, self.root)

    def test_changed_benchmark_is_rejected_before_scoring(self):
        self.bundle["fingerprint"] = "different"
        with self.assertRaisesRegex(ValueError, "different benchmark"):
            report.evaluate_run(self.run, self.root)
        self.assertEqual(self.scorer.calls, [])

    def test_failed_row_must_not_export_nonempty_answer(self):
        values, fields = report._csv(self.run / "results.csv")
        values[1]["answer"] = "Alpha"
        report._write_csv(self.run / "results.csv", values, fields)
        self.hashes()
        with self.assertRaisesRegex(ValueError, "empty answer"):
            report.evaluate_run(self.run, self.root)

    def test_successful_transport_failures_are_counted_and_score_zero(self):
        for reason in ["truncated", "refusal", "empty_answer"]:
            with self.subTest(reason=reason):
                self.make_run()
                values, fields = report._csv(self.run / "results.csv")
                for row in values:
                    if row["call_id"] == "c0":
                        row.update(answer="", status="ok", failure_reason=reason)
                report._write_csv(self.run / "results.csv", values, fields)
                self.hashes()
                result = report.evaluate_run(self.run, self.root)
                self.assertEqual(result["counts"]["failed_or_unsupported_outcomes"], 4)
                self.assertEqual(result["counts"]["valid_outcomes"], 0)
                for row in result["summary"]:
                    self.assertEqual(row["failed_or_unsupported_outcomes"], 2)
                    self.assertEqual(row["mean_score"], 0)

    def test_incomplete_runs_have_status_only(self):
        self.make_run(complete=False)
        result = report.build_report(self.runs, self.root)
        self.assertEqual(result["counts"]["scored_outcomes"], 0)
        actual = report._json(self.runs / "report/actual_status.json")
        self.assertFalse(actual["real_results_available"])
        self.assertFalse(actual["final_execution_complete"])
        self.assertFalse((self.run / "results_scored.csv").exists())

    def test_fixture_pilot_and_unsupported_scope_are_explicit(self):
        result = report.build_report(self.runs, self.root)
        actual = report._json(result["status_path"])
        self.assertTrue(actual["fixture"])
        self.assertTrue(actual["pilot_only"])
        self.assertFalse(actual["test_available"])
        self.assertFalse(actual["teammate_C_verifiers_completed"])
        self.assertEqual(len(actual["unsupported_settings"]), 1)
        text = Path(result["english_report"]).read_text()
        self.assertIn("SOFTWARE FIXTURE", text)
        self.assertIn("empty normalized key", text)

    def test_api_reference_preserves_ten_vs_one_repeat_distinction(self):
        results = self.root / "results"
        results.mkdir()
        self.scorer.split = {f"p{i}": "dev" for i in range(50)}
        original = [{"prompt_id": f"p{i}", "model": "provided-api-label", "method": "direct", "run": str(rep), "answer": "Alpha"}
                    for i in range(50) for rep in range(10)]
        source = results / "opus_direct_dev_n50s0.csv"
        report._write_csv(source, original)
        before = source.read_bytes()
        local = [{"prompt_id": f"p{i}", "model": "fixture-local", "method": "direct", "run": "0", "answer": "Alpha", "split": "dev", "valid": True, "points": 85}
                 for i in range(50)]
        compared = report._a_comparison(self.root, [("pilot", local)], self.scorer)
        self.assertEqual(len(compared), 1)
        self.assertEqual(compared[0]["provided_A_runs_per_prompt"], "10")
        self.assertEqual(compared[0]["local_runs_per_prompt"], "1")
        self.assertFalse(compared[0]["equal_repeat_counts"])
        self.assertIn("not independently verified", compared[0]["provenance_limit"])
        self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
