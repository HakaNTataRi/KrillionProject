"""Score Part B exports with teammate A's integrated benchmark-v2 scorer.

Only completed, hash-verified runs are scored. This module does not run models,
change A's answer sheets, or overwrite any of A's existing result CSVs.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path


SCORING_FIELDS = ["valid", "tier", "points", "matched", "rule"]
REQUIRED = ["prompt_id", "model", "method", "run", "answer"]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _csv(path):
    with Path(path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        return list(reader), reader.fieldnames or []


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _benchmark(root):
    from .benchmark import load_benchmark
    return load_benchmark(root, version="v2", require_raw=True)


def _scorer(root):
    from .benchmark import get_scorer
    return get_scorer(root, version="v2")


def _unique(rows, key, context):
    index = {}
    for row in rows:
        value = row.get(key)
        _require(isinstance(value, str) and value, f"{context}: missing {key}")
        _require(value not in index, f"{context}: duplicate {key}")
        index[value] = row
    return index


def _failed(row):
    # A successful transport can still yield a refusal, truncation, or empty
    # answer; the runner preserves that distinction in failure_reason.
    return row.get("status") != "ok" or bool(row.get("failure_reason"))


def _verified_run(out_dir):
    folder = Path(out_dir)
    plan = _json(folder / "plan.json")
    manifest = _json(folder / "manifest.json")
    _require(manifest.get("execution_status") == "complete", "Run is incomplete; do not score a partial denominator")
    _require(manifest.get("plan_id") == plan.get("plan_id") and plan.get("plan_id"), "Plan/manifest identity mismatch")
    for filename in ["results.csv", "calls.jsonl", "attempts.jsonl", "attempt_results.jsonl"]:
        path = folder / filename
        expected = manifest.get("hashes", {}).get(filename)
        if filename in {"results.csv", "calls.jsonl"} or path.exists() or expected:
            _require(path.is_file() and expected and _sha(path) == expected, f"Changed or unhashed run evidence: {filename}")
    outcomes, fields = _csv(folder / "results.csv")
    _require(all(field in fields for field in REQUIRED), "Result CSV is missing A's required columns")
    expected = _unique(plan.get("expected_outcomes", []), "outcome_id", "Plan")
    observed = _unique(outcomes, "outcome_id", "Results")
    _require(expected and set(observed) == set(expected), "Completed result IDs do not cover the planned denominator")
    keys = set()
    calls = _jsonl(folder / "calls.jsonl")
    call_index = _unique(calls, "call_id", "Calls")
    planned_calls = _unique(plan.get("calls", []), "call_id", "Planned calls")
    _require(set(call_index) == set(planned_calls), "Completed logical calls differ from plan")
    for row in outcomes:
        spec = expected[row["outcome_id"]]
        for key in ["prompt_id", "model", "method", "run", "config_id", "split", "group_id", "call_id"]:
            if key in spec:
                _require(str(spec[key]) == row.get(key), f"Result {key} differs from planned outcome")
        logical = tuple(row[field] for field in ["prompt_id", "model", "method", "run"])
        _require(logical not in keys, "Duplicate prompt/model/method/run would inflate the denominator")
        keys.add(logical)
        _require(row.get("call_id") in call_index, "Outcome references an unknown logical call")
        if _failed(row):
            _require(row["answer"] == "", "Failed/unsupported outcomes must export an empty answer")
    starts_path, finishes_path = folder / "attempts.jsonl", folder / "attempt_results.jsonl"
    if starts_path.exists() and finishes_path.exists():
        starts = _unique(_jsonl(starts_path), "attempt_id", "Attempt starts")
        finishes = _unique(_jsonl(finishes_path), "attempt_id", "Attempt finishes")
        _require(set(finishes) <= set(starts), "Attempt finish lacks a durable start")
        for attempt_id, start in starts.items():
            _require(start.get("call_id") in call_index, "Attempt references an unknown call")
            if attempt_id in finishes:
                _require(finishes[attempt_id].get("call_id") == start["call_id"], "Attempt call identity changed")
        for call in calls:
            ids = [attempt_id for attempt_id, start in starts.items() if start["call_id"] == call["call_id"]]
            call["_attempts"] = len(ids)
            call["_unresolved_attempts"] = sum(attempt_id not in finishes for attempt_id in ids)
    return plan, manifest, outcomes, fields, calls


def _budget(calls):
    unique = _unique(calls, "call_id", "Budget")
    values = list(unique.values())
    attempted = [c for c in values if c.get("status") in {"ok", "error"} or (c.get("_attempts", c.get("attempt_count", 0)) or 0) > 0]
    result = {"unique_logical_calls": len(values), "attempted_logical_calls": len(attempted),
              "generation_error_calls": sum(c.get("status") == "error" for c in values),
              "unsupported_calls": sum(c.get("status") == "unsupported" for c in values)}
    for name, source in [("attempts", "_attempts"), ("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"), ("latency_seconds", "latency_seconds")]:
        observed = [c.get(source, c.get("attempt_count") if name == "attempts" else None) for c in attempted]
        known = [v for v in observed if type(v) in {int, float} and v >= 0]
        unknown = len(observed) - len(known)
        result[name + "_known_sum"] = sum(known) if known else (0 if not observed else None)
        result[name + "_unknown_calls"] = unknown
        result[name + "_total"] = sum(known) if not unknown else None
    result["unresolved_started_attempts"] = sum(c["_unresolved_attempts"] for c in attempted) if all("_unresolved_attempts" in c for c in attempted) else None
    return result


def _summary(rows, call_index):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["model"], row["method"])].append(row)
    summary = []
    for (split, model, method), group in sorted(groups.items()):
        valid = [r for r in group if r["valid"]]
        by_rule = sum(r["rule"] not in {"", "exact"} for r in group)
        cids = {r["call_id"] for r in group}
        summary.append({"split": split, "model": model, "method": method, "n": len(group),
                        "unique_prompts": len({r["prompt_id"] for r in group}), "valid_count": len(valid),
                        "valid_rate": len(valid) / len(group), "valid_percent": 100 * len(valid) / len(group),
                        "mean_score": sum(r["points"] for r in group) / len(group),
                        "mean_valid_points": sum(r["points"] for r in valid) / len(valid) if valid else 0.0,
                        "by_rule": by_rule, "invalid_count": len(group) - len(valid),
                        "empty_answer_count": sum(not r["answer"] for r in group),
                        "failed_or_unsupported_outcomes": sum(_failed(r) for r in group),
                        "krillion_count": sum(r["tier"] == "krillion" for r in group),
                        **_budget([call_index[cid] for cid in sorted(cids)])})
    return summary


def evaluate_run(out_dir: str | Path, root: str | Path) -> dict:
    """Write a scored CSV using A's Scorer('v2'), preserving all planned rows."""
    folder, root = Path(out_dir), Path(root)
    _require(folder.resolve() != (root / "results").resolve(), "Use a new Part B run directory; A's result directory is preserved")
    plan, manifest, outcomes, fields, calls = _verified_run(folder)
    benchmark = _benchmark(root)
    _require(plan.get("dataset", {}).get("fingerprint") == benchmark["fingerprint"], "Run uses a different benchmark fingerprint")
    scorer = _scorer(root)  # cached by the benchmark helper; invoke after inference
    scored = []
    for row in outcomes:
        pid = row["prompt_id"]
        _require(pid in scorer.split, "Unknown benchmark prompt ID")
        _require(not row.get("split") or row["split"] == scorer.split[pid], "CSV split differs from A's frozen split")
        valid, tier, points, matched, rule = scorer.score(pid, row["answer"])
        _require(not _failed(row) or not valid, "A's scorer accepted an empty failed answer; audit normalization before proceeding")
        scored.append({**row, "split": scorer.split[pid], "valid": valid, "tier": tier,
                       "points": points, "matched": matched, "rule": rule})
    call_index = {c["call_id"]: c for c in calls}
    summary = _summary(scored, call_index)
    output_fields = list(dict.fromkeys(fields + ["split"] + SCORING_FIELDS))
    _write_csv(folder / "results_scored.csv", scored, output_fields)
    _write_csv(folder / "summary.csv", summary)
    fixture = any(m.get("backend") == "mock" for m in plan.get("models", [])) or any(c.get("is_mock") is True for c in calls)
    dataset_manifest = benchmark.get("manifest", {})
    counts = {"scored_outcomes": len(scored), "logical_calls": len(calls),
              "valid_outcomes": sum(r["valid"] for r in scored), "empty_answers": sum(not r["answer"] for r in scored),
              "failed_or_unsupported_outcomes": sum(_failed(r) for r in scored),
              "actual_usage": _budget(calls)}
    evaluation = {"schema_version": 1, "execution_status": "complete", "plan_id": plan["plan_id"],
                  "stage": plan.get("stage"), "pilot": bool(plan.get("pilot")), "fixture": fixture,
                  "results_sha256": _sha(folder / "results.csv"), "scored_sha256": _sha(folder / "results_scored.csv"),
                  "summary_sha256": _sha(folder / "summary.csv"), "manifest_sha256": _sha(folder / "manifest.json"),
                  "plan_sha256": _sha(folder / "plan.json"), "benchmark_fingerprint": benchmark["fingerprint"],
                  "snapshot": dataset_manifest.get("snapshot"), "snapshot_sha256": dataset_manifest.get("snapshot_sha256"),
                  "scorer_sha256": _sha(root / "scripts/score.py"), "normalizer_sha256": _sha(root / "scripts/common.py"),
                  "counts": counts, "metric_definition": "Teammate-A Scorer(v2), with the documented empty-normalized-key guard; sheet validity and original game tier points",
                  "scorer_adjustment": "Empty normalized keys return invalid/zero before sheet lookup; no other normalization/fallback changes",
                  "scoring_rule": "No new aliases, factual judge, answer extraction, or label corrections are introduced by this report"}
    _write_json(folder / "evaluation.json", evaluation)
    return {"scored_csv": str(folder / "results_scored.csv"), "summary_csv": str(folder / "summary.csv"),
            "evaluation_json": str(folder / "evaluation.json"), "summary": summary, "counts": counts}


def _timestamp(value):
    _require(isinstance(value, str) and value, "Missing freeze/test timestamp")
    value = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    _require(value.tzinfo is not None, "Freeze/test timestamps must include timezone")
    return value


def _freeze_check(run_root, folder, plan, manifest):
    path = Path(plan.get("frozen_path") or "")
    if not path.is_absolute():
        path = Path(run_root) / path
    if not path.is_file():
        path = Path(run_root) / Path(plan.get("frozen_path") or "").name
    _require(path.is_file() and plan.get("frozen_sha") and _sha(path) == plan["frozen_sha"], "Test's frozen choice is missing or changed")
    frozen = _json(path)
    _require(_timestamp(frozen.get("created_at")) <= _timestamp(manifest.get("created_at", plan.get("created_at"))),
             "Choice was not frozen before the test stage began")
    return {"path": str(path), "sha256": _sha(path), "created_at": frozen["created_at"], "before_test": True}


def _a_comparison(root, stage_records, scorer):
    """Recompute provided A scores, but never claim verified API provenance."""
    references = []
    for method in ["direct", "uncommon"]:
        source = root / "results" / f"opus_{method}_dev_n50s0.csv"
        if not source.is_file():
            continue
        original, _ = _csv(source)
        _require(all(scorer.split.get(r["prompt_id"]) == "dev" for r in original), "Provided Opus reference is not dev-only")
        reference_ids = {r["prompt_id"] for r in original}
        _require(len(original) == 500 and len(reference_ids) == 50 and
                 len({(r["prompt_id"], r["run"]) for r in original}) == 500 and
                 all({r["run"] for r in original if r["prompt_id"] == pid} == {str(i) for i in range(10)} for pid in reference_ids),
                 "Provided n50 reference does not contain 50 prompts × 10 unique runs")
        values = [scorer.score(r["prompt_id"], r["answer"]) for r in original]
        valid_count = sum(v[0] for v in values)
        counts = defaultdict(int)
        for r in original:
            counts[r["prompt_id"]] += 1
        for stage_name, local in stage_records:
            grouped = defaultdict(list)
            for row in local:
                if row["split"] == "dev" and row["method"] == method:
                    grouped[row["model"]].append(row)
            for model, group in grouped.items():
                if {r["prompt_id"] for r in group} != reference_ids:
                    continue
                local_counts = defaultdict(int)
                for row in group:
                    local_counts[row["prompt_id"]] += 1
                references.append({"run_stage": stage_name, "method": method, "local_model": model,
                                   "matched_prompt_count": len(reference_ids), "provided_A_rows": len(original),
                                   "local_rows": len(group), "provided_A_runs_per_prompt": ",".join(map(str, sorted(set(counts.values())))),
                                   "local_runs_per_prompt": ",".join(map(str, sorted(set(local_counts.values())))),
                                   "provided_A_model_label": ",".join(sorted({r["model"] for r in original})),
                                   "provided_A_valid_percent": 100 * valid_count / len(values),
                                   "provided_A_mean_score": sum(v[2] for v in values) / len(values),
                                   "provided_A_mean_valid_points": sum(v[2] for v in values if v[0]) / valid_count if valid_count else 0.0,
                                   "provided_A_by_rule": sum(v[4] not in {"", "exact"} for v in values),
                                   "provided_A_krillion_count": sum(v[1] == "krillion" for v in values),
                                   "local_valid_percent": 100 * sum(r["valid"] for r in group) / len(group),
                                   "local_mean_score": sum(r["points"] for r in group) / len(group),
                                   "equal_repeat_counts": dict(local_counts) == dict(counts),
                                   "provided_A_source_sha256": _sha(source),
                                   "provenance_limit": "Provided CSV label; actual API identity, training cutoff and billing not independently verified",
                                   "comparison_limit": "Descriptive cross-model reference, not a controlled causal or equal-cost comparison"})
    return references


def _fmt(value):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers, values):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in values])


def build_report(run_root: str | Path, root: str | Path) -> dict:
    """Report Part B's completed stages without claiming teammate C's work."""
    run_root, root = Path(run_root), Path(root)
    folders = ([run_root] if (run_root / "plan.json").is_file() else
               sorted(path for path in run_root.iterdir() if path.is_dir() and (path / "plan.json").is_file()))
    _require(folders, "No Part B run plans are available")
    stages, summary, budgets, records = [], [], [], []
    for folder in folders:
        plan = _json(folder / "plan.json")
        manifest_path = folder / "manifest.json"
        manifest = _json(manifest_path) if manifest_path.exists() else {}
        state = {"run_directory": str(folder), "stage": plan.get("stage"), "pilot": bool(plan.get("pilot")),
                 "execution_status": manifest.get("execution_status", "not_started"), "metrics_available": False,
                 "expected_outcomes": len(plan.get("expected_outcomes", [])), "recorded_outcomes": 0,
                 "unsupported_settings": plan.get("unsupported_settings", [])}
        if state["execution_status"] == "complete":
            if plan.get("stage") == "test":
                state["frozen_choice"] = _freeze_check(run_root, folder, plan, manifest)
            result = evaluate_run(folder, root)
            evaluation = _json(result["evaluation_json"])
            scored, _ = _csv(result["scored_csv"])
            for row in scored:
                row["valid"] = row["valid"].lower() == "true"
                row["points"] = int(row["points"])
            records.append((folder.name, scored))
            summary.extend({"run_directory": folder.name, **row} for row in result["summary"])
            budgets.append({"run_directory": folder.name, "stage": plan.get("stage"), **result["counts"]["actual_usage"]})
            state.update(metrics_available=True, recorded_outcomes=len(scored), fixture=evaluation["fixture"],
                         counts=result["counts"], evaluation_sha256=_sha(result["evaluation_json"]),
                         benchmark_fingerprint=evaluation["benchmark_fingerprint"], snapshot=evaluation["snapshot"],
                         snapshot_sha256=evaluation["snapshot_sha256"],
                         runtime_by_model=manifest.get("runtime_by_model", {}))
        elif (folder / "results.csv").is_file():
            state["recorded_outcomes"] = len(_csv(folder / "results.csv")[0])
        state["missing_outcomes"] = max(0, state["expected_outcomes"] - state["recorded_outcomes"])
        stages.append(state)
    available = [s for s in stages if s["metrics_available"]]
    fixture = any(s.get("fixture") for s in available)
    pilot_only = bool(available) and all(s["pilot"] for s in available)
    nonpilot_dev = any(s["stage"] == "dev" and s["metrics_available"] and not s["pilot"] for s in stages)
    nonpilot_test = any(s["stage"] == "test" and s["metrics_available"] and not s["pilot"] for s in stages)
    same_benchmark = len({s["benchmark_fingerprint"] for s in available}) <= 1
    _require(same_benchmark, "Reports cannot mix benchmark versions or fingerprints")
    comparison = _a_comparison(root, records, _scorer(root)) if available else []
    output = run_root / "report"
    output.mkdir(parents=True, exist_ok=True)
    unsupported = [{"run_directory": Path(s["run_directory"]).name, "stage": s["stage"], **item}
                   for s in stages for item in s["unsupported_settings"]]
    for name, values in [("method_summary.csv", summary), ("call_budgets.csv", budgets), ("opus_dev_reference.csv", comparison),
                         ("unsupported_settings.csv", unsupported)]:
        if values:
            _write_csv(output / name, values)
        else:
            (output / name).unlink(missing_ok=True)
    actual = {"schema_version": 1, "scope": "Part B local model execution and decoding using teammate A's benchmark_v2",
              "stages": stages, "both_stages_complete": nonpilot_dev and nonpilot_test,
              "pilot_only": pilot_only, "fixture": fixture,
              "real_results_available": bool(available) and not fixture,
              "test_available": nonpilot_test and not fixture,
              "final_execution_complete": nonpilot_dev and nonpilot_test and not fixture,
              "teammate_C_verifiers_completed": False,
              "counts": {"scored_outcomes": sum(r["n"] for r in summary),
                         "failed_or_unsupported_outcomes": sum(r["failed_or_unsupported_outcomes"] for r in summary)},
              "api_reference_verified": "CSV content and exact scorer arithmetic only; no independent API provenance verification",
              "parser_and_scorer_limit": "Sheet validity, not proof of factual truth; A's frozen data and rules retained except documented empty-normalized-key guard",
              "unsupported_settings": unsupported,
              "scorer_adjustment": "Empty normalized keys return invalid/zero, avoiding an empty-answer collision with a Cyrillic sheet entry; ASCII-only normalization otherwise retained"}
    stage_table = _table(["Run", "Stage", "Status", "Pilot", "Planned rows", "Recorded rows", "Scored"],
                         [[Path(s["run_directory"]).name, s["stage"], s["execution_status"], s["pilot"], s["expected_outcomes"], s["recorded_outcomes"], s["metrics_available"]] for s in stages])
    metric_table = _table(["Run", "Split", "Model", "Method", "N", "Valid %", "Mean points", "Mean valid points", "Fallback matches", "Failed outcomes"],
                          [[r["run_directory"], r["split"], r["model"], r["method"], r["n"], r["valid_percent"], r["mean_score"], r["mean_valid_points"], r["by_rule"], r["failed_or_unsupported_outcomes"]] for r in summary]) if summary else "No complete run is available for performance estimates."
    usage_table = _table(["Run", "Logical calls", "Started attempts", "Unresolved starts", "Final-record input tokens", "Final-record output tokens", "Recorded latency (s)"],
                         [[r["run_directory"], r["unique_logical_calls"], r["attempts_total"], r["unresolved_started_attempts"], r["input_tokens_total"], r["output_tokens_total"], r["latency_seconds_total"]] for r in budgets]) if budgets else "No completed call ledger is available."
    comparison_table = _table(["Run/method", "Matched dev prompts", "A runs/prompt", "Local runs/prompt", "Provided A valid %", "Local valid %", "Provided A mean", "Local mean"],
                              [[r["run_stage"] + "/" + r["method"], r["matched_prompt_count"], r["provided_A_runs_per_prompt"], r["local_runs_per_prompt"], r["provided_A_valid_percent"], r["local_valid_percent"], r["provided_A_mean_score"], r["local_mean_score"]] for r in comparison]) if comparison else "No identical-prompt direct/uncommon comparison with the provided 50-prompt API pilot is available."
    warning = "SOFTWARE FIXTURE: not empirical model findings." if fixture else ("Pilot only; formal development/test execution is unfinished." if pilot_only else "See stage completion boundaries below; incomplete stages are not scored.")
    english = f'''# Part B: model execution and decoding

**{warning}** This report uses teammate A's frozen benchmark v2 and integrated scorer. It does not reuse the earlier Wikidata/pageview pilot as evidence for this benchmark.

{stage_table}

## Results under A's scoring contract

{metric_table}

Validity is membership in the captured answer sheet after A's normalization and fallback rules. Mean points include every planned outcome, with empty failed answers scored zero. Mean points among valid answers follows A's convention (zero when none are valid). Game tiers are 100/85/60/30/15/10. No new aliases or factual judge are introduced here. The captured third-party answer sheet can omit factually correct answers; a sheet-invalid answer is not automatically a hallucination. Fallback counts remain visible. Each decoding setting has its own method name, so the scorer does not pool different settings.

One documented integration fix returns invalid/zero for an empty normalized key before sheet lookup. In A's original scorer, a Cyrillic-only sheet entry normalized to the empty string and could award points to an empty failed answer. The original uploaded repository is preserved; no other normalization or fallback rule changes were made. ASCII-only normalization still limits non-Latin answers. Unsupported parameter settings are recorded separately in `unsupported_settings.csv` as unavailable, not as zero-performing experiments.

## Existing API pilot: descriptive reference

{comparison_table}

The provided API CSVs are rescored with the same frozen scorer. This verifies their content and score arithmetic, not actual API identity, training-data cutoff, or prices. A comparison appears only when the prompt-ID sets match exactly. Repeat counts are shown explicitly in the table: A's provided pilot uses ten repetitions per prompt; local counts come from the actual exported rows. Different models, quantization, output limits and any unequal repetition budgets prevent a controlled causal or equal-cost interpretation. Compare local decoding changes primarily against the local direct baseline.

## Recorded generation budget

{usage_table}

Shared call IDs are counted once in each run budget. Per-method call budgets can overlap and must not be added to claim total usage. Missing tokens or latency remain N/A, with known sums and coverage in CSV. Durable started attempts count even when a completion is uncertain. Final-record usage excludes unreported retry usage and does not establish billed API cost. Loading and download time are not included in generation-call latency. Runtime metadata stays in each manifest; a Linux CPU result is not a Mac performance measurement.

## Scope and remaining team work

Part B owns local model interfaces, controlled decoding, raw outputs and reproducible exports. A owns benchmark/scoring; C owns VS verification and self-judge decisions. This report does not claim C's methods are completed. Formal test reporting requires a matching frozen choice made before test execution. The unchanged v2 split is temporal and groups only text-identical normalized prompts; it does not guarantee unseen answer classes, absence of related categories, or absence of training contamination. No test-driven tuning, significance claim, or new model-training claim is made.
'''
    chinese = f'''# Part B：本地模型与解码实验

**{'本报告是软件模拟测试，不能当作真实模型结果。' if fixture else ('目前完成的是 pilot，正式开发集／测试集实验尚未全部完成。' if pilot_only else '各阶段是否完成见下表；未完成阶段不提供性能结果。')}** 本次使用 A 提供的冻结 benchmark v2 与集成评分器。此前 Wikidata／浏览量试验的结果不混入本次结果。

{stage_table}

{metric_table}

分数完全采用 A 的规则：无效或失败答案计零分，游戏稀有度档位为 100／85／60／30／15／10。有效率表示能否匹配该次保存的答案表，不等于事实真假；答案表漏收的正确答案仍可能得零分。保留 fallback 匹配数量，不在这里擅自增加别名或 judge。

集成时仅修正一个已确认的问题：标准化结果为空时立即计零分。原评分器会把某个纯西里尔字母答案标准化为空串，从而给空的失败回答加分。上传原件保留，其他标准化和 fallback 规则不变；ASCII 标准化仍会限制非拉丁文字答案。不支持的参数单独记在 `unsupported_settings.csv`，不当作实际跑出零分的实验。

{comparison_table}

仅对完全相同的开发题目集合展示 A 的 API 参考结果。A 的文件通常每题 10 次，本地若每题 2 次，采样预算不同；表中明确列出，不能声称公平的因果对照或费用相同。API 身份、训练截止时间与价格并未由这些 CSV 独立证明。评价本地解码改进应优先与本地 direct 基线比较。

{usage_table}

调用量按 call_id 去重，缺失用量显示 N/A。已开始但完成状态不明的尝试也计入尝试预算；这些日志不能证明精确费用。Linux CPU 测量不能当成 Mac 测量。

当前交付覆盖你负责的 B：模型运行、解码比较、原始输出和 A 可直接评分的 CSV。C 的 VS 验证器／自我判断仍由 C 负责，本报告不宣称其完成。正式测试必须在参数冻结后执行；v2 的日期切分只合并文本相同的题目，不能据此声称答案类别完全不重叠或训练污染已排除。
'''
    (output / "REPORT_EN.md").write_text(english, encoding="utf-8")
    (output / "RESULTS_CN.md").write_text(chinese, encoding="utf-8")
    actual["output_sha256"] = {p.name: _sha(p) for p in output.iterdir() if p.is_file() and p.name != "actual_status.json"}
    actual["report_generator_sha256"] = _sha(__file__)
    _write_json(output / "actual_status.json", actual)
    return {"report_dir": str(output), "english_report": str(output / "REPORT_EN.md"),
            "chinese_report": str(output / "RESULTS_CN.md"), "status_path": str(output / "actual_status.json"),
            "both_stages_complete": actual["both_stages_complete"], "pilot_only": pilot_only,
            "fixture": fixture, "counts": actual["counts"]}
