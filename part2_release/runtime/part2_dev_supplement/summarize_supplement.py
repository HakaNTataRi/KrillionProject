#!/usr/bin/env python3
"""Audit and summarize only the separate Part 2 development supplement.

No model is loaded, no API is called, and no test-set file is read. Statistics
come from dev/results_scored.csv after checking its accompanying metadata.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


METHOD_LABELS = {
    "direct": "Direct 基线（T=1.0）",
    "decoding_prior_t1_3": "原配置 T=1.3",
    "decoding_official_non_thinking": "官方非思考采样配置",
    "decoding_minp_005_t1": "T=1.0 + min-p=0.05",
    "decoding_minp_005_t1_1": "T=1.1 + min-p=0.05",
    "decoding_minp_002_t1_3": "T=1.3 + min-p=0.02",
    "decoding_minp_005_t1_3": "T=1.3 + min-p=0.05",
    "decoding_topp_095_t1_3": "T=1.3 + top-p=0.95",
}
BOOTSTRAP_SEED = 20261130
BOOTSTRAP_REPLICATES = 10000
KEY_FIELDS = ("prompt_id", "model", "method", "run")
CSV_FIELDS = [
    "method", "label", "planned_outcomes", "recorded_outcomes", "unique_prompts",
    "coverage_percent", "real_generated_outcomes", "mock_outcomes",
    "failed_outcomes", "invalid_outcomes", "valid_count", "valid_percent",
    "mean_points", "mean_valid_points", "mean_points_ci95_low",
    "mean_points_ci95_high", "valid_percent_ci95_low", "valid_percent_ci95_high",
    "mean_points_difference_vs_direct", "mean_points_diff_ci95_low",
    "mean_points_diff_ci95_high", "valid_pp_difference_vs_direct",
    "valid_pp_diff_ci95_low", "valid_pp_diff_ci95_high",
    "mean_points_difference_vs_prior_t1_3", "valid_pp_difference_vs_prior_t1_3",
    "exploratory_rank",
]
PER_RUN_FIELDS = [
    "method", "label", "run", "n", "valid_count", "valid_percent",
    "mean_points", "failed_outcomes",
]


def truth(value):
    return value is True or str(value).strip().lower() in {"true", "1", "yes"}


def falsehood(value):
    return value is False or str(value).strip().lower() in {"false", "0", "no"}


def outcome_key(row):
    return tuple(str(row.get(k, "")) for k in KEY_FIELDS)


def load_json(path, issues):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("top-level object is not a JSON object")
        return value
    except (OSError, ValueError) as exc:
        issues.append(f"无法读取 {path.name}：{exc}")
        return {}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(sorted_values, probability):
    position = (len(sorted_values) - 1) * probability
    left = int(position)
    right = min(left + 1, len(sorted_values) - 1)
    return sorted_values[left] + (position - left) * (sorted_values[right] - sorted_values[left])


def cluster_bootstrap(prompt_metrics, prompt_groups, methods,
                      replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    """Paired group resampling, with equal weight per included prompt.

    prompt_metrics[method][prompt_id] = (mean_points, valid_fraction), where each
    pair has already averaged all repeats. A sampled group contributes the sum
    of its prompt values AND its number of prompts. Dividing by the sampled
    prompt count avoids the erroneous equal-weight-per-group estimand.
    """
    prompts = sorted(prompt_groups)
    groups = defaultdict(list)
    for prompt in prompts:
        groups[prompt_groups[prompt]].append(prompt)
    grouped_prompts = [groups[g] for g in sorted(groups)]
    sizes = [len(pp) for pp in grouped_prompts]
    # One compact feature vector per group: points, validity for each method.
    group_sums = [
        [sum(prompt_metrics[m][p][metric] for p in pp)
         for m in methods for metric in (0, 1)]
        for pp in grouped_prompts
    ]
    width = 2 * len(methods)
    draws = [[] for _ in range(width)]
    differences = {m: [[], []] for m in methods if m != "direct"}
    baseline_index = methods.index("direct") * 2
    rng = random.Random(seed)
    for _ in range(replicates):
        sampled = [rng.randrange(len(groups)) for _ in range(len(groups))]
        denominator = sum(sizes[i] for i in sampled)
        sample_means = [sum(group_sums[i][j] for i in sampled) / denominator
                        for j in range(width)]
        for j, value in enumerate(sample_means):
            draws[j].append(value)
        for mi, method in enumerate(methods):
            if method != "direct":
                differences[method][0].append(sample_means[2 * mi] - sample_means[baseline_index])
                differences[method][1].append(sample_means[2 * mi + 1] - sample_means[baseline_index + 1])

    def interval(values, scale=1.0):
        ordered = sorted(values)
        return [scale * percentile(ordered, .025), scale * percentile(ordered, .975)]

    results = {}
    base_points = sum(prompt_metrics["direct"][p][0] for p in prompts) / len(prompts)
    base_valid = sum(prompt_metrics["direct"][p][1] for p in prompts) / len(prompts)
    for mi, method in enumerate(methods):
        point_mean = sum(prompt_metrics[method][p][0] for p in prompts) / len(prompts)
        valid_mean = sum(prompt_metrics[method][p][1] for p in prompts) / len(prompts)
        results[method] = {
            "mean_points_ci95": interval(draws[2 * mi]),
            "valid_percent_ci95": interval(draws[2 * mi + 1], 100.0),
            "mean_points_difference_vs_direct": point_mean - base_points,
            "valid_pp_difference_vs_direct": 100.0 * (valid_mean - base_valid),
            "mean_points_diff_ci95": [0.0, 0.0] if method == "direct" else interval(differences[method][0]),
            "valid_pp_diff_ci95": [0.0, 0.0] if method == "direct" else interval(differences[method][1], 100.0),
        }
    return results


def audit_and_summarize(out):
    dev = out / "dev"
    analysis = out / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    issues = []
    plan = load_json(dev / "plan.json", issues)
    manifest = load_json(dev / "manifest.json", issues)
    evaluation = load_json(dev / "evaluation.json", issues)
    csv_path = dev / "results_scored.csv"
    try:
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, csv.Error) as exc:
        issues.append(f"无法读取 results_scored.csv：{exc}")
        rows = []

    protocol = plan.get("protocol", {})
    if not isinstance(protocol, dict):
        protocol = {}
        issues.append("protocol 格式异常。")
    if not truth(protocol.get("supplement_dev_only")):
        issues.append("计划没有 supplement_dev_only=true 标识，无法确认这是独立开发集补测。")
    for name, metadata in [("plan", plan), ("manifest", manifest), ("evaluation", evaluation)]:
        if metadata.get("stage") != "dev":
            issues.append(f"{name} 的 stage 不是 dev。")
    for name, metadata in [("manifest", manifest), ("evaluation", evaluation)]:
        if metadata.get("execution_status") != "complete":
            issues.append(f"{name} 未标记 complete。")
    ids = [d.get("plan_id") for d in (plan, manifest, evaluation)]
    if not all(ids) or len(set(ids)) != 1:
        issues.append("plan、manifest、evaluation 的 plan_id 缺失或不一致。")

    prompts = plan.get("prompts", [])
    expected = plan.get("expected_outcomes", [])
    calls = plan.get("calls", [])
    if not all(isinstance(x, list) for x in (prompts, expected, calls)):
        issues.append("计划中的 prompts / expected_outcomes / calls 不是列表。")
        prompts, expected, calls = [], [], []
    prompt_groups = {str(p.get("prompt_id", "")): str(p.get("group_id", "")) for p in prompts}
    if len(prompt_groups) != len(prompts) or any(not k or not v for k, v in prompt_groups.items()):
        issues.append("计划的 prompt_id 重复，或 prompt_id / group_id 缺失。")
    if any(p.get("split") != "dev" for p in prompts):
        issues.append("计划包含非 dev 题目。")
    try:
        repeats = int(plan.get("runs", protocol.get("repeats", 0)))
    except (TypeError, ValueError):
        repeats = 0
    is_smoke = len(prompts) == 2 and repeats == 1
    is_full = len(prompts) == 475 and repeats == 5
    if not (is_smoke or is_full):
        issues.append(f"题量 / 重复数不属于补测定义：{len(prompts)} 题 × {repeats} 次。")
    expected_methods = set(METHOD_LABELS)
    planned_methods = {r.get("method") for r in expected}
    if planned_methods != expected_methods:
        issues.append("计划方法集合与本补测的 8 个条件不一致。")
    if len(expected) != len(prompts) * repeats * len(METHOD_LABELS):
        issues.append("计划 outcome 数不等于题量 × 重复数 × 8 条件。")
    expected_counts = Counter(outcome_key(r) for r in expected)
    observed_counts = Counter(outcome_key(r) for r in rows)
    missing = sum((expected_counts - observed_counts).values())
    unexpected = sum((observed_counts - expected_counts).values())
    if missing or unexpected:
        issues.append(f"记录不完整或含额外 / 重复行：缺少 {missing}，额外 {unexpected}。")
    if any(n != 1 for n in expected_counts.values()) or any(n != 1 for n in observed_counts.values()):
        issues.append("计划或结果存在重复的 (prompt_id, model, method, run)。")
    if len({r.get("model") for r in expected}) != 1:
        issues.append("补测要求一个模型，计划模型数异常。")
    planned_runs = set(range(repeats))
    per_cell = defaultdict(set)
    for r in expected:
        try:
            per_cell[(str(r.get("prompt_id")), str(r.get("method")))].add(int(r.get("run")))
        except (TypeError, ValueError):
            issues.append("计划 run 字段无法解析。")
    if any(per_cell[(p, m)] != planned_runs for p in prompt_groups for m in METHOD_LABELS):
        issues.append("并非每题、每个条件都有完全相同的重复编号。")

    expected_by_key = {outcome_key(r): r for r in expected}
    plan_call_ids = {r.get("call_id") for r in calls}
    if not calls or len(plan_call_ids) != len(calls) or len(calls) != len(expected):
        issues.append("补测计划的独立调用数与 outcome 数不一致，或 call_id 重复 / 缺失。")
    counts = evaluation.get("counts", {})
    if counts.get("scored_outcomes") != len(rows):
        issues.append("evaluation 的 scored_outcomes 与 CSV 行数不一致。")
    if manifest.get("completed_outcomes") != len(rows) or manifest.get("expected_outcomes") != len(expected):
        issues.append("manifest 的完成 / 预期 outcome 数与计划或 CSV 不一致。")
    if manifest.get("completed_calls") != len(calls):
        issues.append("manifest 的 completed_calls 与调用计划不一致。")
    usage = counts.get("actual_usage", {})
    if usage.get("unresolved_started_attempts", 0):
        issues.append("存在开始后尚未确认完成状态的调用尝试。")
    if plan.get("unsupported_settings"):
        issues.append("存在不支持的配置，不能给出完整比较结论。")

    for filename, field in [("results_scored.csv", "scored_sha256"), ("plan.json", "plan_sha256"), ("manifest.json", "manifest_sha256")]:
        path = dev / filename
        expected_hash = evaluation.get(field)
        if not expected_hash or not path.is_file() or sha256(path) != expected_hash:
            issues.append(f"{filename} 的校验值缺失或与 evaluation 不一致。")

    runtime = manifest.get("runtime_by_model", {})
    if not runtime or any(not falsehood(r.get("is_mock")) for r in runtime.values()):
        issues.append("运行时信息没有确认全部模型为非 mock。")
    metadata_mock = any(truth(d.get("fixture")) or truth(d.get("is_mock")) for d in (plan, manifest, evaluation))
    metadata_mock = metadata_mock or any(truth(c.get("is_mock")) for c in calls)
    if metadata_mock:
        issues.append("元数据中存在 fixture / mock 标识。")

    grouped = defaultdict(list)
    mock_count = 0
    actual_generated = 0
    invalid_values = 0
    key_mismatches = 0
    for r in rows:
        r["_mock"] = truth(r.get("is_mock"))
        if not falsehood(r.get("is_mock")):
            mock_count += 1
        r["_valid"] = truth(r.get("valid"))
        r["_failed"] = bool(r.get("failure_reason") or r.get("error") or r.get("status") != "ok")
        try:
            r["_points"] = float(r.get("points", ""))
            if not math.isfinite(r["_points"]) or r["_points"] not in {0, 10, 15, 30, 60, 85, 100}:
                raise ValueError("invalid points")
            if (r["_failed"] or not r["_valid"]) and r["_points"] != 0:
                raise ValueError("failed or invalid answer has nonzero points")
            if r["_valid"] and r["_points"] == 0:
                raise ValueError("valid answer has no positive tier points")
            if r["_failed"] and r["_valid"]:
                raise ValueError("failed answer marked valid")
            if not truth(r.get("valid")) and not falsehood(r.get("valid")):
                raise ValueError("unknown validity")
        except (ValueError, TypeError):
            r["_points"] = 0.0
            invalid_values += 1
        r["_generated"] = falsehood(r.get("is_mock")) and bool(str(r.get("raw", "")).strip())
        actual_generated += int(r["_generated"])
        e = expected_by_key.get(outcome_key(r), {})
        if any(str(r.get(k, "")) != str(e.get(k, "")) for k in ("group_id", "split", "call_id", "outcome_id", "config_id")):
            key_mismatches += 1
        grouped[r.get("method", "")].append(r)
    if mock_count:
        issues.append(f"{mock_count} 行的 is_mock 为真或未明确为假。")
    if invalid_values:
        issues.append(f"{invalid_values} 行的分数 / 有效性字段不符合评分规则。")
    if key_mismatches:
        issues.append(f"{key_mismatches} 行的 group / split / 调用标识与计划不一致。")
    # No effect estimates for smoke, absent generation, mock, or corrupt scores.
    dev_scope_confirmed = truth(protocol.get("supplement_dev_only")) and all(
        metadata.get("stage") == "dev" for metadata in (plan, manifest, evaluation)
    )
    performance_allowed = bool(dev_scope_confirmed and actual_generated and not is_smoke and not mock_count and not metadata_mock and not invalid_values and not key_mismatches)
    complete = not issues
    inferential_allowed = complete and is_full and performance_allowed

    summaries = []
    for method, label in METHOD_LABELS.items():
        rr = grouped[method]
        planned = sum(r.get("method") == method for r in expected)
        vv = [r for r in rr if r["_valid"]]
        s = dict(method=method, label=label, planned_outcomes=planned, recorded_outcomes=len(rr),
                 unique_prompts=len({r["prompt_id"] for r in rr}),
                 coverage_percent=100 * len(rr) / planned if planned else None,
                 real_generated_outcomes=sum(r["_generated"] for r in rr),
                 mock_outcomes=sum(not falsehood(r.get("is_mock")) for r in rr),
                 failed_outcomes=sum(r["_failed"] for r in rr))
        if performance_allowed and rr:
            s.update(invalid_outcomes=len(rr) - len(vv), valid_count=len(vv),
                     valid_percent=100 * len(vv) / len(rr),
                     mean_points=sum(r["_points"] for r in rr) / len(rr),
                     mean_valid_points=sum(r["_points"] for r in vv) / len(vv) if vv else None)
        summaries.append(s)

    bootstrap = None
    top_candidates = []
    per_run_summary = []
    if inferential_allowed:
        metrics = {}
        for method in METHOD_LABELS:
            by_prompt = defaultdict(list)
            for r in grouped[method]:
                by_prompt[r["prompt_id"]].append(r)
            metrics[method] = {p: (sum(r["_points"] for r in rr) / len(rr),
                                   sum(r["_valid"] for r in rr) / len(rr))
                               for p, rr in by_prompt.items()}
        intervals = cluster_bootstrap(metrics, prompt_groups, list(METHOD_LABELS))
        prior_summary = next(s for s in summaries if s["method"] == "decoding_prior_t1_3")
        for s in summaries:
            ci = intervals[s["method"]]
            s["mean_points_difference_vs_direct"] = ci["mean_points_difference_vs_direct"]
            s["valid_pp_difference_vs_direct"] = ci["valid_pp_difference_vs_direct"]
            s["mean_points_difference_vs_prior_t1_3"] = s["mean_points"] - prior_summary["mean_points"]
            s["valid_pp_difference_vs_prior_t1_3"] = s["valid_percent"] - prior_summary["valid_percent"]
            for source, target in [("mean_points_ci95", "mean_points_ci95"),
                                   ("valid_percent_ci95", "valid_percent_ci95"),
                                   ("mean_points_diff_ci95", "mean_points_diff_ci95"),
                                   ("valid_pp_diff_ci95", "valid_pp_diff_ci95")]:
                s[target + "_low"], s[target + "_high"] = ci[source]
        ordered = sorted(summaries, key=lambda s: (-s["mean_points"], s["method"]))
        for s in ordered:
            s["exploratory_rank"] = 1 + sum(x["mean_points"] > s["mean_points"] for x in summaries)
        summaries = ordered
        for s in summaries:
            for run in range(repeats):
                rr = [r for r in grouped[s["method"]] if int(r["run"]) == run]
                valid_count = sum(r["_valid"] for r in rr)
                per_run_summary.append(dict(
                    method=s["method"], label=s["label"], run=run, n=len(rr),
                    valid_count=valid_count, valid_percent=100 * valid_count / len(rr),
                    mean_points=sum(r["_points"] for r in rr) / len(rr),
                    failed_outcomes=sum(r["_failed"] for r in rr),
                ))
        best_points = ordered[0]["mean_points"]
        top_candidates = [s["method"] for s in ordered if s["mean_points"] == best_points]
        bootstrap = dict(unit="group_id cluster, all prompt rows inside a sampled cluster retained",
                         estimand="equal-weight prompt mean after averaging all repeats per prompt",
                         ratio_denominator="number of prompts in sampled clusters, not number of clusters",
                         prompts=len(prompts), clusters=len(set(prompt_groups.values())),
                         replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED,
                         interval="paired percentile 95%, exploratory, no multiple-comparison correction",
                         implementation="Python standard library random.Random; common cluster draws for all methods",
                         intervals=intervals)
    issues = list(dict.fromkeys(issues))
    status = "smoke_interface_complete" if complete and is_smoke and actual_generated else "full_dev_complete" if inferential_allowed else "incomplete_or_unverified"
    result = dict(schema_version=1, generated_at=datetime.now(timezone.utc).isoformat(),
                  scope="DEVELOPMENT-ONLY exploratory supplement after the original test results were already viewed",
                  status=status, execution_verified=complete, is_smoke=is_smoke,
                  real_generated_outcomes=actual_generated, recorded_outcomes=len(rows),
                  expected_outcomes=len(expected), missing_outcomes=missing, unexpected_outcomes=unexpected,
                  unique_prompts=len(prompts), unique_groups=len(set(prompt_groups.values())), repeats=repeats,
                  performance_available=performance_allowed, comparison_available=inferential_allowed,
                  issues=issues, summaries=summaries, per_run_summary=per_run_summary, bootstrap=bootstrap,
                  exploratory_top_by_all_outcome_mean=top_candidates,
                  selection_metric="mean points over ALL outcomes, with invalid and failed outcomes scored zero",
                  limitations=["The original test set has already been viewed; these are exploratory DEV results, not a new test-set improvement.",
                               "Validity is answer-sheet matching under the retained scoring rules, not independently verified factual accuracy.",
                               "Seven comparisons against direct are examined. The 95% intervals are unadjusted; selecting the best DEV mean introduces selection bias.",
                               "Mean valid points is descriptive only and must not be used for selection.",
                               "Group resampling handles identical prompt text but not all possible category/date dependence.",
                               "Metadata and hashes check internal consistency; they are not external attestations of execution."],
                  source_sha256={p.name: sha256(p) for p in (dev / "plan.json", dev / "manifest.json", dev / "evaluation.json", csv_path) if p.is_file()})
    with (analysis / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for s in summaries:
            writer.writerow(s)
    per_run_path = analysis / "per_run_summary.csv"
    if inferential_allowed:
        with per_run_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=PER_RUN_FIELDS)
            writer.writeheader()
            writer.writerows(per_run_summary)
    else:
        # Do not leave old full-run trends visible after a partial/smoke recheck.
        per_run_path.unlink(missing_ok=True)
    (analysis / "stats.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (analysis / "RESULTS_CN.md").write_text(render_chinese(result), encoding="utf-8")
    return result


def render_chinese(result):
    lines = ["# Part 2 开发集补测：核查与探索结果", "",
             "**范围：只使用开发集。原测试集结果此前已被查看，本次不能作为新的独立测试，也不能声称测试集提升。**", "",
             f"状态：`{result['status']}`。计划 {result['expected_outcomes']:,} 条，已记录 {result['recorded_outcomes']:,} 条；缺少 {result['missing_outcomes']:,} 条，额外 / 重复 {result['unexpected_outcomes']:,} 条。",
             f"题目 {result['unique_prompts']} 个，文本分组 {result['unique_groups']} 个，每题每条件 {result['repeats']} 次；有非 mock 原始生成文本的记录 {result['real_generated_outcomes']:,} 条。", ""]
    if result["issues"]:
        lines += ["## 尚未通过的检查", ""] + ["- " + x for x in result["issues"]] + ["", "存在上述异常，不能宣布最佳方案或给出完整比较结论。", ""]
    if result["is_smoke"]:
        lines += ["## 接口小试验", "", "这是 2 题 × 1 次 × 8 条件的接口检查，只用于确认调用、落盘、评分与汇总能否衔接。不输出效果排名或置信区间，也不据此判断哪种方法更好。", ""]
    elif not result["performance_available"]:
        lines += ["## 性能结果", "", "没有足够且可核查的真实生成结果，或数据包含 mock / 格式异常；本报告不输出性能数字。", ""]
    else:
        lines += ["## 汇总", "", "有效率是匹配保存答案表的比例，不等于事实准确率。无效与失败回答都计 0 分，平均分的分母包含全部已记录 outcome。有效答案均分只作解释，不用于选优。", ""]
        if not result["comparison_available"]:
            lines += ["以下仅描述已记录的部分数据，不作排名，也不计算比较置信区间。", ""]
        lines += ["| 条件 | 已记录 / 计划 | 表内有效率 | 全部回答平均分 | 有效答案均分 | 失败数 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for s in result["summaries"]:
            fmt = lambda key: f"{s[key]:.3f}" if s.get(key) is not None else "N/A"
            lines.append(f"| {s['label']} | {s['recorded_outcomes']} / {s['planned_outcomes']} | {fmt('valid_percent')}% | {fmt('mean_points')} | {fmt('mean_valid_points')} | {s['failed_outcomes']} |")
        lines.append("")
    if result["comparison_available"]:
        lines += ["## 相对 Direct 的探索性比较", "",
                  "先将每题的 5 次回答取平均，再按 group_id 成组重采样 10,000 次（seed=20261130）。每次抽中一组时保留该组全部题目，以抽中题目总数作分母；含两道题的重复文本组仍贡献两道题，避免误改成各组等权。所有条件使用相同的分组抽样。", "",
                  "下列为配对 percentile 95% 区间，7 个比较未作多重比较校正。区间包含 0 表示现有数据不足以区分两方法；区间不含 0 仍只是本次开发集上的探索证据。", "",
                  "| 条件 | 均分差 [95% CI] | 有效率差，百分点 [95% CI] |", "| --- | ---: | ---: |"]
        for s in result["summaries"]:
            if s["method"] == "direct":
                continue
            lines.append(f"| {s['label']} | {s['mean_points_difference_vs_direct']:+.3f} [{s['mean_points_diff_ci95_low']:+.3f}, {s['mean_points_diff_ci95_high']:+.3f}] | {s['valid_pp_difference_vs_direct']:+.3f} [{s['valid_pp_diff_ci95_low']:+.3f}, {s['valid_pp_diff_ci95_high']:+.3f}] |")
        top = "、".join(METHOD_LABELS[m] for m in result["exploratory_top_by_all_outcome_mean"])
        lines += ["", f"按全部回答平均分排序，本次开发集最高候选为：**{top}**。这只是探索候选，不是已被独立测试确认的赢家；应同时查看有效率变化与区间，不能只看有效答案均分。", ""]
        lines += ["## 相对本次重跑的 T=1.3 配置", "",
                  "以下将各条件与本次补测中的原 T=1.3 配置比较；均使用同一开发集和 5 次采样。这些只是描述性差值，未另计算置信区间，也不与原测试集成绩作差。", "",
                  "| 条件 | 全部回答均分差 | 有效率差，百分点 |", "| --- | ---: | ---: |"]
        for s in result["summaries"]:
            lines.append(f"| {s['label']} | {s['mean_points_difference_vs_prior_t1_3']:+.3f} | {s['valid_pp_difference_vs_prior_t1_3']:+.3f} |")
        lines += ["", "## 五次采样的描述性结果", "",
                  "每格为“全部回答均分 / 表内有效率”；每个 run 含相同的 475 道开发题。此表展示 5 次采样的波动，不另作显著性检验，也不能据此声称跨随机种子稳定。", "",
                  "| 条件 | Run 0 | Run 1 | Run 2 | Run 3 | Run 4 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for s in result["summaries"]:
            runs = [r for r in result["per_run_summary"] if r["method"] == s["method"]]
            cells = [f"{r['mean_points']:.3f} / {r['valid_percent']:.2f}%" for r in sorted(runs, key=lambda r: r["run"])]
            lines.append("| " + s["label"] + " | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## 解释边界", "", "- 原测试集不重新运行、不重新选参，也不把本次开发集数字写成新测试成绩。",
              "- 即便完整跑完，本次仍只有一个模型、一个后端和每题 5 次采样；不能推断其他模型或任意随机种子同样改善。",
              "- 开发集反复比较与按最高均分挑选会产生选择偏差；今后若需要确认结论，应使用事先保留的新数据。",
              "- 记录和哈希用于核对文件内部一致性，不是运行来源的第三方证明。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="补测结果根目录，其下必须有 dev/")
    args = parser.parse_args()
    result = audit_and_summarize(args.out.resolve())
    print(json.dumps({"status": result["status"], "analysis_dir": str(args.out.resolve() / "analysis"),
                      "performance_available": result["performance_available"],
                      "comparison_available": result["comparison_available"], "issues": result["issues"]}, ensure_ascii=False, indent=2))
    return 0 if result["execution_verified"] and result["real_generated_outcomes"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
