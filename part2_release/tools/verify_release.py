#!/usr/bin/env python3
"""Verify the fixed Part 2 release offline, using Python's standard library only.

This checks checksums, coverage, saved-score arithmetic and handoff projections.
It never imports the experiment code, loads a model, accesses the network, or
re-scores answers against an answer sheet. Saved bootstrap intervals are checked
for consistency between exports, not independently regenerated.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys


MAIN_DEV_METHODS = {
    'direct', 'uncommon', 'decoding_temperature_0.7',
    'decoding_temperature_1', 'decoding_temperature_1.3',
    'decoding_top_p_0.8', 'decoding_top_p_0.9', 'decoding_top_p_0.95',
    'decoding_min_p_0.02', 'decoding_min_p_0.05', 'decoding_min_p_0.1',
}
MAIN_TEST_METHODS = {'direct', 'uncommon', 'decoding_temperature_1.3'}
SUPPLEMENT_METHODS = {
    'direct', 'decoding_prior_t1_3', 'decoding_official_non_thinking',
    'decoding_minp_005_t1', 'decoding_minp_005_t1_1',
    'decoding_minp_002_t1_3', 'decoding_minp_005_t1_3',
    'decoding_topp_095_t1_3',
}
HANDOFF_FIELDS = ['prompt_id', 'model', 'method', 'run', 'answer']
REQUIRED_FIELDS = set(HANDOFF_FIELDS) | {
    'raw', 'stop_reason', 'input_tokens', 'output_tokens', 'error', 'outcome_id',
    'call_id', 'config_id', 'split', 'group_id', 'seed', 'latency_seconds',
    'status', 'failure_reason', 'is_mock', 'valid', 'tier', 'points',
    'matched', 'rule',
}
TIER_POINTS = {'krillion': 100, 'deepcut': 85, 'rare': 60,
               'schooler': 30, 'tooclever': 15, 'plankton': 10}
HEX64 = re.compile(r'[0-9a-f]{64}\Z')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    with path.open(encoding='utf-8-sig') as handle:
        value = json.load(handle)
    require(isinstance(value, dict), f'{path.name}: expected a JSON object')
    return value


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        require(fields and len(fields) == len(set(fields)),
                f'{path.name}: missing or duplicated CSV column')
        rows = list(reader)
    require(all(None not in row and all(v is not None for v in row.values())
                for row in rows), f'{path.name}: malformed CSV row')
    return rows, fields


def integer(value, context):
    require(not isinstance(value, bool), f'{context}: boolean is not an integer')
    try:
        result = int(value)
    except (ValueError, TypeError):
        raise ValueError(f'{context}: invalid integer') from None
    require(str(result) == str(value), f'{context}: noncanonical integer')
    return result


def boolean(value, context):
    if isinstance(value, bool):
        return value
    require(isinstance(value, str) and value.lower() in {'true', 'false'},
            f'{context}: expected true/false')
    return value.lower() == 'true'


def number(value, context):
    require(not isinstance(value, bool), f'{context}: boolean is not a number')
    try:
        result = float(value)
    except (ValueError, TypeError):
        raise ValueError(f'{context}: invalid number') from None
    require(math.isfinite(result), f'{context}: number must be finite')
    return result


def equal_number(observed, expected, context):
    observed = number(observed, context)
    require(math.isclose(observed, expected, rel_tol=1e-10, abs_tol=1e-8),
            f'{context}: expected {expected!r}, found {observed!r}')


def index_unique(rows, key, context):
    result = {}
    for row in rows:
        item = row[key]
        require(item not in result, f'{context}: duplicate {key} {item!r}')
        result[item] = row
    return result


def local_artifact(relative):
    """Explicit local-use artifacts; never exempts a checksummed file from hashing."""
    path = PurePosixPath(relative)
    parts, name = path.parts, path.name
    if '__pycache__' in parts or any(part.startswith('.venv') for part in parts):
        return True
    if 'models' in parts or name == '.DS_Store' or name == '.env' or name.startswith('.env.'):
        return True
    if re.search(r'\.py[cod]\Z', name) or name.endswith(('.lock', '.part')):
        return True
    for prefix in ('runtime/results', 'runtime/part2_dev_supplement/results',
                   'runtime/part2_dev_supplement/exports'):
        if relative == prefix or relative.startswith(prefix + '/'):
            return True
    for i in range(len(parts) - 2):
        if parts[i:i + 2] == ('data', 'raw') and parts[i + 2].startswith('krillion-answers_'):
            return True
        if parts[i:i + 2] == ('data', 'processed') and parts[i + 2] == '.part2_test_ledger.json':
            return True
    return False


def verify_checksums(root, strict_files=False):
    path = root / 'CHECKSUMS.sha256'
    require(path.is_file() and not path.is_symlink(), 'Missing regular CHECKSUMS.sha256')
    expected = {}
    for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        require(match, f'CHECKSUMS.sha256:{lineno}: expected SHA256, two spaces, path')
        checksum, relative = match.groups()
        parts = PurePosixPath(relative)
        require(not parts.is_absolute() and '..' not in parts.parts
                and str(parts) == relative and relative != 'CHECKSUMS.sha256',
                f'CHECKSUMS.sha256:{lineno}: unsafe or noncanonical path')
        require(relative not in expected, f'Duplicate checksum path: {relative}')
        expected[relative] = checksum
    require(expected, 'CHECKSUMS.sha256 is empty')
    # Check every listed file even when its name resembles an ignored local artifact.
    for relative, expected_hash in expected.items():
        file = root / relative
        require(not any((root / Path(*PurePosixPath(relative).parts[:i])).is_symlink()
                        for i in range(1, len(PurePosixPath(relative).parts) + 1)),
                'Checksummed paths must not traverse symlinks: ' + relative)
        require(file.is_file(), 'Missing checksummed file: ' + relative)
        require(sha256(file) == expected_hash, f'Checksum mismatch: {relative}')
    extra, ignored = [], []
    # Prune known local directories instead of walking a newly created virtualenv.
    for current, directories, filenames in os.walk(root, followlinks=False):
        directory = Path(current)
        for name in list(directories):
            item = directory / name
            relative = item.relative_to(root).as_posix()
            if not strict_files and local_artifact(relative):
                ignored.append(relative + '/')
                directories.remove(name)
            elif item.is_symlink():
                raise ValueError('Unexpected directory symlink: ' + relative)
        for name in filenames:
            item = directory / name
            relative = item.relative_to(root).as_posix()
            if relative == 'CHECKSUMS.sha256' or relative in expected:
                continue
            if not strict_files and local_artifact(relative):
                ignored.append(relative)
            else:
                extra.append(relative)
    require(not extra, 'Unlisted extra files: ' + ', '.join(sorted(extra)[:8]))
    return {'verified_files': len(expected), 'strict_files': strict_files,
            'ignored_local_entries': len(ignored), 'ignored_local_examples': sorted(ignored)[:8]}


def verify_benchmark(root):
    folder = root / 'runtime/data/processed'
    splits, _ = read_csv(folder / 'split_v2.csv')
    prompts, _ = read_csv(folder / 'prompts_v2.csv')
    meta = read_json(folder / 'benchmark_v2.json')
    split_index = index_unique(splits, 'prompt_id', 'benchmark split')
    prompt_index = index_unique(prompts, 'prompt_id', 'benchmark prompts')
    require(set(split_index) == set(prompt_index), 'Benchmark prompt/split IDs differ')
    groups = defaultdict(set)
    ids = {'dev': set(), 'test': set()}
    for pid, row in split_index.items():
        require(row['split'] in ids and row['group_id'], 'Invalid split or group ID')
        ids[row['split']].add(pid)
        groups[row['group_id']].add(row['split'])
    require(all(len(values) == 1 for values in groups.values()), 'Group crosses dev/test')
    require(len(ids['dev']) == 475 and len(ids['test']) == 476,
            'Benchmark must contain 475 dev and 476 test prompt IDs')
    require(meta.get('version') == 'v2' and meta.get('n_prompts') == 951
            and meta.get('n_dev') == 475 and meta.get('n_test') == 476
            and meta.get('n_groups') == len(groups) == 950,
            'Benchmark manifest counts disagree')
    return split_index, ids


def expected_config(method, supplement):
    if supplement:
        return 'direct_t1' if method == 'direct' else method.removeprefix('decoding_')
    return 'temperature_1' if method in {'direct', 'uncommon'} else method.removeprefix('decoding_')


def verify_evidence(root, relative, split_index, prompt_ids, methods, repeats,
                    seed, unique_calls, expected_failures, supplement=False):
    rows, fields = read_csv(root / relative)
    require(REQUIRED_FIELDS <= set(fields), f'{relative}: missing evidence columns')
    expected_n = len(prompt_ids) * repeats * len(methods)
    require(len(rows) == expected_n, f'{relative}: wrong row count')
    logical, outcomes = {}, set()
    calls = defaultdict(list)
    per_method = defaultdict(list)
    for row in rows:
        context = f'{relative} outcome {row.get("outcome_id", "?")[:12]}'
        pid, method = row['prompt_id'], row['method']
        run = integer(row['run'], context + ' run')
        require(pid in prompt_ids and method in methods and 0 <= run < repeats,
                context + ': unexpected prompt/method/run')
        require(row['model'] == 'open_mac', context + ': unexpected model')
        require(row['split'] == split_index[pid]['split']
                and row['group_id'] == split_index[pid]['group_id'],
                context + ': split/group differs from benchmark')
        require(row['config_id'] == expected_config(method, supplement),
                context + ': unexpected configuration ID')
        key = (pid, method, run)
        require(key not in logical, context + ': duplicate prompt/method/run')
        logical[key] = row
        require(HEX64.fullmatch(row['call_id']) and HEX64.fullmatch(row['outcome_id']),
                context + ': malformed call/outcome ID')
        require(row['outcome_id'] not in outcomes, context + ': duplicate outcome ID')
        outcomes.add(row['outcome_id'])
        spec = {name: row[name] for name in ['prompt_id', 'model', 'method', 'split',
                                            'group_id', 'config_id', 'call_id']}
        spec['run'] = run
        require(digest(spec) == row['outcome_id'], context + ': outcome ID hash mismatch')
        expected_seed = int(digest({'seed': seed, 'prompt_id': pid, 'run': run})[:8], 16) % (2**31)
        require(integer(row['seed'], context + ' seed') == expected_seed,
                context + ': seed does not match the fixed protocol')
        require(not boolean(row['is_mock'], context + ' mock'), context + ': mock evidence')
        require(row['status'] == 'ok', context + ': unexpected generation status')
        require(bool(row['raw']), context + ': missing raw generated text')
        require(number(row['latency_seconds'], context + ' latency') >= 0,
                context + ': negative latency')
        require(integer(row['input_tokens'], context + ' input tokens') > 0,
                context + ': invalid input tokens')
        out_tokens = integer(row['output_tokens'], context + ' output tokens')
        require(0 < out_tokens <= 64, context + ': output tokens outside protocol')
        valid = boolean(row['valid'], context + ' valid')
        points = integer(row['points'], context + ' points')
        if valid:
            require(row['tier'] in TIER_POINTS and points == TIER_POINTS[row['tier']]
                    and bool(row['answer']) and bool(row['matched']),
                    context + ': inconsistent valid score/tier')
        else:
            require(points == 0 and not row['tier'] and not row['matched'],
                    context + ': invalid answer received points or a tier')
        require(row['error'] == row['failure_reason'], context + ': error/failure disagree')
        if row['failure_reason']:
            require(row['failure_reason'] == 'truncated' and row['stop_reason'] == 'length'
                    and out_tokens == 64 and not valid and not row['answer'] and points == 0,
                    context + ': inconsistent truncation outcome')
        else:
            require(row['stop_reason'] == 'stop' and bool(row['answer']),
                    context + ': unexpected completion state')
        calls[row['call_id']].append(row)
        per_method[method].append(row)
    require(set(per_method) == methods, f'{relative}: missing method')
    require(len(logical) == expected_n and len(calls) == unique_calls,
            f'{relative}: logical/call coverage differs')
    for pid in prompt_ids:
        for method in methods:
            for run in range(repeats):
                require((pid, method, run) in logical, f'{relative}: missing expected row')
    shared = 0
    for group in calls.values():
        if len(group) == 1:
            continue
        require(not supplement and len(group) == 2
                and {r['method'] for r in group} == {'direct', 'decoding_temperature_1'},
                f'{relative}: unexpected shared call')
        left, right = group
        require(all(left[k] == right[k] for k in fields if k not in {'method', 'outcome_id'}),
                f'{relative}: shared baseline outputs differ')
        shared += 1
    require(shared == (950 if len(methods) == 11 else 0), f'{relative}: wrong shared-call count')
    failures = sum(bool(r['failure_reason']) for r in rows)
    require(failures == expected_failures, f'{relative}: unexpected failure count')
    return {'rows': rows, 'methods': per_method, 'calls': set(calls),
            'counts': {'outcomes': len(rows), 'prompts': len(prompt_ids),
                       'repeats': repeats, 'methods': len(methods),
                       'unique_calls': len(calls), 'failed_outcomes': failures}}


def aggregate(rows):
    n = len(rows)
    require(n > 0, 'Cannot aggregate empty evidence')
    valid = [r for r in rows if boolean(r['valid'], 'aggregate valid')]
    points = sum(integer(r['points'], 'aggregate points') for r in rows)
    calls = {r['call_id']: r for r in rows}
    return {'n': n, 'unique_prompts': len({r['prompt_id'] for r in rows}),
            'valid_count': len(valid), 'valid_rate': len(valid) / n,
            'valid_percent': 100 * len(valid) / n, 'mean_score': points / n,
            'mean_valid_points': points / len(valid) if valid else 0.0,
            'by_rule': sum(r['rule'] not in {'', 'exact'} for r in rows),
            'invalid_count': n - len(valid),
            'empty_answer_count': sum(not r['answer'] for r in rows),
            'failed_or_unsupported_outcomes': sum(bool(r['failure_reason']) for r in rows),
            'krillion_count': sum(r['tier'] == 'krillion' for r in rows),
            'unique_logical_calls': len(calls), 'attempted_logical_calls': len(calls),
            'generation_error_calls': 0, 'unsupported_calls': 0,
            'input_tokens_known_sum': sum(int(r['input_tokens']) for r in calls.values()),
            'input_tokens_total': sum(int(r['input_tokens']) for r in calls.values()),
            'input_tokens_unknown_calls': 0,
            'output_tokens_known_sum': sum(int(r['output_tokens']) for r in calls.values()),
            'output_tokens_total': sum(int(r['output_tokens']) for r in calls.values()),
            'output_tokens_unknown_calls': 0,
            'latency_seconds_known_sum': sum(float(r['latency_seconds']) for r in calls.values()),
            'latency_seconds_total': sum(float(r['latency_seconds']) for r in calls.values()),
            'latency_seconds_unknown_calls': 0}


def verify_main_summary(root, relative, evidence, split):
    rows, _ = read_csv(root / relative)
    saved = index_unique(rows, 'method', relative)
    require(set(saved) == set(evidence['methods']), relative + ': summary method set differs')
    for method, source in evidence['methods'].items():
        row = saved[method]
        require(row['model'] == 'open_mac' and row['split'] == split,
                relative + ': summary model/split differs')
        for field, expected in aggregate(source).items():
            require(field in row, relative + ': missing summary field ' + field)
            equal_number(row[field], expected, f'{relative} {method} {field}')


def supplement_metrics(rows):
    stats = aggregate(rows)
    return {'planned_outcomes': stats['n'], 'recorded_outcomes': stats['n'],
            'unique_prompts': stats['unique_prompts'], 'coverage_percent': 100.0,
            'real_generated_outcomes': stats['n'], 'mock_outcomes': 0,
            'failed_outcomes': stats['failed_or_unsupported_outcomes'],
            'invalid_outcomes': stats['invalid_count'], 'valid_count': stats['valid_count'],
            'valid_percent': stats['valid_percent'], 'mean_points': stats['mean_score'],
            'mean_valid_points': stats['mean_valid_points']}


def verify_supplement_summary(root, evidence):
    folder = root / 'reports/data'
    rows, _ = read_csv(folder / 'supplement_summary.csv')
    saved = index_unique(rows, 'method', 'supplement summary')
    stats = read_json(folder / 'supplement_stats.json')
    embedded = index_unique(stats['summaries'], 'method', 'supplement JSON summary')
    require(set(saved) == set(embedded) == set(evidence['methods']),
            'Supplement summary method sets differ')
    calculated = {m: supplement_metrics(r) for m, r in evidence['methods'].items()}
    for method, expected in calculated.items():
        for field, value in expected.items():
            equal_number(saved[method][field], value, f'supplement summary {method} {field}')
            equal_number(embedded[method][field], value, f'supplement JSON {method} {field}')
        for field, value in embedded[method].items():
            require(field in saved[method], 'Supplement CSV missing JSON field ' + field)
            if field in {'method', 'label'}:
                require(saved[method][field] == value, 'Supplement label differs')
            else:
                equal_number(saved[method][field], value, f'supplement CSV/JSON {method} {field}')
        for reference, suffix in [('direct', 'direct'), ('decoding_prior_t1_3', 'prior_t1_3')]:
            for metric, field in [('mean_points', 'mean_points_difference_vs_'),
                                  ('valid_percent', 'valid_pp_difference_vs_')]:
                equal_number(saved[method][field + suffix], expected[metric] - calculated[reference][metric],
                             f'supplement {method} difference versus {suffix}')
        rank = 1 + sum(x['mean_points'] > expected['mean_points'] for x in calculated.values())
        equal_number(saved[method]['exploratory_rank'], rank, 'supplement exploratory rank')
    per_run, _ = read_csv(folder / 'supplement_per_run.csv')
    require(len(per_run) == 40 and len(stats['per_run_summary']) == 40,
            'Supplement per-run tables must contain 8 x 5 rows')
    per_run_index = {}
    for row in per_run:
        key = (row['method'], integer(row['run'], 'per-run run'))
        require(key not in per_run_index, 'Duplicate supplement per-run row')
        per_run_index[key] = row
    json_runs = {}
    for row in stats['per_run_summary']:
        key = (row['method'], integer(row['run'], 'JSON per-run run'))
        require(key not in json_runs, 'Duplicate supplement JSON per-run row')
        json_runs[key] = row
    expected_keys = {(method, run) for method in SUPPLEMENT_METHODS for run in range(5)}
    require(set(per_run_index) == set(json_runs) == expected_keys,
            'Unexpected or missing supplement per-run row')
    for (method, run), saved_run in per_run_index.items():
        source = [r for r in evidence['methods'][method] if int(r['run']) == run]
        a = aggregate(source)
        mapping = {'n': 'n', 'valid_count': 'valid_count', 'valid_percent': 'valid_percent',
                   'mean_points': 'mean_score', 'failed_outcomes': 'failed_or_unsupported_outcomes'}
        for field, aggregate_field in mapping.items():
            equal_number(saved_run[field], a[aggregate_field], f'supplement {method} run {run} {field}')
            equal_number(json_runs[(method, run)][field], a[aggregate_field],
                         f'supplement JSON {method} run {run} {field}')
        require(saved_run['label'] == saved[method]['label'] == json_runs[(method, run)]['label'],
                'Supplement per-run labels differ')
    expected_meta = {'real_generated_outcomes': 19000, 'recorded_outcomes': 19000,
                     'expected_outcomes': 19000, 'missing_outcomes': 0,
                     'unexpected_outcomes': 0, 'unique_prompts': 475,
                     'unique_groups': 474, 'repeats': 5}
    for field, value in expected_meta.items():
        equal_number(stats[field], value, 'supplement stats ' + field)
    require(stats['status'] == 'full_dev_complete' and stats['execution_verified'] is True
            and stats['is_smoke'] is False and stats['performance_available'] is True
            and stats['comparison_available'] is True and not stats['issues'],
            'Supplement completion flags differ')
    bootstrap = stats['bootstrap']
    require(bootstrap['replicates'] == 10000 and bootstrap['seed'] == 20261130
            and bootstrap['prompts'] == 475 and bootstrap['clusters'] == 474,
            'Supplement bootstrap metadata differs')
    intervals = bootstrap['intervals']
    require(set(intervals) == SUPPLEMENT_METHODS, 'Bootstrap methods differ')
    ci_map = {'mean_points_ci95': 'mean_points_ci95',
              'valid_percent_ci95': 'valid_percent_ci95',
              'mean_points_diff_ci95': 'mean_points_diff_ci95',
              'valid_pp_diff_ci95': 'valid_pp_diff_ci95'}
    for method, interval in intervals.items():
        for source_key, dest_key in ci_map.items():
            values = interval[source_key]
            require(isinstance(values, list) and len(values) == 2
                    and number(values[0], 'CI low') <= number(values[1], 'CI high'),
                    'Malformed bootstrap interval')
            for side, value in zip(['low', 'high'], values):
                equal_number(saved[method][dest_key + '_' + side], value,
                             f'supplement CI consistency {method} {dest_key} {side}')


def verify_handoff(root, relative, evidence):
    rows, fields = read_csv(root / relative)
    require(fields == HANDOFF_FIELDS, relative + ': handoff must have exactly five required columns')
    require(len(rows) == len(evidence['rows']), relative + ': handoff row count differs')
    expected = Counter(tuple(r[k] for k in HANDOFF_FIELDS) for r in evidence['rows'])
    actual = Counter(tuple(r[k] for k in HANDOFF_FIELDS) for r in rows)
    require(actual == expected, relative + ': handoff is not the exact scored-evidence projection')


def verify_frozen_baselines(root, dev, test, split_index):
    frozen = read_json(root / 'handoff/frozen_baselines.json')
    require(frozen.get('schema_version') == 1 and frozen.get('runs') == 2
            and frozen.get('seed') == 0, 'Frozen baseline repeats/seed differ')
    require(frozen.get('original_freeze_sha256') ==
            '89d91d14f1309f29b211b9272f0a841cdcca9ef5ee58fab22dd1d98836f5ccf8',
            'Original freeze provenance SHA differs')
    require(frozen.get('export_kind') ==
            'read-only projection of the original freeze; not accepted as a resumable frozen artifact',
            'Frozen baseline projection label differs')
    runtime = root / 'runtime'
    meta = read_json(runtime / 'data/processed/benchmark_v2.json')
    names = ['data/processed/benchmark_v2.json', 'data/processed/prompts_v2.csv',
             'data/processed/split_v2.csv', 'scripts/common.py', 'scripts/score.py',
             'scripts/run_opus.py']
    files = {name: sha256(runtime / name) for name in names}
    files['data/raw/' + meta['snapshot']] = meta['snapshot_sha256']
    require(digest(files) == frozen['data_fingerprint'] ==
            'a284e51f128ed7d9f71e5f3e47999416925b9c419ccdef36e714284992c41c14',
            'Frozen benchmark fingerprint does not match packaged data/scorer')
    prompts, _ = read_csv(runtime / 'data/processed/prompts_v2.csv')
    test_prompts = [{**row, **split_index[row['prompt_id']]}
                    for row in prompts if split_index[row['prompt_id']]['split'] == 'test']
    require(digest(test_prompts) == frozen['test_prompt_hash'], 'Frozen test prompt hash differs')
    for name, checksum in frozen['source_hashes'].items():
        path = PurePosixPath(name)
        require(not path.is_absolute() and '..' not in path.parts,
                'Unsafe frozen source path')
        require(sha256(runtime / name) == checksum, 'Frozen source differs: ' + name)
    models = read_json(runtime / 'configs/part2/model_mac.json')['models']
    require(models == frozen['original_models'] == frozen['pinned_models']
            and len(models) == 1, 'Frozen model configuration differs')
    model = models[0]
    require(model['id'] == 'open_mac' and model['backend'] == 'mlx'
            and model['model'] == 'Qwen/Qwen3-8B-MLX-4bit'
            and model['revision'] == '383413e909f3bc5303ce195ebbdf0339c5a1a2a3'
            and model['chat_template_kwargs'] == {'enable_thinking': False},
            'Frozen model/revision/template differs')
    protocol = read_json(runtime / 'configs/part2/protocol_full.json')
    selected = frozen['selected']['open_mac']
    decoding = selected['decoding']
    expected = {'temperature': 1.3, 'top_p': 1.0, 'min_p': 0.0,
                'max_new_tokens': 64, 'do_sample': True, 'top_k': 0,
                'repetition_penalty': 1.0, 'config_id': 'temperature_1.3',
                'family': 'temperature'}
    require(decoding == expected and expected in protocol['decoding_grid'],
            'Frozen selected decoding is not original T=1.3')
    candidates = [(method, aggregate(rows)) for method, rows in dev['methods'].items()
                  if method.startswith('decoding_')]
    best, best_stats = min(candidates, key=lambda item:
                          (-item[1]['mean_score'], -item[1]['valid_rate'],
                           item[0].removeprefix('decoding_')))
    require(best == 'decoding_' + decoding['config_id'],
            'Frozen choice does not follow original development selection rule')
    selection = selected['decoding_selection']
    require(selection['config_id'] == decoding['config_id'], 'Selection config ID differs')
    for field, value in [('mean_points', best_stats['mean_score']),
                         ('validity_rate', best_stats['valid_rate']), ('n', best_stats['n'])]:
        equal_number(selection[field], value, 'Frozen selection ' + field)
    # Cross-check actual public test-call parameters, rather than inferring them
    # solely from method names. source_record_sha256 is provenance, not a hash
    # of the field-reduced public record and is intentionally not reinterpreted.
    call_rows = {}
    with gzip.open(root / 'evidence/main/test/calls.public.jsonl.gz', 'rt', encoding='utf-8') as handle:
        for line in handle:
            require(bool(line.strip()), 'Blank line in public test calls')
            row = json.loads(line)
            require(row['call_id'] not in call_rows, 'Duplicate public test call')
            call_rows[row['call_id']] = row
    require(set(call_rows) == test['calls'], 'Public test calls do not cover test evidence')
    frozen_at = datetime.fromisoformat(frozen['created_at'])
    require(frozen_at.tzinfo is not None, 'Freeze timestamp lacks timezone')
    control_fields = ['temperature', 'top_p', 'min_p', 'max_new_tokens',
                      'do_sample', 'top_k', 'repetition_penalty']
    for outcome in test['rows']:
        call = call_rows[outcome['call_id']]
        expected_cfg = decoding if outcome['method'].startswith('decoding_') else protocol['reference']
        require(call['decoding'] == expected_cfg,
                'Actual test decoding differs from frozen choice/reference')
        require(all(call['effective_params'][key] == expected_cfg[key] for key in control_fields),
                'Effective test sampling differs from frozen requested parameters')
        require(call['backend'] == 'mlx' and call['is_mock'] is False
                and call['model_id'] == outcome['model'] and call['split'] == 'test'
                and call['prompt_id'] == outcome['prompt_id'] and call['run'] == int(outcome['run'])
                and call['seed'] == int(outcome['seed']) and call['raw_text'] == outcome['raw'],
                'Public test call identity/output differs from CSV')
        created = datetime.fromisoformat(call['created_at'])
        require(created.tzinfo is not None and created > frozen_at,
                'Test call did not follow original freeze timestamp')


def verify(root, strict_files=False):
    file_check = verify_checksums(root, strict_files)
    read_json(root / 'provenance.json')
    split_index, ids = verify_benchmark(root)
    dev = verify_evidence(root, 'evidence/main/dev/results_scored.csv', split_index,
                          ids['dev'], MAIN_DEV_METHODS, 2, 0, 9500, 1)
    test = verify_evidence(root, 'evidence/main/test/results_scored.csv', split_index,
                           ids['test'], MAIN_TEST_METHODS, 2, 0, 2856, 0)
    supplement = verify_evidence(root, 'evidence/supplement/dev/results_scored.csv', split_index,
                                 ids['dev'], SUPPLEMENT_METHODS, 5, 20261130, 19000, 11, True)
    require(dev['calls'].isdisjoint(test['calls']) and dev['calls'].isdisjoint(supplement['calls'])
            and test['calls'].isdisjoint(supplement['calls']), 'Call IDs overlap between experiments')
    verify_main_summary(root, 'reports/data/main_dev_summary.csv', dev, 'dev')
    verify_main_summary(root, 'reports/data/main_test_summary.csv', test, 'test')
    verify_supplement_summary(root, supplement)
    verify_handoff(root, 'handoff/baseline_dev.csv', dev)
    verify_handoff(root, 'handoff/baseline_test.csv', test)
    verify_frozen_baselines(root, dev, test, split_index)
    return {'status': 'passed', 'file_check': file_check,
            'main_dev': dev['counts'], 'main_test': test['counts'],
            'supplement_dev': supplement['counts'],
            'scope': 'Checksums, coverage, saved-score arithmetic, saved-CI consistency, handoff projections, and frozen test parameters.',
            'not_performed': ['model inference', 'network access', 'answer-sheet re-scoring',
                              'independent bootstrap regeneration']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1],
                        help='Release root containing CHECKSUMS.sha256 (default: parent of tools).')
    parser.add_argument('--strict-files', action='store_true',
                        help='Reject every unlisted file, including local caches/results/environments.')
    args = parser.parse_args(argv)
    try:
        result = verify(args.root.resolve(), strict_files=args.strict_files)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({'status': 'failed', 'error': str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
