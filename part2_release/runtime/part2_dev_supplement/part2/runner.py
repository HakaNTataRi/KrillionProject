"""Role B execution on A's benchmark: exact prompts, durable calls, dev-only selection.

The local test ledger prevents accidental rerolls; it is not a security boundary
against deliberately editing research records. No accepted answers enter a call.
"""
from __future__ import annotations

import copy
import csv
import datetime as dt
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time
from collections import defaultdict

from krillion_part2.backends import GenerationError, validate_decoding
from . import benchmark
from .backends import build_backend, load_models, unsupported_reason

API_BACKENDS = {'anthropic', 'openai_compatible'}
FILES = ('calls.jsonl', 'attempts.jsonl', 'attempt_results.jsonl', 'results.csv')
RESULT_FIELDS = ['prompt_id', 'model', 'method', 'run', 'answer', 'raw', 'stop_reason',
                 'input_tokens', 'output_tokens', 'error', 'outcome_id', 'call_id',
                 'config_id', 'split', 'group_id', 'seed', 'latency_seconds',
                 'status', 'failure_reason', 'is_mock']


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        target.flush(); os.fsync(target.fileno())
    temp.replace(path)


def append(path, row):
    with Path(path).open('a', encoding='utf-8') as target:
        target.write(canonical(row) + '\n'); target.flush(); os.fsync(target.fileno())


def rows(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()] if path.exists() else []


def csv_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as source:
        return list(csv.DictReader(source))


def source_hashes(root):
    names = ['part2/runner.py', 'part2/benchmark.py', 'part2/backends.py',
             'krillion_part2/backends.py', 'krillion_part2/core.py',
             'krillion_part2/mlx_backend.py', 'krillion_part2/gguf_backend.py',
             'scripts/common.py', 'scripts/score.py', 'scripts/run_opus.py']
    return {name: sha(Path(root) / name) for name in names}


def _protocol(path):
    value = read(path)
    if type(value.get('repeats')) is not int or not 1 <= value['repeats'] <= 100:
        raise ValueError('Protocol repeats must be between 1 and 100.')
    if type(value.get('max_tokens')) is not int or value['max_tokens'] < 1:
        raise ValueError('Protocol max_tokens must be positive.')
    supplement = value.get('supplement_dev_only', False)
    if type(supplement) is not bool: raise ValueError('supplement_dev_only must be boolean.')
    configs = value.get('decoding_grid', [])
    if not configs or not isinstance(value.get('reference'), dict):
        raise ValueError('Explicit decoding_grid and reference required.')
    for cfg in [*configs, value['reference']]:
        validate_decoding(cfg)
        if not cfg.get('config_id') or cfg.get('do_sample') is not True or cfg.get('top_k') not in ({0, 20} if supplement else {0}) or cfg.get('repetition_penalty') != 1:
            raise ValueError('Named sampling configurations with neutral top_k/repetition penalty required.')
    if len({c['config_id'] for c in configs}) != len(configs):
        raise ValueError('Decoding config IDs must be unique.')
    return value


def _controls(cfg):
    return {k: v for k, v in cfg.items() if k not in {'config_id', 'family'}}


def _runtime_identity(runtime):
    # Locations/download paths may change; checkpoint, templates and measured
    # hardware/runtime settings must stay identical within an experiment.
    ignored = {'model_path', 'cache_dir', 'snapshot_path', 'load_seconds', 'warning'}
    return {k: v for k, v in runtime.items() if k not in ignored}


def _model_binding(cfg, runtime):
    return {key: runtime.get(key, cfg.get(key)) for key in
            ['backend', 'model', 'model_sha256', 'resolved_revision', 'endpoint']} | {
                'revision': runtime.get('resolved_revision', cfg.get('revision'))}


def _check_frozen(frozen, bundle, models, protocol, root):
    if frozen.get('schema_version') != 1 or frozen.get('data_fingerprint') != bundle['fingerprint']:
        raise ValueError('Frozen benchmark identity does not match.')
    if frozen.get('source_hashes') != source_hashes(root) or frozen.get('protocol') != protocol:
        raise ValueError('Code or protocol changed after freezing.')
    if frozen.get('original_models') != models:
        raise ValueError('Model configurations changed after freezing.')
    if frozen.get('test_prompt_hash') != digest([p for p in bundle['prompts'] if p['split'] == 'test']):
        raise ValueError('Test prompts changed after freezing.')


def plan(root, models_path, protocol_path, stage='dev', frozen_path=None,
         limit=None, runs=None, seed=0, pilot=False):
    """Plan without loading weights, answer sheets, or making an API request."""
    root = Path(root).resolve()
    if stage not in {'dev', 'test'}: raise ValueError('stage must be dev or test.')
    if type(seed) is not int: raise ValueError('seed must be an integer.')
    if limit is not None and (type(limit) is not int or limit < 1): raise ValueError('limit must be positive.')
    protocol = _protocol(protocol_path)
    if protocol.get('supplement_dev_only'):
        if stage != 'dev' or frozen_path is not None:
            raise ValueError('Supplement is dev-only: test and frozen protocols are forbidden.')
        pilot = True  # Never eligible to freeze or execute test.
    bundle = benchmark.load_benchmark(root, version=protocol.get('benchmark_version', 'v2'), require_raw=False)
    original_models = load_models(models_path)
    models = copy.deepcopy(original_models)
    frozen = None
    if stage == 'test':
        if pilot or limit is not None: raise ValueError('Final test cannot be a pilot or limited subset.')
        if frozen_path is None: raise ValueError('Final test requires frozen development settings.')
        frozen = read(frozen_path); _check_frozen(frozen, bundle, models, protocol, root)
        if runs is not None and runs != frozen['runs']: raise ValueError('Test runs must match frozen repeats.')
        if seed != frozen['seed']: raise ValueError('Test seed must match frozen seed.')
        runs = frozen['runs']; models = copy.deepcopy(frozen['pinned_models'])
    runs = protocol['repeats'] if runs is None else runs
    if type(runs) is not int or not 1 <= runs <= 100: raise ValueError('runs must be between 1 and 100.')
    prompts = sorted((p for p in bundle['prompts'] if p['split'] == stage), key=lambda p: p['prompt_id'])
    if limit is not None:
        ids = sorted(random.Random(seed).sample([p['prompt_id'] for p in prompts], min(limit, len(prompts))))
        prompts = [p for p in prompts if p['prompt_id'] in set(ids)]
        pilot = True  # Any explicitly limited dev run is exploratory.
    if not prompts: raise ValueError('No prompts for this stage.')
    calls, outcomes, unsupported_settings = [], [], []
    for model in models:
        decoding = protocol['decoding_grid'] if stage == 'dev' else ([frozen['selected'][model['id']]['decoding']] if frozen['selected'][model['id']]['decoding'] else [])
        reference = copy.deepcopy(protocol['reference'])
        if model['backend'] == 'anthropic':
            reference.update(config_id='api_default_' + model.get('effort', 'low'), family='api_default')
        for prompt in prompts:
            for rep in range(runs):
                existing = {}
                sample_seed = int(digest({'seed': seed, 'prompt_id': prompt['prompt_id'], 'run': rep})[:8], 16) % (2**31)
                methods = [(f"decoding_{c['config_id']}", c) for c in decoding] + [('direct', reference)]
                if not protocol.get('supplement_dev_only'): methods.append(('uncommon', reference))
                for method, cfg in methods:
                    cfg = copy.deepcopy(cfg)
                    cfg['max_new_tokens'] = model.get('max_new_tokens', protocol['max_tokens'])
                    reason = unsupported_reason(model, cfg)
                    if reason and not any(s['model'] == model['id'] and s['method'] == method for s in unsupported_settings):
                        unsupported_settings.append({'model': model['id'], 'method': method, 'config_id': cfg['config_id'], 'reason': reason})
                    messages = benchmark.direct_messages(prompt, uncommon=method == 'uncommon', root=root)
                    key = digest({'controls': _controls(cfg), 'messages': messages, 'unsupported_reason': reason})
                    cid = existing.get(key)
                    if cid is None:
                        desc = {'model_id': model['id'], 'backend': model['backend'], 'prompt_id': prompt['prompt_id'],
                                'split': stage, 'group_id': prompt.get('group_id', prompt['prompt_id']),
                                'run': rep, 'seed': sample_seed, 'decoding': cfg, 'messages': messages,
                                'unsupported_reason': reason, 'is_mock': model['backend'] == 'mock'}
                        desc['call_id'] = digest({'data': bundle['fingerprint'], 'model': model, 'call': desc})
                        cid = desc['call_id']; calls.append(desc); existing[key] = cid
                    outcome = {'prompt_id': prompt['prompt_id'], 'model': model['id'], 'method': method,
                               'run': rep, 'split': stage, 'group_id': prompt.get('group_id', prompt['prompt_id']),
                               'config_id': cfg['config_id'], 'call_id': cid}
                    outcome['outcome_id'] = digest(outcome)
                    if not reason: outcomes.append(outcome)
    supported = [c for c in calls if not c['unsupported_reason']]
    api = [c for c in supported if c['backend'] in API_BACKENDS]
    value = {'schema_version': 1, 'root': str(root), 'stage': stage, 'pilot': bool(pilot),
             'runs': runs, 'seed': seed, 'limit': limit, 'protocol': protocol,
             'models': models, 'original_models': original_models, 'prompts': prompts,
             'dataset': {'version': protocol.get('benchmark_version', 'v2'), 'fingerprint': bundle['fingerprint'],
                         'files': bundle['files'], 'manifest': bundle['manifest']},
             'calls': calls, 'expected_outcomes': outcomes, 'unsupported_settings': unsupported_settings, 'source_hashes': source_hashes(root),
             'frozen_path': str(Path(frozen_path).resolve()) if frozen_path else None,
             'frozen_sha': sha(frozen_path) if frozen_path else None,
             'budget': {'logical_calls': len(calls), 'generation_call_upper_bound': len(supported),
                        'unsupported_calls': len(calls) - len(supported), 'api_call_upper_bound': len(api),
                        'attempt_upper_bound': 3 * len(supported), 'api_attempt_upper_bound': 3 * len(api),
                        'output_token_upper_bound': sum(c['decoding']['max_new_tokens'] for c in supported),
                        'output_token_attempt_upper_bound': 3 * sum(c['decoding']['max_new_tokens'] for c in supported),
                        'input_tokens': 'unknown until tokenization/provider usage', 'money_cost': 'not estimated'}}
    value['plan_id'] = digest(value)
    return value


def _validate_plan(value):
    if value.get('plan_id') != digest({k: v for k, v in value.items() if k != 'plan_id'}):
        raise ValueError('Plan content hash mismatch.')
    if value['source_hashes'] != source_hashes(value['root']): raise ValueError('Code changed since planning.')
    bundle = benchmark.load_benchmark(value['root'], version=value['dataset']['version'], require_raw=False)
    if bundle['fingerprint'] != value['dataset']['fingerprint']: raise ValueError('Benchmark changed since planning.')
    if value['protocol'].get('supplement_dev_only') and (value['stage'] != 'dev' or not value['pilot']):
        raise ValueError('Supplement plans must remain dev-only and ineligible for freeze.')
    if value['stage'] == 'test':
        if sha(value['frozen_path']) != value['frozen_sha']: raise ValueError('Frozen file changed.')
        _check_frozen(read(value['frozen_path']), bundle, value['original_models'], value['protocol'], value['root'])


def _register_test(value, out):
    if value['stage'] != 'test': return
    path = Path(value['root']) / 'data/processed/.part2_test_ledger.json'
    lock = path.with_suffix('.lock')
    try: fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc: raise ValueError('Test ledger registration is locked.') from exc
    os.close(fd)
    try:
        ledger = read(path) if path.exists() else {'schema_version': 1, 'registrations': {}}
        frozen = read(value['frozen_path'])
        for model in value['models']:
            key = digest({'data': value['dataset']['fingerprint'], 'model': _model_binding(model, frozen['runtime_by_model'][model['id']])})
            entry = {'plan_id': value['plan_id'], 'out_dir': str(out), 'frozen_sha': value['frozen_sha']}
            previous = ledger['registrations'].get(key)
            if previous and any(previous.get(k) != v for k, v in entry.items()):
                raise ValueError('Final test already registered for this benchmark/model; resume the original output directory.')
            ledger['registrations'][key] = previous or {**entry, 'registered_at': now()}
        write(path, ledger)
    finally: lock.unlink(missing_ok=True)


def _verify_record(row, descriptors):
    cid = row.get('call_id')
    if cid not in descriptors or row.get('seed') != descriptors[cid]['seed']:
        raise ValueError('Unplanned saved call or seed mismatch.')
    if row.get('record_sha256') != digest({k: v for k, v in row.items() if k != 'record_sha256'}):
        raise ValueError('Saved call record hash mismatch.')


def _new_record(desc, created_at=None):
    return {**{k: v for k, v in desc.items() if k not in {'messages', 'unsupported_reason'}},
            'created_at': created_at or now(), 'status': 'ok', 'raw_text': '', 'input_tokens': None,
            'output_tokens': None, 'latency_seconds': None, 'finish_reason': None,
            'backend_metadata': {}, 'effective_params': {}, 'attempt_count': 0, 'error': None, 'fatal': False}


def _persist(out, rec):
    rec['record_sha256'] = digest({k: v for k, v in rec.items() if k != 'record_sha256'})
    write(out / 'calls_cache' / (rec['call_id'] + '.json'), rec)
    append(out / 'calls.jsonl', rec)


def _result(spec, call, root):
    failure = call.get('error') or ''
    if call['status'] != 'ok': failure = failure or 'generation_' + call['status']
    elif call.get('finish_reason') in {'length', 'max_tokens', 'max_new_tokens'}: failure = 'truncated'
    elif call['backend'] == 'anthropic' and call.get('backend_metadata', {}).get('stop_reason', call.get('finish_reason')) != 'end_turn': failure = call.get('backend_metadata', {}).get('stop_reason', call.get('finish_reason')) or 'missing_stop_reason'
    elif call.get('finish_reason') in {'content_filter', 'refusal', 'tool_calls', 'function_call'}: failure = call['finish_reason']
    answer = '' if failure else benchmark.clean_answer(call['raw_text'], root=root)
    if not answer and not failure: failure = 'empty_answer'
    return {**spec, 'answer': answer, 'raw': call['raw_text'], 'stop_reason': call.get('backend_metadata', {}).get('stop_reason', call.get('finish_reason')),
            'input_tokens': call.get('input_tokens'), 'output_tokens': call.get('output_tokens'),
            'error': failure, 'failure_reason': failure, 'status': call['status'],
            'seed': call['seed'], 'latency_seconds': call.get('latency_seconds'), 'is_mock': call['is_mock']}


def _write_results(value, out, calls):
    temp = out / 'results.csv.tmp'
    with temp.open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=RESULT_FIELDS); writer.writeheader()
        writer.writerows(_result(spec, calls[spec['call_id']], value['root']) for spec in value['expected_outcomes'])
        target.flush(); os.fsync(target.fileno())
    temp.replace(out / 'results.csv')


def _check_complete(out, value, manifest):
    if manifest.get('execution_status') != 'complete' or manifest.get('plan_id') != value['plan_id']:
        raise ValueError('Run is not complete.')
    if set(manifest.get('hashes', {})) != set(FILES) or any(sha(out / name) != manifest['hashes'][name] for name in FILES):
        raise ValueError('Completed evidence is missing or changed.')
    observed = csv_rows(out / 'results.csv')
    expected_ids = {r['outcome_id'] for r in value['expected_outcomes']}
    if len(observed) != len(expected_ids) or {r['outcome_id'] for r in observed} != expected_ids:
        raise ValueError('Completed result coverage is incomplete or duplicated.')


def run(value, out_dir, backend_factory=None, api_call_cap=None, progress=print, stop_requested=None):
    """Execute serially; only known transient failures may retry (three total)."""
    if api_call_cap is not None and (type(api_call_cap) is not int or api_call_cap < 0):
        raise ValueError('API call cap must be a nonnegative integer.')
    if any(c['backend'] in API_BACKENDS and not c['unsupported_reason'] for c in value['calls']) and api_call_cap is None:
        raise ValueError('API execution requires an explicit api_call_cap; planning makes no requests.')
    _validate_plan(value)
    out = Path(out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    locks = []
    try:
        for path in [out / '.run.lock', out.parent / '.part2_execution.lock']:
            try: fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError as exc: raise ValueError('Experiment is locked; confirm the previous process stopped before handling the lock.') from exc
            os.write(fd, str(os.getpid()).encode()); os.close(fd); locks.append(path)
        if (out / 'plan.json').exists():
            if read(out / 'plan.json') != value: raise ValueError('Output directory belongs to a different plan.')
            manifest = read(out / 'manifest.json')
        else:
            write(out / 'plan.json', value)
            manifest = {'schema_version': 1, 'plan_id': value['plan_id'], 'stage': value['stage'],
                        'pilot': value['pilot'], 'created_at': now(), 'execution_status': 'planned',
                        'expected_calls': len(value['calls']), 'expected_outcomes': len(value['expected_outcomes']),
                        'runtime_by_model': {}, 'hashes': {}}
            write(out / 'manifest.json', manifest)
        if manifest['execution_status'] == 'complete':
            _check_complete(out, value, manifest)
            return {'out_dir': str(out), 'stage': value['stage'], 'complete': True, 'reused': True,
                    'calls': manifest['completed_calls'], 'outcomes': manifest['completed_outcomes']}
        _register_test(value, out)
        (out / 'calls_cache').mkdir(exist_ok=True)
        for name in FILES[:-1]: (out / name).touch(exist_ok=True)
        descriptors = {c['call_id']: c for c in value['calls']}; saved = {}
        for row in rows(out / 'calls.jsonl'):
            _verify_record(row, descriptors)
            if row['call_id'] in saved: raise ValueError('Duplicate saved call ID.')
            saved[row['call_id']] = row
        for cid in descriptors.keys() - saved.keys():
            cache = out / 'calls_cache' / (cid + '.json')
            if cache.exists():
                rec = read(cache); _verify_record(rec, descriptors)
                if rec['call_id'] != cid: raise ValueError('Wrong cached call ID.')
                append(out / 'calls.jsonl', rec); saved[cid] = rec
        starts, finishes = rows(out / 'attempts.jsonl'), rows(out / 'attempt_results.jsonl')
        finish_by_id = {a['attempt_id']: a for a in finishes}; by_call = defaultdict(list)
        if len(finish_by_id) != len(finishes) or len({a['attempt_id'] for a in starts}) != len(starts): raise ValueError('Duplicate attempt IDs.')
        if set(finish_by_id) - {a['attempt_id'] for a in starts}: raise ValueError('Attempt finish without start.')
        for attempt in starts:
            if attempt['call_id'] not in descriptors: raise ValueError('Unplanned attempt.')
            by_call[attempt['call_id']].append(attempt)
        retry_state = {}
        for cid, prior in by_call.items():
            if [a['attempt'] for a in prior] != list(range(1, len(prior) + 1)) or len(prior) > 3: raise ValueError('Invalid attempt sequence.')
            if cid in saved: continue
            done = [finish_by_id.get(a['attempt_id']) for a in prior]
            if any(a is None or a['status'] != 'error' for a in done):
                raise ValueError('Interrupted generation is uncertain without a durable response; no automatic reroll.')
            last = done[-1]
            elapsed = sum(a.get('elapsed_seconds', 0) for a in done)
            if last.get('retryable') and not last.get('fatal') and len(prior) < 3:
                retry_state[cid] = {'used': len(prior), 'elapsed': elapsed, 'created_at': prior[0]['at']}
            else:
                rec = _new_record(descriptors[cid], prior[0]['at'])
                rec.update(status='error', error=last['error'], fatal=last.get('fatal', False), attempt_count=len(prior), latency_seconds=elapsed)
                _persist(out, rec); saved[cid] = rec
        if any(r.get('fatal') for r in saved.values()): raise GenerationError('Saved fatal backend error blocks this run; inspect configuration.', fatal=True)
        manifest['execution_status'] = 'running'; write(out / 'manifest.json', manifest)
        # All immediate stage directories share one cap, including pilots and
        # known-started uncertain attempts. Parent lock makes this count serial.
        attempt_paths = set(out.parent.glob('*/attempts.jsonl')) | {out / 'attempts.jsonl'}
        api_attempts = sum(a.get('backend') in API_BACKENDS for path in attempt_paths for a in rows(path))
        factory = backend_factory or build_backend
        for model in value['models']:
            pending = [c for c in value['calls'] if c['model_id'] == model['id'] and c['call_id'] not in saved]
            if not pending: continue
            backend = None
            if any(not c['unsupported_reason'] for c in pending):
                cfg = copy.deepcopy(model)
                if cfg.get('model_path') and not Path(cfg['model_path']).is_absolute(): cfg['model_path'] = str(Path(value['root']) / cfg['model_path'])
                backend = factory(cfg)
                if callable(getattr(backend, 'preflight', None)): backend.preflight()
                runtime = backend.describe(); previous = manifest['runtime_by_model'].get(model['id'])
                if previous and _runtime_identity(previous) != _runtime_identity(runtime): raise ValueError('Resolved model or runtime changed during resume.')
                if value['stage'] == 'test' and _runtime_identity(read(value['frozen_path'])['runtime_by_model'][model['id']]) != _runtime_identity(runtime): raise ValueError('Test runtime differs from frozen development runtime.')
                manifest['runtime_by_model'][model['id']] = runtime; write(out / 'manifest.json', manifest)
            for desc in pending:
                if stop_requested and stop_requested():
                    manifest['execution_status'] = 'paused'; write(out / 'manifest.json', manifest)
                    raise KeyboardInterrupt('Paused safely between calls; rerun the same command to resume.')
                prior = retry_state.get(desc['call_id'], {'used': 0, 'elapsed': 0.0, 'created_at': None})
                rec = _new_record(desc, prior['created_at'])
                if desc['unsupported_reason']: rec.update(status='unsupported', error=desc['unsupported_reason'])
                else:
                    elapsed = prior['elapsed']
                    for attempt in range(prior['used'] + 1, 4):
                        if desc['backend'] in API_BACKENDS:
                            if api_attempts >= api_call_cap: raise ValueError('API attempt cap reached; completed evidence retained. Resume with a deliberate larger cap if needed.')
                            api_attempts += 1
                        started = now(); aid = digest({'call_id': desc['call_id'], 'attempt': attempt, 'at': started})
                        attempt_row = {'attempt_id': aid, 'call_id': desc['call_id'], 'model_id': model['id'], 'backend': desc['backend'], 'attempt': attempt}
                        append(out / 'attempts.jsonl', {**attempt_row, 'status': 'started', 'at': started})
                        began = time.perf_counter(); rec['attempt_count'] = attempt
                        try:
                            response = backend.generate(desc['messages'], desc['decoding'], desc['seed'])
                            if not isinstance(response, dict) or not isinstance(response.get('raw_text'), str): raise GenerationError('Backend returned no text.', fatal=True)
                        except GenerationError as exc:
                            duration = time.perf_counter() - began; elapsed += duration
                            append(out / 'attempt_results.jsonl', {**attempt_row, 'status': 'error', 'error': str(exc), 'retryable': exc.retryable, 'fatal': exc.fatal, 'elapsed_seconds': duration, 'at': now()})
                            rec.update(status='error', error=str(exc), fatal=exc.fatal)
                            if exc.retryable and not exc.fatal and attempt < 3:
                                time.sleep(min(2 ** (attempt - 1), 8)); continue
                            break
                        duration = time.perf_counter() - began; elapsed += duration
                        append(out / 'attempt_results.jsonl', {**attempt_row, 'status': 'ok', 'elapsed_seconds': duration, 'at': now()})
                        rec.update({k: response[k] for k in ['raw_text', 'input_tokens', 'output_tokens', 'finish_reason', 'backend_metadata', 'effective_params', 'seed_applied'] if k in response})
                        rec.update(status='ok', error=None, fatal=False)
                        if value['stage'] == 'test' and model['backend'] in API_BACKENDS:
                            pinned = read(value['frozen_path'])['selected'][model['id']].get('api_returned_model')
                            if pinned and rec['backend_metadata'].get('returned_model') != pinned:
                                rec.update(status='error', error='API returned model changed after freezing.', fatal=True)
                        break
                    rec['latency_seconds'] = None if rec['is_mock'] else elapsed
                _persist(out, rec); saved[desc['call_id']] = rec
                if progress and (len(saved) % 25 == 0 or len(saved) == len(descriptors)): progress(f"{value['stage']}: {len(saved)}/{len(descriptors)} calls recorded")
                if rec['fatal']:
                    manifest['execution_status'] = 'blocked_by_fatal_error'; write(out / 'manifest.json', manifest)
                    raise GenerationError(rec['error'], fatal=True)
            if backend is not None:
                del backend; gc.collect()
        _write_results(value, out, saved)
        manifest.update(execution_status='complete', completed_at=now(), completed_calls=len(saved),
                        completed_outcomes=len(value['expected_outcomes']), hashes={name: sha(out / name) for name in FILES})
        write(out / 'manifest.json', manifest)
        return {'out_dir': str(out), 'stage': value['stage'], 'complete': True, 'reused': False,
                'calls': len(saved), 'outcomes': len(value['expected_outcomes']), 'results_csv': str(out / 'results.csv')}
    finally:
        for path in reversed(locks): path.unlink(missing_ok=True)


def freeze(dev_dir, root, models_path, protocol_path, out_path):
    """Freeze only complete, fully scored development evidence; never pilots."""
    dev = Path(dev_dir).resolve(); root = Path(root).resolve()
    value = read(dev / 'plan.json'); manifest = read(dev / 'manifest.json')
    if value['stage'] != 'dev' or value['pilot'] or value['limit'] is not None: raise ValueError('Only a full non-pilot development run can freeze.')
    _validate_plan(value); _check_complete(dev, value, manifest)
    expected = plan(root, models_path, protocol_path, runs=value['runs'], seed=value['seed'])
    if expected != value: raise ValueError('Development plan no longer matches current benchmark/models/protocol.')
    if any(m['backend'] == 'mock' for m in value['models']): raise ValueError('Mock fixtures cannot freeze research test settings.')
    bundle = benchmark.load_benchmark(root, version=value['dataset']['version'], require_raw=True)
    if bundle['fingerprint'] != value['dataset']['fingerprint']: raise ValueError('Scoring snapshot identity differs from generation.')
    evaluation = read(dev / 'evaluation.json')
    if evaluation.get('execution_status') != 'complete' or evaluation.get('results_sha256') != sha(dev / 'results.csv') or evaluation.get('scored_sha256') != sha(dev / 'results_scored.csv') or evaluation.get('benchmark_fingerprint') != bundle['fingerprint']:
        raise ValueError('Completed evaluation hashes do not match development evidence.')
    scorer = benchmark.get_scorer(root, version=value['dataset']['version'])
    observed = csv_rows(dev / 'results.csv'); scored = csv_rows(dev / 'results_scored.csv')
    if len(observed) != len(scored): raise ValueError('Scored development coverage mismatch.')
    verified = []
    for original, row in zip(observed, scored):
        if any(row.get(k) != v for k, v in original.items()): raise ValueError('Scored CSV changed original observations.')
        valid, tier, points, matched, rule = scorer.score(row['prompt_id'], row['answer'])
        if row.get('valid', '').lower() not in ({'true', '1'} if valid else {'false', '0'}) or float(row['points']) != points or row.get('tier') != tier or row.get('matched') != matched or row.get('rule') != rule:
            raise ValueError('Scored values differ from the pinned unchanged A scorer.')
        verified.append({**row, 'valid': valid, 'points': points})
    saved_calls = rows(dev / 'calls.jsonl'); selected = {}; pinned_models = copy.deepcopy(value['models'])
    for model in pinned_models:
        mid = model['id']; grouped = defaultdict(list)
        for row in verified:
            if row['model'] == mid and row['method'].startswith('decoding_'): grouped[row['config_id']].append(row)
        usable = lambda rs: any(r['status'] == 'ok' and not r['failure_reason'] and r['answer'].strip() for r in rs)
        eligible = {sid: rs for sid, rs in grouped.items() if all(r['status'] != 'unsupported' for r in rs) and usable(rs)}
        choice = {'decoding': None, 'decoding_selection': None}
        if eligible:
            def rank(item):
                sid, rs = item
                return (-sum(r['points'] for r in rs) / len(rs), -sum(r['valid'] for r in rs) / len(rs), sid)
            sid, rs = sorted(eligible.items(), key=rank)[0]
            choice['decoding'] = next(copy.deepcopy(c) for c in value['protocol']['decoding_grid'] if c['config_id'] == sid)
            choice['decoding_selection'] = {'config_id': sid, 'mean_points': sum(r['points'] for r in rs) / len(rs), 'validity_rate': sum(r['valid'] for r in rs) / len(rs), 'n': len(rs)}
        elif grouped or not all(unsupported_reason(model, {**cfg, 'max_new_tokens': model.get('max_new_tokens', value['protocol']['max_tokens'])}) for cfg in value['protocol']['decoding_grid']):
            raise ValueError(f'No usable decoding setting for {mid}; all failed/truncated settings cannot be selected.')
        for method in ['direct', 'uncommon']:
            if not usable([r for r in verified if r['model'] == mid and r['method'] == method]):
                raise ValueError(f'No usable {method} baseline for {mid}.')
        runtime = manifest['runtime_by_model'][mid]
        if model['backend'] in {'mlx', 'hf'}:
            if not runtime.get('resolved_revision'): raise ValueError('Cannot freeze an unresolved checkpoint revision.')
            model['revision'] = runtime['resolved_revision']
        if model['backend'] in API_BACKENDS:
            returned = {r.get('backend_metadata', {}).get('returned_model') for r in saved_calls if r['model_id'] == mid and r['status'] == 'ok'} - {None}
            if len(returned) > 1: raise ValueError('API returned multiple model identities during dev.')
            choice['api_returned_model'] = next(iter(returned)) if returned else None
        selected[mid] = choice
    frozen = {'schema_version': 1, 'created_at': now(), 'data_fingerprint': bundle['fingerprint'],
              'test_prompt_hash': digest([p for p in bundle['prompts'] if p['split'] == 'test']),
              'protocol': value['protocol'], 'runs': value['runs'], 'seed': value['seed'],
              'original_models': value['original_models'], 'pinned_models': pinned_models,
              'runtime_by_model': manifest['runtime_by_model'], 'source_hashes': source_hashes(root),
              'selected': selected, 'selection_rule': 'Highest dev mean A points, then validity, then lexicographic config ID; invalid and failed outcomes score zero.',
              'dev_evidence': {'path': str(dev), 'plan_id': value['plan_id'], 'manifest_sha256': sha(dev / 'manifest.json'),
                               'results_sha256': sha(dev / 'results.csv'), 'scored_sha256': sha(dev / 'results_scored.csv'),
                               'evaluation_sha256': sha(dev / 'evaluation.json')}}
    out = Path(out_path)
    if out.exists():
        previous = read(out)
        if {k: v for k, v in previous.items() if k != 'created_at'} != {k: v for k, v in frozen.items() if k != 'created_at'}:
            raise ValueError('Frozen file already exists with different evidence; not overwritten.')
        return previous
    write(out, frozen)
    return frozen
