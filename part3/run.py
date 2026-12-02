"""Run with python -m part3.run. Model loading occurs only in the run command."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

from .core import VERSION, candidate_messages, judge_messages, parse_candidates, parse_judgments, select
from .wikidata import fetch_set, verify, query_for

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'part2_release/runtime'
sys.path.insert(0, str(RUNTIME))
from part2.backends import GenerationError, build_backend, load_models, unsupported_reason
from part2.benchmark import load_benchmark, get_scorer


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with Path(path).open('x') as handle:
        json.dump(data, handle, indent=2)


def source_hashes():
    paths = list((ROOT / 'part3').glob('*.py')) + list((RUNTIME / 'part2').glob('*.py')) + list((RUNTIME / 'krillion_part2').glob('*.py'))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def validate_config(cfg):
    if cfg.get('version') != VERSION:
        raise ValueError('Unsupported policy version')
    for name, low, high in [('candidate_count', 2, 20), ('repeats', 1, 100), ('max_attempts', 1, 5), ('seed', 0, 2**31-1)]:
        value = cfg.get(name)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'Invalid {name}')
    for rule in cfg['kb_rules'].values():
        query_for(rule)


def freeze(config, model_config, model_id, cache_dir, output, evidence):
    cfg = read(config)
    validate_config(cfg)
    model = load_models(model_config, [model_id])[0]
    reason = unsupported_reason(model, cfg['decoding'])
    if reason:
        raise ValueError(reason)
    benchmark = load_benchmark(RUNTIME)
    sets = {}
    for prompt, rule in cfg['kb_rules'].items():
        path = Path(cache_dir) / (digest(rule) + '.json')
        if path.exists():
            data = read(path)
            if data['rule'] != rule or data['query'] != query_for(rule):
                raise ValueError('KB cache rule mismatch')
            sets[prompt] = data
    evidence_hashes = {str(Path(p)): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in evidence}
    payload = {'config': cfg, 'model': model, 'benchmark': benchmark['fingerprint'], 'sources': source_hashes(), 'kb_sets': sets, 'dev_evidence': evidence_hashes, 'test_prior_exposure': True}
    write(output, {'sha256': digest(payload), 'payload': payload})


class Caller:
    def __init__(self, backend, decoding, attempts, ledger):
        self.backend, self.decoding, self.attempts, self.ledger = backend, decoding, attempts, ledger

    def call(self, call_id, messages, seed):
        for attempt in range(self.attempts):
            start = time.monotonic()
            record = {'call_id': call_id, 'attempt': attempt, 'messages': messages, 'seed': seed, 'decoding': self.decoding}
            retry, response = False, None
            try:
                response = self.backend.generate(messages, self.decoding, seed=seed)
                record['response'] = response
            except GenerationError as exc:
                record['error'] = str(exc)
                retry = bool(exc.retryable) and not bool(exc.fatal)
                if exc.fatal:
                    record['fatal'] = True
            except Exception as exc:
                record['error'] = f'{type(exc).__name__}: {exc}'
            record['elapsed_seconds'] = time.monotonic() - start
            self.ledger.write(json.dumps(record) + '\n')
            self.ledger.flush()
            if record.get('fatal'):
                raise RuntimeError('Fatal generation error; inspect ledger')
            if response is not None:
                if response.get('finish_reason') not in {'stop', 'eos', 'end_turn'}:
                    return None, 'ineligible_finish:' + str(response.get('finish_reason'))
                raw = response.get('raw_text')
                return (raw, '') if isinstance(raw, str) and raw.strip() else (None, 'empty_output')
            if not retry:
                break
            if attempt + 1 < self.attempts:
                time.sleep(min(2**attempt, 8))
        return None, 'generation_error'


def run(frozen, output, split='dev', limit=None, backend=None):
    manifest = read(frozen)
    p = manifest['payload']
    if manifest['sha256'] != digest(p) or p['sources'] != source_hashes():
        raise ValueError('Freeze or source changed; create a new development freeze')
    if split == 'test' and not p['dev_evidence']:
        raise ValueError('Test requires a freeze referencing development evidence')
    benchmark = load_benchmark(RUNTIME)
    if p['benchmark'] != benchmark['fingerprint']:
        raise ValueError('Benchmark mismatch')
    cfg = p['config']
    rows = [r for r in benchmark['prompts'] if r['split'] == split]
    if limit is not None:
        if limit < 1:
            raise ValueError('limit must be positive')
        rows = rows[:limit]
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'freeze.json', manifest)
    # Explicit fresh directories prevent silent duplicate runs or stale resume reuse.
    backend = backend if backend is not None else build_backend(p['model'])
    write(out / 'runtime.json', backend.describe())
    fields = ['prompt_id', 'model', 'method', 'run', 'answer', 'candidate_id', 'generation_call_id', 'judge_call_id', 'error']
    with (out / 'calls.jsonl').open('x') as ledger, (out / 'candidates.jsonl').open('x') as pools, (out / 'answers.csv').open('x', newline='') as answers:
        writer = csv.DictWriter(answers, fieldnames=fields)
        writer.writeheader()
        caller = Caller(backend, cfg['decoding'], cfg['max_attempts'], ledger)
        for row in rows:
            for repeat in range(cfg['repeats']):
                key = f"{row['prompt_id']}:{repeat}"
                seed = int(digest([cfg['seed'], key])[:8], 16)
                generation_id, judge_id = key + ':generate', ''
                raw, error = caller.call(generation_id, candidate_messages(row['prompt'], cfg['candidate_count']), seed)
                candidates, judgments, judge_error = [], {}, ''
                if raw is not None:
                    try:
                        candidates = parse_candidates(raw, cfg['candidate_count'])
                    except (ValueError, TypeError) as exc:
                        error = 'parse_error:' + str(exc)
                kb = verify(candidates, p['kb_sets'].get(row['prompt']))
                if candidates:
                    judge_id = key + ':judge'
                    judgment_raw, judge_error = caller.call(judge_id, judge_messages(row['prompt'], candidates), (seed + 1) % 2**32)
                    if judgment_raw is not None:
                        try:
                            judgments = parse_judgments(judgment_raw, candidates)
                        except (ValueError, TypeError) as exc:
                            judge_error = 'judge_parse_error:' + str(exc)
                pool = {'prompt_id': row['prompt_id'], 'run': repeat, 'candidates': candidates, 'generation_call_id': generation_id, 'judge_call_id': judge_id, 'kb_supported': row['prompt'] in p['kb_sets'], 'kb_decisions': kb, 'judge_decisions': judgments, 'error': error, 'judge_error': judge_error}
                pools.write(json.dumps(pool) + '\n'); pools.flush()
                for method, decisions in [('vs', None), ('vs_kb', kb), ('vs_self', judgments)]:
                    chosen = select(candidates, decisions)
                    writer.writerow({'prompt_id': row['prompt_id'], 'model': p['model']['model'], 'method': VERSION + '_' + method, 'run': repeat, 'answer': chosen['answer'] if chosen else '', 'candidate_id': chosen['id'] if chosen else '', 'generation_call_id': generation_id, 'judge_call_id': judge_id if method == 'vs_self' else '', 'error': error or (judge_error if method == 'vs_self' else '') or ('no_verified_candidate' if not chosen else '')})
                answers.flush()
    summarize(out)


def summarize(out):
    out = Path(out)
    calls = [json.loads(line) for line in (out / 'calls.jsonl').read_text().splitlines()]
    result = {'attempted_calls': len(calls), 'unique_calls': len({c['call_id'] for c in calls}), 'latency_seconds': sum(c['elapsed_seconds'] for c in calls), 'failed_attempts': sum('error' in c for c in calls), 'cost_usd': None, 'methods': {}}
    for name in ('input_tokens', 'output_tokens'):
        values = [c.get('response', {}).get(name) for c in calls]
        result[name] = sum(values) if all(type(v) is int for v in values) else None
    with (out / 'answers.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    for method in sorted({r['method'] for r in rows}):
        selected = [r for r in rows if r['method'] == method]
        ids = {r['generation_call_id'] for r in selected} | {r['judge_call_id'] for r in selected if r['judge_call_id']}
        result['methods'][method] = {'rows': len(selected), 'empty_answers': sum(not r['answer'] for r in selected), 'unique_calls': len(ids), 'attempted_calls': sum(c['call_id'] in ids for c in calls)}
    pools = [json.loads(line) for line in (out / 'candidates.jsonl').read_text().splitlines()]
    result['kb_supported_pools'] = sum(p['kb_supported'] for p in pools)
    result['total_pools'] = len(pools)
    result['budget_note'] = 'Method call counts overlap: generation is shared. Cost is unknown. KB retrieval is offline and recorded in frozen sets.'
    write(out / 'summary.json', result)


def score_run(directory):
    out = Path(directory)
    scorer = get_scorer(RUNTIME)
    with (out / 'answers.csv').open() as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames + ['valid', 'tier', 'points', 'matched', 'rule']
        rows = list(reader)
    with (out / 'answers_scored.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            row.update(zip(['valid', 'tier', 'points', 'matched', 'rule'], scorer.score(row['prompt_id'], row['answer'])))
            writer.writerow(row)
    metrics = {}
    for method in sorted({r['method'] for r in rows}):
        group = [r for r in rows if r['method'] == method]
        valid = [r for r in group if r['valid']]
        metrics[method] = {'n': len(group), 'validity': len(valid)/len(group), 'mean_points_all': sum(r['points'] for r in group)/len(group), 'mean_points_valid': sum(r['points'] for r in valid)/len(valid) if valid else None}
    write(out / 'metrics.json', metrics)


def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    kb = sub.add_parser('cache-kb')
    kb.add_argument('--config', default='part3/config.json'); kb.add_argument('--cache', required=True)
    fr = sub.add_parser('freeze')
    fr.add_argument('--config', default='part3/config.json'); fr.add_argument('--models', default=str(RUNTIME / 'configs/part2/model_mac.json'))
    fr.add_argument('--model-id', default='open_mac'); fr.add_argument('--cache', required=True); fr.add_argument('--output', required=True); fr.add_argument('--dev-evidence', nargs='*', default=[])
    rn = sub.add_parser('run')
    rn.add_argument('--freeze', required=True); rn.add_argument('--output', required=True); rn.add_argument('--split', choices=['dev', 'test'], default='dev'); rn.add_argument('--limit', type=int)
    sc = sub.add_parser('score'); sc.add_argument('directory')
    args = parser.parse_args()
    if args.command == 'cache-kb':
        for rule in read(args.config)['kb_rules'].values():
            fetch_set(rule, Path(args.cache) / (digest(rule) + '.json'))
    elif args.command == 'freeze':
        freeze(args.config, args.models, args.model_id, args.cache, args.output, args.dev_evidence)
    elif args.command == 'run':
        run(args.freeze, args.output, args.split, args.limit)
    else:
        score_run(args.directory)


if __name__ == '__main__':
    main()
