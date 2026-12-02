#!/usr/bin/env python3
"""Run the fixed exploratory dev-only MLX supplement; never freeze or run test."""
from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import signal
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from part2 import benchmark
from part2.runner import plan, run, read, write, sha
from part2.report import evaluate_run

MODEL = 'Qwen/Qwen3-8B-MLX-4bit'
REVISION = '383413e909f3bc5303ce195ebbdf0339c5a1a2a3'
BENCHMARK = 'a284e51f128ed7d9f71e5f3e47999416925b9c419ccdef36e714284992c41c14'
EXPECTED_IDS = ['prior_t1_3', 'official_non_thinking', 'minp_005_t1', 'minp_005_t1_1',
                'minp_002_t1_3', 'minp_005_t1_3', 'topp_095_t1_3']
RUNTIME_FIELDS = ['backend', 'is_mock', 'model_id', 'model', 'requested_revision',
                  'resolved_revision', 'versions', 'quantization', 'chat_template_kwargs',
                  'sampler_implementation', 'sampler_order', 'device', 'platform', 'architecture']


def timestamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


class Tee:
    def __init__(self, *targets): self.targets = targets
    def write(self, text):
        for target in self.targets: target.write(text); target.flush()
        return len(text)
    def flush(self):
        for target in self.targets: target.flush()
    def isatty(self): return False


def package_hashes():
    files = [ROOT/'run_supplement.py', ROOT/'run_supplement_mac.command',
             ROOT/'reference_runtime.json', ROOT/'configs/part2/model_mac.json',
             ROOT/'configs/part2/protocol_supplement.json']
    for folder in ['part2', 'krillion_part2', 'scripts']:
        files.extend(sorted((ROOT/folder).glob('*.py')))
    if (ROOT/'summarize_supplement.py').exists(): files.append(ROOT/'summarize_supplement.py')
    return {str(path.relative_to(ROOT)): sha(path) for path in files}


def validate_fixed_plan(value, smoke):
    models = value['models']
    if len(models) != 1:
        raise ValueError('Exactly one fixed MLX model is required.')
    model = models[0]
    if (model['id'], model['backend'], model['model'], model.get('revision')) != ('open_mac', 'mlx', MODEL, REVISION):
        raise ValueError('Model/backend/revision differs from the fixed supplement. No fallback is allowed.')
    if model.get('chat_template_kwargs') != {'enable_thinking': False}:
        raise ValueError('This supplement requires enable_thinking=false.')
    protocol = value['protocol']
    if protocol.get('supplement_dev_only') is not True or value['stage'] != 'dev' or not value['pilot']:
        raise ValueError('Only exploratory dev plans are allowed; test/freeze is forbidden.')
    if value['dataset']['fingerprint'] != BENCHMARK:
        raise ValueError('Benchmark or original scoring/prompt scripts changed.')
    expected_prompts, expected_runs = (2, 1) if smoke else (475, 5)
    if len(value['prompts']) != expected_prompts or value['runs'] != expected_runs:
        raise ValueError('Unexpected prompt/repeat count.')
    if [cfg['config_id'] for cfg in protocol['decoding_grid']] != EXPECTED_IDS:
        raise ValueError('The seven supplement configuration IDs changed.')
    expected_controls = [(1.3,1.,0,0.), (.7,.8,20,0.), (1.,1.,0,.05),
                         (1.1,1.,0,.05), (1.3,1.,0,.02), (1.3,1.,0,.05), (1.3,.95,0,0.), (1.,1.,0,0.)]
    configs = protocol['decoding_grid'] + [protocol['reference']]
    actual_controls = [(c['temperature'],c['top_p'],c['top_k'],c['min_p']) for c in configs]
    if actual_controls != expected_controls or protocol['reference']['config_id'] != 'direct_t1':
        raise ValueError('Fixed supplement decoding controls changed.')
    for cfg in configs:
        if cfg['max_new_tokens'] != 64 or cfg['do_sample'] is not True or cfg['repetition_penalty'] != 1:
            raise ValueError('All conditions require max_new_tokens=64 and repetition_penalty=1.')
    n = expected_prompts * expected_runs * 8
    if len(value['calls']) != n or len(value['expected_outcomes']) != n:
        raise ValueError('Unexpected call/outcome denominator; expected %s unique calls and outcomes.' % n)
    if len({r['call_id'] for r in value['calls']}) != n or any(c['is_mock'] or c['backend'] != 'mlx' or c['split'] != 'dev' or c['decoding']['max_new_tokens'] != 64 for c in value['calls']):
        raise ValueError('Duplicate, non-dev, non-MLX, or incorrect-length calls are forbidden.')
    if value['budget']['api_call_upper_bound'] or value['budget']['unsupported_calls']:
        raise ValueError('All calls must be supported local MLX calls; no API calls are allowed.')


def preflight(reference):
    if platform.system() != 'Darwin' or platform.machine().lower() != 'arm64':
        raise RuntimeError('Actual generation requires an Apple-silicon Mac with native arm64 Python. This host may run --plan-only, but no mock/CPU substitution is allowed.')
    differences = {}
    for name, expected in reference['versions'].items():
        try: current = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: current = 'NOT INSTALLED'
        if current != expected: differences[name] = {'expected': expected, 'installed': current}
    if differences:
        raise RuntimeError('Original MLX environment versions differ. Reuse the original project .venv-part2; this launcher never installs or upgrades packages. Differences: ' + json.dumps(differences))
    # The original completed experiment already populated this exact cache.
    # Force cache-only access before importing Hugging Face or MLX.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo_id=MODEL, revision=REVISION, local_files_only=True,
                          allow_patterns=['*.json','*.safetensors','*.model','*.tiktoken','*.txt','*.jinja'])
    except Exception as exc:
        raise RuntimeError('The exact original model snapshot is missing from this user cache. Use the same Mac account and cache as the original completed run. No weights were downloaded.') from exc


def strict_backend(reference):
    def factory(cfg):
        if cfg['backend'] != 'mlx': raise RuntimeError('Only the genuine MLX backend is allowed.')
        from part2.backends import build_backend
        backend = build_backend(cfg)
        actual = backend.describe()
        differences = {k: {'expected': reference.get(k), 'current': actual.get(k)}
                       for k in RUNTIME_FIELDS if actual.get(k) != reference.get(k)}
        if differences:
            raise RuntimeError('Runtime differs from the original completed experiment; generation stopped. Differences: ' + json.dumps(differences, ensure_ascii=False))
        return backend
    return factory


def archive(out, mode):
    exports = ROOT/'exports'
    if exports.is_symlink() or not exports.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Export directory must remain inside this supplement package.')
    exports.mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    target = exports/f'Part2_dev_supplement_{mode}_{stamp}.zip'
    temp = target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file() and 'calls_cache' not in path.parts and not path.name.startswith('.') and not path.name.endswith('.tmp'):
                z.write(path, str(Path('experiment')/path.relative_to(out)))
        reference = out/'reference_runtime_used.json'
        if reference.exists(): z.write(reference, 'reference_runtime.json')
    temp.replace(target)
    return target


def execute(args, out, state):
    model_path = ROOT/'configs/part2/model_mac.json'
    protocol_path = ROOT/'configs/part2/protocol_supplement.json'
    protocol = read(protocol_path)
    value = plan(ROOT, model_path, protocol_path, stage='dev',
                 limit=2 if args.smoke else None, runs=1 if args.smoke else None,
                 seed=protocol['seed'], pilot=True)
    validate_fixed_plan(value, args.smoke)
    reference = read(ROOT/'reference_runtime.json')
    identity = {'plan_id':value['plan_id'], 'source_hashes':package_hashes(), 'reference_runtime':reference}
    identity_path = out/'run_identity.json'
    if not args.plan_only and identity_path.exists() and read(identity_path) != identity:
        raise RuntimeError('Package source/configuration changed since this supplemental run began; the existing results and source snapshots will not be mixed with a different run.')
    write(out/'plan_dev.json', value)
    write(out/'model_used.json', read(model_path))
    write(out/'protocol_used.json', {**protocol, 'effective_repeats':value['runs'], 'smoke':args.smoke})
    write(out/'source_hashes.json', identity['source_hashes'])
    write(out/'reference_runtime_used.json', reference)
    print(json.dumps({'mode': 'smoke_dev' if args.smoke else 'full_dev', 'stage':'dev',
                      'exploratory': True, 'prompts':len(value['prompts']), 'repeats':value['runs'],
                      'conditions':8, 'unique_calls':len(value['calls']),
                      'outcomes':len(value['expected_outcomes']), 'api_calls':0,
                      'test_allowed':False, 'freeze_allowed':False, 'plan_id':value['plan_id'],
                      'output':str(out)}, ensure_ascii=False, indent=2))
    if args.plan_only:
        state.update(status='plan_only', model_calls_made=0)
        print('PLAN ONLY: no model loaded and no generation/API calls made.')
        return 0
    preflight(reference)
    bundle = benchmark.load_benchmark(ROOT, version='v2', require_raw=True)
    if bundle['fingerprint'] != BENCHMARK: raise RuntimeError('Pinned data audit failed.')
    if not identity_path.exists():
        for name, expected_hash in identity['source_hashes'].items():
            path = ROOT/name
            if sha(path) != expected_hash:
                raise RuntimeError('Source changed while starting the supplement; no generation was started.')
            target = out/'executed_source'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        write(identity_path, identity)
    stopped = {'requested':False}
    def request_stop(signum, frame):
        stopped['requested'] = True
        print('\nStop requested. Waiting for the current call to save; do not force quit. Rerun the same command to resume.')
    previous = {sig:signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    start = time.monotonic()
    calls_file = out/'dev/calls.jsonl'
    existing = sum(bool(s.strip()) for s in calls_file.open(encoding='utf-8')) if calls_file.exists() else 0
    def progress(message):
        match = re.search(r'(\d+)/(\d+) calls', message)
        elapsed = time.monotonic()-start
        if match:
            completed,total = map(int,match.groups())
            new = completed-existing
            eta = elapsed/new*(total-completed) if new > 0 else None
            suffix = f' | elapsed {elapsed/60:.1f} min'
            if eta is not None: suffix += f' | estimated remaining {eta/60:.1f} min'
            print(message+suffix)
            state.update(status='running',completed_calls=completed,elapsed_seconds=elapsed,eta_seconds=eta,updated_at=timestamp())
            write(out/'run_status.json',state)
        else: print(message)
    try:
        state.update(status='running'); write(out/'run_status.json',state)
        result = run(value, out/'dev', backend_factory=strict_backend(reference),
                     api_call_cap=0, progress=progress, stop_requested=lambda:stopped['requested'])
    finally:
        for sig, handler in previous.items(): signal.signal(sig,handler)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    state.update(status='scoring'); write(out/'run_status.json',state)
    evaluation = evaluate_run(out/'dev', ROOT)
    print('Dev scoring completed with the unchanged pinned scorer.')
    summary = ROOT/'summarize_supplement.py'
    if not summary.exists(): raise RuntimeError('Missing summarize_supplement.py; generation and scored evidence are saved.')
    completed = subprocess.run([sys.executable,str(summary),'--out',str(out)],cwd=ROOT,
                               text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print(completed.stdout,end='')
    if completed.returncode: raise RuntimeError('Supplement summary failed; saved generation and scores can be resumed without new calls.')
    state.update(status='complete',completed_at=timestamp(),completed_calls=len(value['calls']),
                 outcomes=len(value['expected_outcomes']),test_run=False,freeze_created=False)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only',action='store_true',help='Validate and save a plan without loading MLX or making calls.')
    parser.add_argument('--smoke',action='store_true',help='Use only two dev prompts, one repeat, and an isolated smoke directory.')
    args = parser.parse_args(argv)
    mode = 'smoke_dev' if args.smoke else 'full_dev'
    out = ROOT/'results'/mode
    # Dry-run plans are isolated from real run status/exports.
    if args.plan_only: out = ROOT/'results'/('plan_'+mode)
    if ((ROOT/'results').is_symlink() or out.is_symlink()
            or not out.resolve().is_relative_to(ROOT.resolve())
            or (out.exists() and any(path.is_symlink() for path in out.rglob('*')))):
        print('ERROR: Supplement outputs must remain inside this package; symlinked output directories are refused.',file=sys.stderr)
        return 2
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.session.lock').open('a') as session_lock:
        try: fcntl.flock(session_lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('ERROR: This supplement directory is already running. Wait for that process.',file=sys.stderr)
            return 2
        logs = out/'logs'; logs.mkdir(exist_ok=True)
        log_path = logs/(dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')+'.log')
        state = {'started_at':timestamp(),'status':'starting','mode':mode,'stage':'dev',
                 'smoke':args.smoke,'plan_only':args.plan_only,'python':sys.executable,
                 'test_run':False,'freeze_created':False,'log':str(log_path)}
        code=0
        with log_path.open('w',encoding='utf-8') as log, contextlib.redirect_stdout(Tee(sys.stdout,log)), contextlib.redirect_stderr(Tee(sys.stderr,log)):
            try: code=execute(args,out,state)
            except KeyboardInterrupt:
                state.update(status='paused',updated_at=timestamp())
                print('\nPaused safely. Run the same command again to resume saved calls.')
                code=130
            except Exception as exc:
                state.update(status='error',error=str(exc),updated_at=timestamp())
                print('ERROR: '+str(exc),file=sys.stderr)
                code=2
            finally:
                write(out/'run_status.json',state)
                sys.stdout.flush();sys.stderr.flush()
                if not args.plan_only:
                    try:
                        exported=archive(out,mode)
                        print('Results and logs: '+str(exported))
                    except Exception as exc:
                        print('Export failed; local evidence remains saved: '+str(exc),file=sys.stderr)
                        if code==0: code=2
            print('Dev supplement only: no test was run and no frozen settings were created.')
        return code


if __name__=='__main__':
    raise SystemExit(main())
