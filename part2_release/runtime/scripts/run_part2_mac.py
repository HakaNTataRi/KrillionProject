#!/usr/bin/env python3
"""Mac entry point for Role B on teammate A's existing Krillion benchmark.

Only model execution, supported decoding comparisons and A-compatible scoring
are orchestrated here. VS and verification remain Role C's work.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import uuid
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
BLOCKED_MODEL_FIELDS = {'api_key', 'token', 'authorization', 'password', 'headers', 'extra_body'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, content):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError('Frozen input changed: ' + str(path) + '. Existing results were preserved.')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as out:
        out.write(content)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode('utf-8')


def absolute(path):
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT / path).resolve()


def validate_destination(root):
    base = PROJECT / 'results/part2'
    try:
        relative = root.relative_to(base)
    except ValueError as exc:
        raise ValueError('--out must be a distinct directory below results/part2/. A\'s existing results will not be overwritten.') from exc
    if not relative.parts or relative.parts[0] == 'exports':
        raise ValueError('Choose an experiment directory below results/part2/, outside exports/.')


def validate_models(path, api, require_access):
    config = read_json(path)
    models = config.get('models', [])
    if not isinstance(models, list) or not models:
        raise ValueError('The model configuration must contain a nonempty models list.')
    allowed = {'anthropic', 'openai_compatible'} if api else {'mlx'}
    for model in models:
        if not isinstance(model, dict) or model.get('backend') not in allowed:
            raise ValueError('Default Mac execution accepts MLX only. API backends require explicit --api.')
        if any(str(key).lower() in BLOCKED_MODEL_FIELDS for key in model):
            raise ValueError('Do not store credentials or arbitrary request headers in model JSON.')
        name = model.get('model')
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Each model needs a model name.')
        if require_access and (name.startswith('SET_') or name.startswith('YOUR_')):
            raise ValueError('Configure the API model name and parameter support before execution.')
        if api and require_access:
            env_name = model.get('api_key_env', 'ANTHROPIC_API_KEY')
            if not isinstance(env_name, str) or not env_name or not os.getenv(env_name):
                raise ValueError('The API credential environment variable is missing. Set it in your local terminal, not this file or chat.')
    return config


def processed_files(version):
    if version not in {'v1', 'v2'}:
        raise ValueError('The supplied A benchmark supports v1 or v2; use its exact frozen version.')
    folder = PROJECT / 'data/processed'
    return [folder / f'prompts_{version}.csv', folder / f'split_{version}.csv', folder / f'benchmark_{version}.json']


def run_logged(command, log=None):
    command = list(map(str, command))
    line = '$ ' + shlex.join(command)
    print('\n' + line, flush=True)
    if log:
        log.write('\n' + line + '\n'); log.flush()
    with subprocess.Popen(command, cwd=PROJECT, env={**os.environ, 'PYTHONUNBUFFERED': '1'},
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors='replace', bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            if log:
                log.write(line); log.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Command stopped with exit code {code}; later stages were not started.')


def prepare_environment(api, log):
    folder = PROJECT / '.venv-part2'
    python = folder / 'bin/python'
    if folder.exists() and not python.is_file():
        raise ValueError('Existing .venv-part2 is incomplete. It was preserved; use a fresh project extraction or rename it yourself.')
    if not folder.exists():
        run_logged([sys.executable, '-m', 'venv', folder], log)
    check = subprocess.run([str(python), '-c', 'import platform,sys;raise SystemExit(0 if platform.system()=="Darwin" and platform.machine()=="arm64" and sys.version_info[:2] in {(3,11),(3,12)} else 1)'], cwd=PROJECT)
    if check.returncode:
        raise ValueError('Existing .venv-part2 is not native arm64 Python 3.11/3.12. The old environment was preserved.')
    requirement = PROJECT / ('requirements-part2-api.txt' if api else 'requirements-part2-mac.txt')
    marker = folder / ('.requirements_api.sha256' if api else '.requirements_mac.sha256')
    signature = sha(requirement)
    if not marker.exists() or marker.read_text().strip() != signature:
        run_logged([python, '-m', 'pip', 'install', '--disable-pip-version-check', '-r', requirement], log)
        marker.write_text(signature + '\n', encoding='utf-8')
    run_logged([python, '-m', 'pip', 'check'], log)
    freeze = subprocess.run([str(python), '-m', 'pip', 'freeze'], cwd=PROJECT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return python, freeze.stdout


def preserve_inputs(root, models, protocol, version, api, pilot, limit, runs):
    backup = root / 'launcher_inputs'
    write_new(backup / 'models.json', models.read_bytes())
    write_new(backup / 'protocol.json', protocol.read_bytes())
    requirement = PROJECT / ('requirements-part2-api.txt' if api else 'requirements-part2-mac.txt')
    write_new(backup / requirement.name, requirement.read_bytes())
    inputs = processed_files(version)
    for path in inputs:
        write_new(backup / 'a_processed' / path.name, path.read_bytes())
    notice = PROJECT / 'data/raw/DATA-NOTICE.md'
    if notice.is_file():
        write_new(backup / 'DATA-NOTICE.md', notice.read_bytes())
    identity = {'canonical_project': str(PROJECT), 'canonical_processed_directory': str(PROJECT / 'data/processed'),
                'backup_used_for_execution': False, 'benchmark_version': version,
                'pilot': pilot, 'pilot_limit': limit if pilot else None, 'pilot_runs': runs if pilot else None,
                'api_route': api, 'model_configuration_sha256': sha(models), 'protocol_sha256': sha(protocol),
                'a_processed_sha256': {path.name: sha(path) for path in inputs}}
    write_new(backup / 'launcher_snapshot.json', json_bytes(identity))


def options_for(args, models, protocol, root):
    options = ['--models', str(models), '--protocol', str(protocol), '--out', str(root)]
    if args.pilot:
        options += ['--pilot', '--limit', str(args.limit or 50), '--runs', str(args.runs or 2)]
    return options


def assert_stage_complete(root, stage):
    path = root / stage / 'manifest.json'
    if not path.is_file() or read_json(path).get('execution_status') != 'complete':
        raise ValueError(stage + ' is incomplete. Its saved records remain available; later stages were not marked complete.')


def assert_report(root, pilot):
    path = root / 'report/actual_status.json'
    if not path.is_file():
        raise ValueError('No machine-readable report status was produced.')
    status = read_json(path)
    if status.get('fixture') is not False or status.get('real_results_available') is not True:
        raise ValueError('The report does not establish real model results.')
    if pilot:
        if status.get('pilot_only') is not True or status.get('test_available') is True:
            raise ValueError('The pilot report has unexpected scope; it must not claim a test run.')
    elif status.get('final_execution_complete') is not True or status.get('both_stages_complete') is not True:
        raise ValueError('The report does not establish completed, frozen full dev/test execution.')
    for name in ('REPORT_EN.md', 'RESULTS_CN.md', 'method_summary.csv'):
        file = root / 'report' / name
        if not file.is_file():
            raise ValueError('Missing report output: ' + name)
        expected = status.get('output_sha256', {}).get(name)
        if not expected or sha(file) != expected:
            raise ValueError('Report output hash mismatch: ' + name)
    return status


def export_session(root, session, phase):
    exports = PROJECT / 'results/part2/exports'
    exports.mkdir(parents=True, exist_ok=True)
    destination = exports / f'Part2_{root.name}_{phase}_{session}.zip'
    with zipfile.ZipFile(destination, 'x', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.is_symlink() or path.name.endswith('.lock'):
                continue
            if path.suffix.lower() in {'.gguf', '.safetensors', '.pt', '.pth', '.bin', '.whl'}:
                continue
            if any(part in {'.venv', '.venv-part2', '__pycache__', 'models'} for part in path.relative_to(root).parts):
                continue
            archive.write(path, 'experiment/' + path.relative_to(root).as_posix())
        for name in ('run_part2_mac.command', 'scripts/run_part2_mac.py', 'docs/part2/MAC_GUIDE_CN.md'):
            path = PROJECT / name
            if path.is_file():
                archive.write(path, 'launcher/' + name)
    return destination


def planning_only(args, models, protocol, root):
    missing = [str(path) for path in (models, protocol, PROJECT / 'scripts/run_part2.py') if not path.is_file()]
    version = read_json(protocol).get('benchmark_version', 'v2') if protocol.is_file() else 'v2'
    missing += [str(path) for path in processed_files(version) if not path.is_file()]
    if missing:
        print(json.dumps({'status': 'preparation_required', 'model_calls': 0, 'api_calls': 0,
                          'installed_or_downloaded': False, 'missing_files': missing}, ensure_ascii=False, indent=2))
        return 0
    validate_models(models, args.api, require_access=False)
    cli = [sys.executable, '-u', str(PROJECT / 'scripts/run_part2.py')]
    run_logged([*cli, 'audit', '--version', version, '--prompts-only'])
    options = options_for(args, models, protocol, root)
    run_logged([*cli, 'plan', '--stage', 'dev', *options])
    if not args.pilot and (root / 'frozen_protocol.json').is_file():
        run_logged([*cli, 'plan', '--stage', 'test', *options])
    else:
        print('No test was run. Pilot mode never freezes or tests; full test settings are planned only after a valid freeze.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true', help='Audit processed prompts and print plans without installation or model calls')
    mode.add_argument('--prepare-only', action='store_true', help='Install, restore/audit the exact A snapshot, and plan; no inference')
    parser.add_argument('--pilot', action='store_true', help='Only sample development prompts; never freeze or run test')
    parser.add_argument('--limit', type=int, help='Pilot only; default 50 dev prompts')
    parser.add_argument('--runs', type=int, help='Pilot only; default two repeats')
    parser.add_argument('--offline', action='store_true', help='Prepare only from the already-present pinned raw snapshot')
    parser.add_argument('--api', action='store_true', help='Explicitly run the API profile instead of the local MLX model')
    parser.add_argument('--max-api-calls', type=int, help='Positive cumulative API-attempt cap across dev and test, including retries')
    parser.add_argument('--models', type=Path)
    parser.add_argument('--protocol', type=Path, default=Path('configs/part2/protocol_full.json'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    models = absolute(args.models or Path('configs/part2/model_anthropic.json' if args.api else 'configs/part2/model_mac.json'))
    protocol = absolute(args.protocol)
    mode_name = ('pilot_' if args.pilot else 'full_') + ('api' if args.api else 'mac')
    root = absolute(args.out or Path('results/part2') / mode_name)
    try:
        validate_destination(root)
        if not args.pilot and (args.limit is not None or args.runs is not None):
            raise ValueError('--limit/--runs overrides require --pilot. Full repeats and coverage come from the frozen protocol.')
        if args.limit is not None and args.limit < 1 or args.runs is not None and not 1 <= args.runs <= 100:
            raise ValueError('Pilot limit must be positive; runs must be between 1 and 100.')
        if args.plan_only:
            return planning_only(args, models, protocol, root)
        if platform.system() != 'Darwin' or platform.machine() != 'arm64' or sys.version_info[:2] not in {(3, 11), (3, 12)}:
            raise ValueError('Use native arm64 Python 3.11/3.12 on an Apple-silicon Mac. No installation or model call was attempted.')
        if args.api and not args.prepare_only and (args.max_api_calls is None or args.max_api_calls < 1):
            raise ValueError('--api execution requires a positive --max-api-calls cap. Inspect the plan before choosing this budget.')
        if args.max_api_calls is not None and args.max_api_calls < 1:
            raise ValueError('--max-api-calls must be positive.')
        validate_models(models, args.api, require_access=args.api and not args.prepare_only)
        version = read_json(protocol).get('benchmark_version', 'v2')
        processed_files(version)
    except (OSError, ValueError, KeyError) as error:
        print('STOP: ' + str(error), file=sys.stderr)
        return 2

    root.mkdir(parents=True, exist_ok=True)
    lock = root / '.launcher.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        print('STOP: This output directory is locked. If an old process crashed, confirm it has stopped before handling .launcher.lock.', file=sys.stderr)
        return 2
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    session = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6]
    logdir = root / 'launcher_logs'; logdir.mkdir(exist_ok=True)
    phase, error = 'started', None
    try:
        with (logdir / f'run_{session}.log').open('x', encoding='utf-8') as log:
            python, freeze = prepare_environment(args.api, log)
            write_new(logdir / f'dependencies_{session}.txt', freeze.encode('utf-8'))
            cli = [python, '-u', str(PROJECT / 'scripts/run_part2.py')]
            prepare = [*cli, 'prepare-data']
            if args.offline:
                prepare.append('--offline')
            run_logged(prepare, log)
            run_logged([*cli, 'audit', '--version', version], log)
            preserve_inputs(root, models, protocol, version, args.api, args.pilot, args.limit or 50, args.runs or 2)
            options = options_for(args, models, protocol, root)
            run_logged([*cli, 'plan', '--stage', 'dev', *options], log)
            phase = 'prepared'
            if not args.prepare_only:
                caps = ['--max-api-calls', str(args.max_api_calls)] if args.api else []
                run_logged([*cli, 'dev', *options, *caps], log)
                assert_stage_complete(root, 'dev')
                run_logged([*cli, 'score', '--out', root / 'dev'], log)
                phase = 'dev_scored'
                if not args.pilot:
                    run_logged([*cli, 'freeze', *options], log)
                    if not (root / 'frozen_protocol.json').is_file():
                        raise ValueError('No frozen protocol was produced; test was not started.')
                    run_logged([*cli, 'plan', '--stage', 'test', *options], log)
                    run_logged([*cli, 'test', *options, *caps], log)
                    assert_stage_complete(root, 'test')
                    run_logged([*cli, 'score', '--out', root / 'test'], log)
                    phase = 'test_scored'
                run_logged([*cli, 'report', '--out', root], log)
                assert_report(root, args.pilot)
                phase = 'pilot_reported' if args.pilot else 'full_reported'
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt) as exception:
        error = str(exception) or type(exception).__name__
        print('\nSTOP: ' + error, file=sys.stderr)
    finally:
        try:
            status = {'session': session, 'reached_phase': phase, 'error': error, 'api_route': args.api,
                      'pilot': args.pilot, 'scope': 'Role B model execution and decoding on teammate A benchmark; no VS/verifier implementation',
                      'host': {'system': platform.system(), 'machine': platform.machine(), 'python': platform.python_version()},
                      'note': 'Stage completion includes saved invalid/nonfatal-error outcomes; read measured coverage and failure counts.'}
            write_new(logdir / f'STATUS_{session}.json', json_bytes(status))
            archive = export_session(root, session, phase)
            print('\n结果与日志：' + str(archive), flush=True)
        except (OSError, ValueError, zipfile.BadZipFile) as exception:
            print('导出失败；原始结果仍在 ' + str(root) + '。' + str(exception), file=sys.stderr)
        lock.unlink(missing_ok=True)
    if error:
        return 2
    if phase == 'prepared':
        print('准备与计划完成；本次没有下载模型权重或生成模型回答。', flush=True)
    elif args.pilot:
        print('Part 2 开发集小试验已完成并评分。没有冻结最终设置，也没有运行测试集。', flush=True)
    else:
        print('所选模型的 Part 2 开发、冻结、测试与报告流程已完成；以报告中的支持范围和失败数量为准。', flush=True)
    if not args.api and phase != 'prepared':
        print('本次没有新调用 API；A 已有的 API 结果保留在原位置。', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
