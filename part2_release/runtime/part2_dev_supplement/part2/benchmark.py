"""Part 2 adapter for teammate A's immutable benchmark, prompts, and scorer.

The model receives only A's prompt text and A's exact prompting templates.
Answer counts, accepted sheets, tier labels, and split metadata never enter the
messages. Scoring uses the integrated A policy, including its documented empty-key fix;
this module adds snapshot-pin checks.
"""
from __future__ import annotations
import csv
from datetime import date, datetime, timezone
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
import threading
from urllib.request import Request, urlopen

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPO = 'Microhx/krillion-answers'
PINNED_COMMIT = '008cde307aa13288f48dc7b55408807d6768f72f'
PINNED_SNAPSHOT_SHA256 = '1c6149c69405b9d27c37c1e51078305e0819722179a60dd406ff8084fb0f4e1f'
PINNED_NOTICE_SHA256 = '3d3eb8117d40ee4ec1c215af619865fe0105be90d9fa454fe9db9c5b6060591d'
_IMPORT_LOCK = threading.RLock()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path):
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise ValueError(f'Cannot read JSON: {path}') from error
    _require(isinstance(value, dict), f'Expected a JSON object: {path}')
    return value


def _csv(path):
    with Path(path).open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        _require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), f'Missing/duplicate CSV columns: {path}')
        result = list(reader)
        _require(all(None not in row and all(v is not None for v in row.values()) for row in result), f'Malformed CSV row: {path}')
        return result


def _version(version):
    _require(isinstance(version, str) and re.fullmatch(r'v[0-9]+', version), 'Benchmark version must be v followed by digits.')
    return version


def _metadata(root, version):
    version = _version(version)
    meta = _json(root / 'data' / 'processed' / f'benchmark_{version}.json')
    _require(meta.get('version') == version, 'Benchmark metadata version mismatch.')
    snapshot, digest = meta.get('snapshot'), meta.get('snapshot_sha256')
    _require(isinstance(snapshot, str) and Path(snapshot).name == snapshot and re.fullmatch(r'krillion-answers_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{7,40}\.csv\.gz', snapshot), 'Invalid pinned snapshot filename.')
    _require(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest), 'Invalid snapshot SHA256 pin.')
    return meta


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    _require(spec is not None and spec.loader is not None, f'Cannot load A module: {path}')
    module = importlib.util.module_from_spec(spec)
    # Only these already-inspected local files are imported. No repository search,
    # arbitrary sys.path entry, CLI execution, or API call is involved.
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=8)
def _a_modules(root_string, common_hash, score_hash, prompt_hash):
    root = Path(root_string)
    tag = hashlib.sha256((root_string + common_hash + score_hash + prompt_hash).encode()).hexdigest()[:16]
    with _IMPORT_LOCK:
        common = _module(root / 'scripts/common.py', '_part2_a_common_' + tag)
        sentinel = object()
        previous = sys.modules.get('common', sentinel)
        sys.modules['common'] = common
        try:
            score = _module(root / 'scripts/score.py', '_part2_a_score_' + tag)
            prompting = _module(root / 'scripts/run_opus.py', '_part2_a_prompting_' + tag)
        finally:
            if previous is sentinel:
                sys.modules.pop('common', None)
            else:
                sys.modules['common'] = previous
    return common, score, prompting


def _a(root):
    root = Path(root).resolve()
    hashes = [sha256(root / 'scripts' / name) for name in ['common.py', 'score.py', 'run_opus.py']]
    return _a_modules(str(root), *hashes)


def _verify_raw(root, meta, required):
    raw = root / 'data/raw' / meta['snapshot']
    if not raw.exists():
        _require(not required, 'Pinned raw snapshot is missing. Run python scripts/prepare_part2_snapshot.py; do not use update_snapshot.py to substitute newer data.')
        return
    _require(raw.is_file() and sha256(raw) == meta['snapshot_sha256'], 'Raw snapshot bytes do not match benchmark metadata SHA256. Refusing to score a different dataset.')
    sidecar = Path(str(raw) + '.sha256')
    if sidecar.exists():
        tokens = sidecar.read_text(encoding='utf-8').split()
        _require(tokens and tokens[0] == meta['snapshot_sha256'], 'Snapshot .sha256 sidecar disagrees with benchmark metadata.')
    else:
        _require(not required, 'Pinned snapshot has no .sha256 sidecar; run prepare_part2_snapshot.py to prepare its verified companions.')


def load_benchmark(root=DEFAULT_ROOT, version='v2', require_raw=False):
    """Load A's exact processed rows and enforce identity, grouping, and counts."""
    root = Path(root).resolve()
    meta = _metadata(root, version)
    common, _, _ = _a(root)
    prompts_path = root / 'data/processed' / f'prompts_{version}.csv'
    split_path = root / 'data/processed' / f'split_{version}.csv'
    prompts, splits = _csv(prompts_path), _csv(split_path)
    required = {'prompt_id', 'date', 'round', 'prompt', 'category', 'n_answers'} | {'n_' + tier for tier in common.TIERS}
    _require(prompts and required <= set(prompts[0]), 'A prompt CSV is empty or missing required columns.')
    _require(splits and {'prompt_id','group_id','split'} <= set(splits[0]), 'A split CSV is empty or missing required columns.')
    split_by_id = {}
    group_split = {}
    for row in splits:
        pid, group, split = row['prompt_id'], row['group_id'], row['split']
        _require(pid and pid not in split_by_id and group and split in {'dev','test'}, 'Duplicate/invalid split row.')
        _require(group not in group_split or group_split[group] == split, 'A group crosses dev and test.')
        group_split[group] = split
        split_by_id[pid] = row
    ids, dates, normalized_groups, group_norms = set(), set(), {}, {}
    result = []
    for row in prompts:
        pid = row['prompt_id']
        _require(pid and pid not in ids and pid in split_by_id, 'Duplicate prompt ID or prompt absent from split.')
        try:
            when = date.fromisoformat(row['date'])
            round_number = int(row['round'])
            counts = [int(row['n_' + tier]) for tier in common.TIERS]
            n_answers = int(row['n_answers'])
        except (ValueError, TypeError) as error:
            raise ValueError('Malformed date, round, or answer counts in A prompt table.') from error
        _require(round_number >= 1 and pid == common.prompt_id(str(when), round_number), 'Prompt ID does not match date/round.')
        _require(n_answers > 0 and all(n >= 0 for n in counts) and sum(counts) == n_answers, 'Answer/tier counts are inconsistent.')
        _require(row['prompt'].strip(), 'Empty prompt text.')
        split = split_by_id[pid]
        key = common.norm(row['prompt'])
        _require(key, 'A prompt normalizes to empty text.')
        _require(key not in normalized_groups or normalized_groups[key] == split['group_id'], 'Identical normalized prompt text occurs in different groups.')
        _require(split['group_id'] not in group_norms or group_norms[split['group_id']] == key, 'A group contains different normalized prompt texts.')
        normalized_groups[key] = split['group_id']
        group_norms[split['group_id']] = key
        result.append({**row, 'split': split['split'], 'group_id': split['group_id']})
        ids.add(pid); dates.add(row['date'])
    _require(ids == set(split_by_id), 'Prompt and split ID sets differ.')
    counts = {name: sum(row['split'] == name for row in result) for name in ['dev','test']}
    _require(len(result) == meta.get('n_prompts') and len(dates) == meta.get('n_dives') and len(group_split) == meta.get('n_groups'), 'Processed counts disagree with A benchmark manifest.')
    _require(counts['dev'] == meta.get('n_dev') and counts['test'] == meta.get('n_test') and all(counts.values()), 'Split counts disagree with A benchmark manifest.')
    cutoff = meta.get('test_cutoff_date')
    try:
        date.fromisoformat(cutoff)
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid A test cutoff date.') from error
    _require(all(row['date'] >= cutoff for row in result if row['split'] == 'test'), 'Test prompt is earlier than A cutoff.')
    pre_cutoff_groups = {row['group_id'] for row in result if row['date'] < cutoff}
    _require(all(row['split'] == ('dev' if row['group_id'] in pre_cutoff_groups else 'test') for row in result), 'Split differs from A date cutoff with whole-group movement to dev.')
    _verify_raw(root, meta, required=require_raw)
    names = [f'data/processed/benchmark_{version}.json', f'data/processed/prompts_{version}.csv',
        f'data/processed/split_{version}.csv', 'scripts/common.py', 'scripts/score.py', 'scripts/run_opus.py']
    files = {name: sha256(root / name) for name in names}
    # Include expected raw identity even before download, so a plan generated
    # without raw data has the same fingerprint once exact raw bytes arrive.
    files['data/raw/' + meta['snapshot']] = meta['snapshot_sha256']
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'prompts': result, 'manifest': meta, 'fingerprint': fingerprint, 'files': files}


@lru_cache(maxsize=1)
def _scorer(root_string, version, fingerprint):
    _, score, _ = _a(Path(root_string))
    return score.Scorer(version)


def get_scorer(root=DEFAULT_ROOT, version='v2'):
    """Return the integrated A Scorer after the stronger manifest-pinned raw check."""
    root = Path(root).resolve()
    benchmark = load_benchmark(root, version, require_raw=True)
    return _scorer(str(root), version, benchmark['fingerprint'])


def direct_messages(prompt, uncommon=False, *, root=None):
    """Use exact A system/direct/uncommon text; never serialize metadata rows."""
    if isinstance(prompt, dict):
        prompt = prompt.get('prompt')
    _require(isinstance(prompt, str) and prompt.strip(), 'Prompt text is required.')
    _, _, source = _a(Path(root) if root is not None else DEFAULT_ROOT)
    method = 'uncommon' if uncommon else 'direct'
    return [{'role': 'system', 'content': source.SYSTEM},
        {'role': 'user', 'content': source.METHODS[method].format(prompt=prompt)}]


def clean_answer(raw, *, root=None):
    _require(isinstance(raw, str), 'Raw model output must be a string.')
    _, _, source = _a(Path(root) if root is not None else DEFAULT_ROOT)
    return source.clean(raw)


def _atomic_bytes(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _require(path.read_bytes() == body, f'Existing file differs; refusing overwrite: {path.name}')
        return
    temp = path.with_name(path.name + '.part')
    temp.write_bytes(body)
    temp.replace(path)


def prepare_snapshot(root=DEFAULT_ROOT, version='v2', source_dir=None):
    """Restore the benchmark's exact known Git commit, never latest/main."""
    root = Path(root).resolve()
    meta = _metadata(root, version)
    _require(meta['snapshot_sha256'] == PINNED_SNAPSHOT_SHA256 and meta['snapshot'].endswith('_' + PINNED_COMMIT[:7] + '.csv.gz'),
        'This helper only restores the verified 008cde3 snapshot. A different benchmark needs a separately verified full commit, never a latest fallback.')
    raw_dir = root / 'data/raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / meta['snapshot']
    _verify_raw(root, meta, required=False)
    source_dir = Path(source_dir) if source_dir is not None else None
    base = f'https://raw.githubusercontent.com/{SOURCE_REPO}/{PINNED_COMMIT}/'
    source_manifest_name = meta['snapshot'].replace('.csv.gz', '.manifest.json')
    # A complete verified existing installation is read-only and needs no network.
    enriched_path = raw_dir / source_manifest_name
    notice_candidates = [raw_dir / 'DATA-NOTICE.md', raw_dir / ('DATA-NOTICE_' + PINNED_COMMIT[:7] + '.md')]
    if out.exists() and enriched_path.exists() and any(p.exists() and sha256(p) == PINNED_NOTICE_SHA256 for p in notice_candidates):
        enriched = _json(enriched_path)
        _require(enriched.get('source_commit') == PINNED_COMMIT and enriched.get('files', {}).get('csv_gz', {}).get('sha256') == meta['snapshot_sha256'], 'Existing snapshot source manifest conflicts with the fixed pin.')
        _atomic_bytes(Path(str(out) + '.sha256'), (meta['snapshot_sha256'] + '  ' + out.name + '\n').encode())
        _verify_raw(root, meta, required=True)
        return {'status':'reused_verified_snapshot','snapshot':str(out),'sha256':meta['snapshot_sha256'],'source_commit':PINNED_COMMIT,'bytes':out.stat().st_size}
    retrievals = []
    def obtain(relative, local_name):
        url = base + relative
        if source_dir is not None:
            path = source_dir / local_name
            _require(path.is_file(), f'Verified source directory is missing {local_name}.')
            body = path.read_bytes()
            mode = 'copied_from_supplied_verified_directory'
        else:
            req = Request(url, headers={'User-Agent':'CS571-Part2-integration/0.1 (university research; pinned snapshot)'})
            with urlopen(req, timeout=60) as response:
                body = response.read()
                _require(response.status == 200, f'Source download failed: {relative}')
            mode = 'downloaded_from_pinned_commit'
        retrievals.append({'url':url,'sha256':hashlib.sha256(body).hexdigest(),'bytes':len(body),'mode':mode,
            'retrieved_at_utc':datetime.now(timezone.utc).isoformat()})
        return body
    manifest_bytes = obtain('data/manifest.json', 'source_manifest.json')
    manifest = json.loads(manifest_bytes)
    _require(manifest.get('files', {}).get('csv_gz', {}).get('sha256') == meta['snapshot_sha256'], 'Pinned source manifest does not match benchmark snapshot SHA256.')
    expected_bytes = manifest['files']['csv_gz']['bytes']
    stamp = manifest['generated_at'][:19].replace('-', '').replace(':', '')
    _require(meta['snapshot'] == f'krillion-answers_{stamp}Z_{PINNED_COMMIT[:7]}.csv.gz', 'Snapshot timestamp/name differs from the pinned source manifest.')
    notice = obtain('DATA-NOTICE.md', 'DATA-NOTICE.md')
    _require(hashlib.sha256(notice).hexdigest() == PINNED_NOTICE_SHA256, 'Pinned source data notice hash changed.')
    body = out.read_bytes() if out.exists() else obtain('data/krillion-answers.csv.gz', meta['snapshot'])
    _require(len(body) == expected_bytes and hashlib.sha256(body).hexdigest() == meta['snapshot_sha256'], 'Downloaded bytes do not match both source manifest and benchmark pin; not activating snapshot.')
    # Verify everything first, then activate companions and data. Existing
    # differing snapshots/sidecars are never overwritten.
    enriched = json.dumps({**manifest, 'source_commit':PINNED_COMMIT}, indent=2).encode() + b'\n'
    _atomic_bytes(enriched_path, enriched)
    _atomic_bytes(Path(str(out) + '.sha256'), (meta['snapshot_sha256'] + '  ' + out.name + '\n').encode())
    notice_path = raw_dir / 'DATA-NOTICE.md'
    if notice_path.exists() and notice_path.read_bytes() != notice:
        notice_path = raw_dir / ('DATA-NOTICE_' + PINNED_COMMIT[:7] + '.md')
    _atomic_bytes(notice_path, notice)
    _atomic_bytes(out, body)
    provenance = {'source_repository':SOURCE_REPO,'source_commit':PINNED_COMMIT,'benchmark_version':version,
        'snapshot':out.name,'snapshot_sha256':meta['snapshot_sha256'],'source_manifest_sha256':hashlib.sha256(manifest_bytes).hexdigest(),
        'data_notice_file':notice_path.name,'data_notice_sha256':PINNED_NOTICE_SHA256,'retrievals':retrievals}
    provenance_path = raw_dir / (out.name + '.part2-provenance.json')
    if not provenance_path.exists():
        _atomic_bytes(provenance_path, json.dumps(provenance, indent=2).encode() + b'\n')
    _verify_raw(root, meta, required=True)
    return {'status':'prepared_exact_snapshot','snapshot':str(out),'sha256':meta['snapshot_sha256'],
        'source_commit':PINNED_COMMIT,'bytes':len(body),'notice':str(notice_path)}
