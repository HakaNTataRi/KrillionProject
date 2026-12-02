"""Infrastructure fixtures: these tests never execute a research model or API."""
import copy
import csv
import json
from pathlib import Path
import random
import tempfile
import types
import unittest
from unittest.mock import patch

from part2 import runner as r
from krillion_part2.backends import GenerationError


class FakeBackend:
    def __init__(self, cfg, responses=None, hardware='fixture-cpu'):
        self.cfg = cfg; self.responses = responses or []; self.count = 0; self.hardware = hardware

    def describe(self):
        return {'backend': self.cfg['backend'], 'model': self.cfg['model'], 'model_sha256': 'fixture-weight-hash', 'hardware': self.hardware}

    def generate(self, messages, decoding, seed):
        self.count += 1
        response = self.responses.pop(0) if self.responses else 'Answer: Rare bird.'
        if isinstance(response, Exception): raise response
        if isinstance(response, dict): return response
        return {'raw_text': response, 'input_tokens': 20, 'output_tokens': 3,
                'finish_reason': 'end_turn' if self.cfg['backend'] == 'anthropic' else 'stop',
                'effective_params': decoding, 'backend_metadata': {'returned_model': self.cfg['model']}}


class FakeScorer:
    def score(self, pid, answer):
        return (True, 'rare', 10, 'Rare bird', 'exact') if answer == 'Rare bird' else (False, '', 0, '', '')


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); (self.root / 'data/processed').mkdir(parents=True)
        self.models = self.root / 'models.json'; self.protocol = self.root / 'protocol.json'
        self.model = {'id': 'fixture', 'backend': 'gguf', 'model': 'fixture-model', 'model_sha256': 'fixture-weight-hash'}
        r.write(self.models, {'models': [self.model]})
        reference = {'temperature': 1., 'top_p': 1., 'min_p': 0., 'max_new_tokens': 64,
                     'do_sample': True, 'top_k': 0, 'repetition_penalty': 1., 'config_id': 'temperature_1', 'family': 'temperature'}
        self.config = {'benchmark_version': 'v2', 'repeats': 1, 'seed': 0, 'max_tokens': 64,
                       'decoding_grid': [{**reference, 'temperature': .7, 'config_id': 'temperature_0.7'}, reference], 'reference': reference}
        r.write(self.protocol, self.config)
        self.bundle = {'prompts': [{'prompt_id': 'd1', 'prompt': 'Name a bird', 'split': 'dev', 'group_id': 'g1'},
                                   {'prompt_id': 'd2', 'prompt': 'Name another bird', 'split': 'dev', 'group_id': 'g2'},
                                   {'prompt_id': 't1', 'prompt': 'Name a test bird', 'split': 'test', 'group_id': 'g3'}],
                       'fingerprint': 'fixture-benchmark', 'files': {'raw': 'pinned-fixture'}, 'manifest': {'snapshot': 'fixture'}}
        for target, value in [('source_hashes', {'fixture_source': 'fixed'}), ('benchmark.load_benchmark', self.bundle), ('benchmark.get_scorer', FakeScorer())]:
            p = patch('part2.runner.' + target, return_value=value); p.start(); self.addCleanup(p.stop)
        for target, fn in [('benchmark.direct_messages', lambda p, uncommon=False, root=None: [{'role': 'system', 'content': 'one answer'}, {'role': 'user', 'content': p['prompt'] + (' uncommon' if uncommon else '')}]),
                           ('benchmark.clean_answer', lambda raw, root=None: raw.splitlines()[-1].removeprefix('Answer: ').rstrip('.') if raw else '')]:
            p = patch('part2.runner.' + target, side_effect=fn); p.start(); self.addCleanup(p.stop)
        self.sleep = patch('part2.runner.time.sleep'); self.sleep.start(); self.addCleanup(self.sleep.stop)

    def plan(self, **kwargs):
        return r.plan(self.root, self.models, self.protocol, **kwargs)

    def execute(self, value=None, out='dev', backend=None, **kwargs):
        backend = backend or FakeBackend(self.model)
        r.run(value or self.plan(), self.root / 'runs' / out, backend_factory=lambda cfg: backend, progress=None, **kwargs)
        return backend

    def score(self, out='dev'):
        directory = self.root / 'runs' / out; source = r.csv_rows(directory / 'results.csv'); scored = []
        for row in source:
            valid, tier, points, matched, rule = FakeScorer().score(row['prompt_id'], row['answer'])
            scored.append({**row, 'valid': valid, 'tier': tier, 'points': points, 'matched': matched, 'rule': rule})
        with (directory / 'results_scored.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(scored[0])); writer.writeheader(); writer.writerows(scored)
        r.write(directory / 'evaluation.json', {'execution_status': 'complete', 'results_sha256': r.sha(directory / 'results.csv'),
                'scored_sha256': r.sha(directory / 'results_scored.csv'), 'benchmark_fingerprint': self.bundle['fingerprint']})

    def freeze(self):
        return r.freeze(self.root / 'runs/dev', self.root, self.models, self.protocol, self.root / 'frozen.json')

    def test_sampling_matches_a_and_reference_is_shared(self):
        value = self.plan(limit=1, seed=0)
        self.assertEqual([p['prompt_id'] for p in value['prompts']], sorted(random.Random(0).sample(['d1', 'd2'], 1)))
        self.assertTrue(value['pilot'])
        value = self.plan()
        self.assertEqual(len(value['calls']), 6); self.assertEqual(len(value['expected_outcomes']), 8)
        first = value['expected_outcomes'][:4]
        self.assertEqual(first[1]['call_id'], first[2]['call_id'])
        self.assertEqual({c['seed'] for c in value['calls'][:3]}, {value['calls'][0]['seed']})
        self.assertNotIn('Rare bird', json.dumps(value['calls']))

    def test_completed_resume_uses_no_backend_and_detects_tamper(self):
        value = self.plan(); backend = self.execute(value)
        self.assertEqual(backend.count, 6)
        result = r.run(value, self.root / 'runs/dev', backend_factory=lambda _: self.fail('must not reload'), progress=None)
        self.assertTrue(result['reused'])
        with (self.root / 'runs/dev/results.csv').open('a') as f: f.write('tamper')
        with self.assertRaisesRegex(ValueError, 'evidence'): self.execute(value)

    def test_truncation_is_zero_and_wrong_answer_is_never_retried(self):
        backend = FakeBackend(self.model, [{'raw_text': 'Rare bird', 'finish_reason': 'length'}, 'Wrong bird'])
        self.execute(backend=backend)
        observed = r.csv_rows(self.root / 'runs/dev/results.csv')
        self.assertEqual(observed[0]['answer'], ''); self.assertEqual(observed[0]['failure_reason'], 'truncated')
        self.assertEqual(observed[1]['answer'], 'Wrong bird'); self.assertEqual(backend.count, 6)

    def test_cache_recovers_finished_call_without_reroll(self):
        value = self.plan(); self.execute(value)
        out = self.root / 'runs/dev'; calls = r.rows(out / 'calls.jsonl')
        (out / 'calls.jsonl').write_text(''.join(r.canonical(c) + '\n' for c in calls[1:]))
        manifest = r.read(out / 'manifest.json'); manifest['execution_status'] = 'running'; r.write(out / 'manifest.json', manifest)
        self.execute(value, backend=FakeBackend(self.model, [RuntimeError('no call expected')]))
        self.assertEqual(len(r.rows(out / 'calls.jsonl')), 6)

    def test_uncertain_attempt_is_not_reissued(self):
        value = self.plan(); backend = FakeBackend(self.model, [RuntimeError('process interrupted')])
        with self.assertRaisesRegex(RuntimeError, 'interrupted'): self.execute(value, backend=backend)
        with self.assertRaisesRegex(ValueError, 'uncertain'): self.execute(value)

    def api(self):
        self.model = {'id': 'fixture', 'backend': 'anthropic', 'model': 'fixture-api', 'max_new_tokens': 4000}
        r.write(self.models, {'models': [self.model]})

    def test_api_unsupported_grid_excluded_from_scorer_csv(self):
        self.api(); value = self.plan()
        self.assertEqual({o['method'] for o in value['expected_outcomes']}, {'direct', 'uncommon'})
        self.assertEqual(len(value['unsupported_settings']), 2)
        self.assertEqual(value['budget']['generation_call_upper_bound'], 4)
        with self.assertRaisesRegex(ValueError, 'explicit api_call_cap'): self.execute(value)
        self.execute(value, api_call_cap=4); self.score(); frozen = self.freeze()
        self.assertIsNone(frozen['selected']['fixture']['decoding'])
        test = self.plan(stage='test', frozen_path=self.root / 'frozen.json')
        self.assertEqual(len(test['calls']), 2)

    def test_actual_anthropic_adapter_stop_contract_preserves_clean_answer(self):
        from part2.backends import AnthropicBackend
        self.api(); value = self.plan(limit=1)
        backend = AnthropicBackend(self.model)
        response = types.SimpleNamespace(model='fixture-api', content=[types.SimpleNamespace(type='text', text='Answer: Rare bird.')],
                                         stop_reason='end_turn', usage=types.SimpleNamespace(input_tokens=20, output_tokens=4))
        backend._client = types.SimpleNamespace(messages=types.SimpleNamespace(create=lambda **kwargs: response))
        backend._sdk = types.SimpleNamespace(APIConnectionError=ConnectionError, APITimeoutError=TimeoutError)
        desc = next(c for c in value['calls'] if not c['unsupported_reason'])
        record = r._new_record(desc)
        record.update(backend.generate(desc['messages'], desc['decoding'], desc['seed']))
        self.assertEqual(record['finish_reason'], 'stop')
        outcome = r._result(value['expected_outcomes'][0], record, self.root)
        self.assertEqual(outcome['answer'], 'Rare bird')
        self.assertEqual(outcome['stop_reason'], 'end_turn')

    def test_actual_anthropic_fatal_error_stops_after_one_attempt(self):
        from part2.backends import AnthropicBackend
        self.api(); value = self.plan(limit=1)
        backend = AnthropicBackend(self.model)
        class Unauthorized(Exception):
            status_code = 401
        def reject(**kwargs):
            raise Unauthorized('fixture credential rejection')
        backend._client = types.SimpleNamespace(messages=types.SimpleNamespace(create=reject))
        backend._sdk = types.SimpleNamespace(APIConnectionError=ConnectionError, APITimeoutError=TimeoutError)
        with patch.object(backend, 'preflight', return_value={}):
            with self.assertRaises(GenerationError): self.execute(value, backend=backend, api_call_cap=100)
        attempts = r.rows(self.root / 'runs/dev/attempts.jsonl')
        self.assertEqual(len(attempts), 1)
        completed = [c for c in r.rows(self.root / 'runs/dev/calls.jsonl') if c['status'] == 'error']
        self.assertEqual(len(completed), 1); self.assertTrue(completed[0]['fatal'])

    def test_cap_after_known_retryable_failure_resumes_remaining_attempts(self):
        self.api(); value = self.plan(limit=1)
        backend = FakeBackend(self.model, [GenerationError('temporary', retryable=True), GenerationError('temporary', retryable=True), 'Rare bird', 'Rare bird'])
        with self.assertRaisesRegex(ValueError, 'cap reached'): self.execute(value, backend=backend, api_call_cap=1)
        self.execute(value, backend=backend, api_call_cap=4)
        self.assertEqual(backend.count, 4)
        attempts = r.rows(self.root / 'runs/dev/attempts.jsonl')
        self.assertEqual([a['attempt'] for a in attempts], [1, 2, 3, 1])

    def test_api_cap_counts_other_stage_starts(self):
        self.api(); value = self.plan(limit=1)
        other = self.root / 'runs/previous'; other.mkdir(parents=True)
        r.append(other / 'attempts.jsonl', {'backend': 'anthropic'})
        with self.assertRaisesRegex(ValueError, 'cap reached'): self.execute(value, api_call_cap=1)
        self.assertEqual(r.rows(self.root / 'runs/dev/attempts.jsonl'), [])

    def test_freeze_selects_and_locks_test_once(self):
        self.execute(); self.score(); frozen = self.freeze()
        self.assertEqual(frozen['selected']['fixture']['decoding']['config_id'], 'temperature_0.7')
        value = self.plan(stage='test', frozen_path=self.root / 'frozen.json')
        self.execute(value, out='test')
        with self.assertRaisesRegex(ValueError, 'already registered'): self.execute(value, out='another_test')

    def test_pilot_cannot_freeze_and_all_truncated_cannot_win(self):
        self.execute(self.plan(limit=1))
        with self.assertRaisesRegex(ValueError, 'non-pilot'): self.freeze()
        self.root.joinpath('runs/dev').rename(self.root / 'runs/pilot')
        backend = FakeBackend(self.model, [{'raw_text': 'Rare bird', 'finish_reason': 'length'}] * 6)
        self.execute(backend=backend); self.score()
        with self.assertRaisesRegex(ValueError, 'No usable decoding'): self.freeze()

    def test_frozen_runtime_drift_is_rejected_before_generation(self):
        self.execute(); self.score(); self.freeze()
        value = self.plan(stage='test', frozen_path=self.root / 'frozen.json')
        with self.assertRaisesRegex(ValueError, 'runtime differs'): self.execute(value, out='test', backend=FakeBackend(self.model, hardware='other-machine'))

    def test_data_and_frozen_tampering_rejected(self):
        value = self.plan()
        self.bundle['fingerprint'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'Benchmark changed'): self.execute(value)
        self.bundle['fingerprint'] = 'fixture-benchmark'; self.execute(); self.score(); self.freeze()
        value = self.plan(stage='test', frozen_path=self.root / 'frozen.json')
        frozen = r.read(self.root / 'frozen.json'); frozen['seed'] = 5; r.write(self.root / 'frozen.json', frozen)
        with self.assertRaisesRegex(ValueError, 'Frozen file changed'): self.execute(value, out='test')


if __name__ == '__main__': unittest.main()
