import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from part3.core import parse_candidates, parse_judgments, select, judge_messages
from part3.wikidata import query_for, verify
from part3.run import Caller, freeze, run, ROOT


def pool(probability=.01):
    return json.dumps({'candidates': [{'answer': 'Kenya', 'probability': .5}, {'answer': 'Comoros', 'probability': probability}]})


class FakeBackend:
    def describe(self):
        return {'is_mock': True}

    def generate(self, messages, decoding, seed):
        user = json.loads(messages[-1]['content'])
        raw = json.dumps({'decisions': [{'id': c['id'], 'valid': c['id'] == 'c0'} for c in user['candidates']]}) if 'candidates' in user else pool()
        return {'raw_text': raw, 'finish_reason': 'stop', 'input_tokens': 10, 'output_tokens': 20}


class PolicyTests(unittest.TestCase):
    def test_selection(self):
        cs = parse_candidates(pool(), 2)
        self.assertEqual(select(cs)['answer'], 'Comoros')
        self.assertEqual(select(cs, {'c0': True})['answer'], 'Kenya')
        self.assertIsNone(select(cs, {}))
        self.assertEqual(select(parse_candidates(pool(.5), 2))['id'], 'c0')

    def test_duplicates(self):
        cs = parse_candidates(pool().replace('Comoros', ' KENYA '), 2)
        self.assertEqual(len(cs), 1)
        self.assertEqual(cs[0]['probability'], .5)

    def test_bad_probabilities(self):
        for value in [True, -1, 2, float('nan'), float('inf'), '0.2', None]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_candidates(pool(value), 2)

    def test_shapes(self):
        for raw in ['[]', '{"candidates":null}', '{}', 'preamble ' + pool(), pool()]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_candidates(raw, 3)
        self.assertEqual(len(parse_candidates('```json\n' + pool() + '\n```', 2)), 2)

    def test_judge(self):
        cs = parse_candidates(pool(), 2)
        for ds in [[{'id': 'c0', 'valid': True}], [{'id': 'c0', 'valid': True}, {'id': 'c0', 'valid': False}], [{'id': 'c0', 'valid': 1}, {'id': 'c1', 'valid': True}]]:
            with self.assertRaises(ValueError):
                parse_judgments(json.dumps({'decisions': ds}), cs)
        self.assertNotIn('probability', json.dumps(judge_messages('question', cs)))

    def test_kb(self):
        cs = parse_candidates(pool(), 2)
        self.assertEqual(verify(cs, None), {'c0': None, 'c1': None})
        self.assertEqual(verify(cs, {'entities': {'Q1': ['kenya']}}), {'c0': True, 'c1': None})
        with self.assertRaises(ValueError):
            query_for({'relation': 'instance_of', 'entity': 'Q1 } UNION {'})

    def test_truncation(self):
        class Truncated(FakeBackend):
            def generate(self, *args, **kwargs):
                return {'raw_text': pool(), 'finish_reason': 'length'}
        ledger = io.StringIO()
        raw, error = Caller(Truncated(), {}, 2, ledger).call('id', [], 1)
        self.assertIsNone(raw)
        self.assertIn('length', error)
        self.assertEqual(len(ledger.getvalue().splitlines()), 1)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = json.loads((ROOT / 'part3/config.json').read_text())
            cfg.update(candidate_count=2, repeats=1)
            (tmp / 'config.json').write_text(json.dumps(cfg))
            freeze(tmp / 'config.json', ROOT / 'part2_release/runtime/configs/part2/model_mac.json', 'open_mac', tmp, tmp / 'freeze.json', [])
            with self.assertRaises(ValueError):
                run(tmp / 'freeze.json', tmp / 'test', 'test', 1, FakeBackend())
            run(tmp / 'freeze.json', tmp / 'dev', 'dev', 2, FakeBackend())
            with (tmp / 'dev/answers.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6)
            self.assertEqual([r['answer'] for r in rows[:3]], ['Comoros', '', 'Kenya'])
            self.assertEqual(len({r['generation_call_id'] for r in rows}), 2)
            summary = json.loads((tmp / 'dev/summary.json').read_text())
            self.assertEqual(summary['attempted_calls'], 4)
            self.assertEqual(summary['output_tokens'], 80)
            self.assertIsNone(summary['cost_usd'])
            with self.assertRaises(FileExistsError):
                run(tmp / 'freeze.json', tmp / 'dev', 'dev', 1, FakeBackend())
            manifest = json.loads((tmp / 'freeze.json').read_text())
            manifest['payload']['config']['candidate_count'] = 3
            (tmp / 'freeze.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                run(tmp / 'freeze.json', tmp / 'bad', 'dev', 1, FakeBackend())


if __name__ == '__main__':
    unittest.main()
