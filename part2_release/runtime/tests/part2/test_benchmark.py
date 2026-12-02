"""Small offline fixtures for the A-compatible Part 2 benchmark boundary."""
import copy
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

from part2 import benchmark as b

PROJECT = Path(__file__).resolve().parents[2]


def csv_write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer=csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def make_fixture(root):
    (root/'scripts').mkdir(parents=True)
    for name in ['common.py','score.py','run_opus.py']:
        shutil.copy2(PROJECT/'scripts'/name, root/'scripts'/name)
    (root/'data/raw').mkdir(parents=True)
    raw=root/'data/raw/krillion-answers_20261128T084012Z_008cde3.csv.gz'
    raw_fields=['mode','game_id','round','prompt','category','answer','tier','score']
    answers=[
        ['daily','2026-07-16','1','Name a country in Africa','geography','Kenya','plankton','10'],
        ['daily','2026-07-16','1','Name a country in Africa','geography','Gabon','krillion','100'],
        ['daily','2026-07-17','1','Name a road sign','general','Stop','plankton','10'],
        ['daily','2026-07-17','1','Name a road sign','general','Літопис Сірого Ордену','deepcut','85'],
        ['daily','2026-07-17','1','Name a road sign','general','!!!','krillion','100'],
    ]
    with gzip.open(raw,'wt',encoding='utf-8',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(raw_fields);writer.writerows(answers)
    digest=b.sha256(raw)
    Path(str(raw)+'.sha256').write_text(digest+'  '+raw.name+'\n')
    tiers=['krillion','deepcut','rare','schooler','tooclever','plankton']
    rows=[]
    for pid,day,text,n,counts in [('2026-07-16_r1','2026-07-16','Name a country in Africa',2,[1,0,0,0,0,1]),('2026-07-17_r1','2026-07-17','Name a road sign',3,[1,1,0,0,0,1])]:
        row=dict(zip(['prompt_id','date','round','prompt','category','n_answers'],[pid,day,'1',text,'fixture',str(n)]))
        row.update({'n_'+tier:str(value) for tier,value in zip(tiers,counts)});rows.append(row)
    csv_write(root/'data/processed/prompts_v2.csv',list(rows[0]),rows)
    csv_write(root/'data/processed/split_v2.csv',['prompt_id','group_id','split'],[
        {'prompt_id':'2026-07-16_r1','group_id':'g0000','split':'dev'},
        {'prompt_id':'2026-07-17_r1','group_id':'g0001','split':'test'}])
    meta={'version':'v2','snapshot':raw.name,'snapshot_sha256':digest,'test_cutoff_date':'2026-07-17',
          'n_dives':2,'n_prompts':2,'n_dev':1,'n_test':1,'n_groups':2}
    (root/'data/processed/benchmark_v2.json').write_text(json.dumps(meta)+'\n')
    return meta,rows


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.meta,self.rows=make_fixture(self.root)

    def test_valid_bundle_original_rows_and_split(self):
        result=b.load_benchmark(self.root,require_raw=True)
        self.assertEqual(len(result['prompts']),2)
        self.assertEqual(result['manifest'],self.meta)
        self.assertEqual(result['prompts'][0]['n_answers'],'2')
        self.assertEqual(result['prompts'][0]['split'],'dev')
        self.assertEqual(result['files']['data/raw/'+self.meta['snapshot']],self.meta['snapshot_sha256'])

    def test_plan_fingerprint_same_without_raw(self):
        before=b.load_benchmark(self.root)['fingerprint']
        (self.root/'data/raw'/self.meta['snapshot']).unlink()
        after=b.load_benchmark(self.root)['fingerprint']
        self.assertEqual(before,after)
        with self.assertRaisesRegex(ValueError,'missing'):
            b.load_benchmark(self.root,require_raw=True)

    def test_hash_must_match_metadata_not_forged_sidecar(self):
        raw=self.root/'data/raw'/self.meta['snapshot'];raw.write_bytes(b'wrong')
        Path(str(raw)+'.sha256').write_text(b.sha256(raw))
        with self.assertRaisesRegex(ValueError,'benchmark metadata SHA256'):
            b.get_scorer(self.root)

    def test_wrong_sidecar_rejected(self):
        raw=self.root/'data/raw'/self.meta['snapshot']
        Path(str(raw)+'.sha256').write_text('0'*64)
        with self.assertRaisesRegex(ValueError,'sidecar disagrees'):
            b.load_benchmark(self.root,require_raw=True)

    def test_missing_sidecar_blocks_scoring_only(self):
        Path(str(self.root/'data/raw'/self.meta['snapshot'])+'.sha256').unlink()
        b.load_benchmark(self.root)
        with self.assertRaisesRegex(ValueError,'sidecar'):
            b.get_scorer(self.root)

    def test_duplicate_prompt_ids_rejected(self):
        self.rows[1]['prompt_id']=self.rows[0]['prompt_id']
        csv_write(self.root/'data/processed/prompts_v2.csv',list(self.rows[0]),self.rows)
        with self.assertRaisesRegex(ValueError,'Duplicate prompt'):
            b.load_benchmark(self.root)

    def test_unknown_split_id_rejected(self):
        path=self.root/'data/processed/split_v2.csv'
        text=path.read_text().replace('2026-07-17_r1','2026-07-18_r1');path.write_text(text)
        with self.assertRaisesRegex(ValueError,'absent from split'):
            b.load_benchmark(self.root)

    def test_group_cross_split_rejected(self):
        path=self.root/'data/processed/split_v2.csv';path.write_text(path.read_text().replace('g0001','g0000'))
        with self.assertRaisesRegex(ValueError,'crosses dev and test'):
            b.load_benchmark(self.root)

    def test_normalized_duplicate_text_must_share_group(self):
        self.rows[1]['prompt']='The name a country in Africa!!!'
        csv_write(self.root/'data/processed/prompts_v2.csv',list(self.rows[0]),self.rows)
        with self.assertRaisesRegex(ValueError,'normalized prompt text'):
            b.load_benchmark(self.root)

    def test_count_disagreement_rejected(self):
        self.rows[0]['n_answers']='3'
        csv_write(self.root/'data/processed/prompts_v2.csv',list(self.rows[0]),self.rows)
        with self.assertRaisesRegex(ValueError,'counts are inconsistent'):
            b.load_benchmark(self.root)

    def test_incorrect_manifest_counts_rejected(self):
        self.meta['n_dev']=2
        (self.root/'data/processed/benchmark_v2.json').write_text(json.dumps(self.meta))
        with self.assertRaisesRegex(ValueError,'Split counts'):
            b.load_benchmark(self.root)

    def test_source_code_is_in_fingerprint(self):
        before=b.load_benchmark(self.root)['fingerprint']
        with (self.root/'scripts/score.py').open('a') as handle:handle.write('\n# test-only code fingerprint change\n')
        self.assertNotEqual(before,b.load_benchmark(self.root)['fingerprint'])

    def test_only_prompt_text_reaches_model(self):
        row={'prompt':'Name a bird','n_answers':'SECRET_COUNT','answer':'SECRET_ANSWER','tier':'SECRET_TIER'}
        direct=b.direct_messages(row,root=self.root)
        uncommon=b.direct_messages(row,uncommon=True,root=self.root)
        source=b._a(self.root)[2]
        self.assertEqual(direct,[{'role':'system','content':source.SYSTEM},{'role':'user','content':source.METHODS['direct'].format(prompt=row['prompt'])}])
        self.assertEqual(uncommon[1]['content'],source.METHODS['uncommon'].format(prompt=row['prompt']))
        self.assertNotIn('SECRET',str(direct)+str(uncommon))

    def test_answer_cleaner_is_exact_A_function(self):
        source=b._a(self.root)[2]
        for text in ['', 'Answer: Hoatzin', 'Thoughts\nFinal Answer: "Gabon."', '- Stop.']:
            self.assertEqual(b.clean_answer(text,root=self.root),source.clean(text))

    def test_known_common_module_is_not_replaced_globally(self):
        sentinel=types.ModuleType('common');previous=sys.modules.get('common')
        sys.modules['common']=sentinel
        try:
            b.load_benchmark(self.root)
            self.assertIs(sys.modules['common'],sentinel)
        finally:
            if previous is None:sys.modules.pop('common',None)
            else:sys.modules['common']=previous

    def test_scorer_uses_same_exact_and_fallback_policy(self):
        scorer=b.get_scorer(self.root)
        self.assertEqual(scorer.score('2026-07-16_r1','Kenya'),(True,'plankton',10,'Kenya','exact'))
        self.assertEqual(scorer.score('2026-07-17_r1','Stop sign'),(True,'plankton',10,'Stop','category word'))
        self.assertIs(scorer,b.get_scorer(self.root))

    def test_empty_normalization_cannot_match_nonascii_sheet_entry(self):
        scorer=b.get_scorer(self.root)
        self.assertIn('',scorer.sheet['2026-07-17_r1'])  # regression: actual snapshot contains this case
        for answer in ['', '   ', '!!!', 'Літопис Сірого Ордену']:
            self.assertEqual(scorer.score('2026-07-17_r1',answer),(False,'',0,'',''))

    def test_download_helper_refuses_unrecognized_pin(self):
        with patch('part2.benchmark.urlopen',side_effect=AssertionError('No network for unknown pin')):
            with self.assertRaisesRegex(ValueError,'only restores'):
                b.prepare_snapshot(self.root)

    def test_bad_version_path_rejected(self):
        with self.assertRaisesRegex(ValueError,'version'):
            b.load_benchmark(self.root,'../../outside')

    def test_path_escape_in_snapshot_rejected(self):
        self.meta['snapshot']='../escape.csv.gz'
        (self.root/'data/processed/benchmark_v2.json').write_text(json.dumps(self.meta))
        with self.assertRaisesRegex(ValueError,'snapshot filename'):
            b.load_benchmark(self.root)


if __name__=='__main__':unittest.main()
