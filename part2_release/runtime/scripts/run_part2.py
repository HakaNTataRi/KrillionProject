#!/usr/bin/env python3
"""Role B entry point: teammate A benchmark -> local/API inference -> A scoring."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def common(p):
    p.add_argument('--models', type=Path, default=Path('configs/part2/model_mac.json'))
    p.add_argument('--protocol', type=Path, default=Path('configs/part2/protocol_full.json'))
    p.add_argument('--out', type=Path, default=Path('results/part2/full_mac'))
    p.add_argument('--limit', type=int)
    p.add_argument('--runs', type=int)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--pilot', action='store_true')


def absolute(path):
    return path.resolve() if path.is_absolute() else (ROOT/path).resolve()


def make_plan(args, stage):
    from part2.runner import plan
    return plan(ROOT, absolute(args.models), absolute(args.protocol), stage=stage,
                frozen_path=absolute(args.out)/'frozen_protocol.json' if stage=='test' else None,
                limit=args.limit, runs=args.runs, seed=args.seed, pilot=args.pilot)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare-data',help='Restore the exact snapshot pinned by A; never fetch latest as a substitute.')
    prepare.add_argument('--offline',action='store_true')
    audit=sub.add_parser('audit')
    audit.add_argument('--version',default='v2')
    audit.add_argument('--prompts-only',action='store_true')
    command=sub.add_parser('plan');common(command);command.add_argument('--stage',choices=['dev','test'],default='dev')
    for name in ['dev','test','all']:
        command=sub.add_parser(name);common(command);command.add_argument('--max-api-calls',type=int)
    command=sub.add_parser('freeze');common(command)
    for name in ['score','report']:
        command=sub.add_parser(name);command.add_argument('--out',type=Path,required=True)
    args=p.parse_args(argv)
    try:
        if args.command=='prepare-data':
            cmd=[sys.executable,str(ROOT/'scripts/prepare_part2_snapshot.py')]
            if args.offline:cmd.append('--offline')
            return subprocess.run(cmd,cwd=ROOT).returncode
        if args.command=='audit':
            from part2.benchmark import load_benchmark
            b=load_benchmark(ROOT,version=args.version,require_raw=not args.prompts_only)
            result={'status':'passed','fingerprint':b['fingerprint'],'prompts':len(b['prompts']),
                    'split_counts':{s:sum(x['split']==s for x in b['prompts']) for s in ['dev','test']},
                    'raw_required':not args.prompts_only}
        elif args.command=='plan':
            value=make_plan(args,args.stage)
            out=absolute(args.out);out.mkdir(parents=True,exist_ok=True)
            target=out/('plan_'+args.stage+'.json')
            target.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
            result={'stage':args.stage,'plan_id':value.get('plan_id'),'budget':value.get('budget'),
                    'prompts':len(value.get('prompts',[])),'model_calls_made':0,'plan':str(target)}
        elif args.command=='score':
            from part2.report import evaluate_run
            result=evaluate_run(absolute(args.out),ROOT)
        elif args.command=='report':
            from part2.report import build_report
            result=build_report(absolute(args.out),ROOT)
        elif args.command=='freeze':
            from part2.runner import freeze
            result=freeze(absolute(args.out)/'dev',ROOT,absolute(args.models),absolute(args.protocol),absolute(args.out)/'frozen_protocol.json')
        else:
            from part2.runner import run, freeze
            from part2.report import evaluate_run, build_report
            def execute(stage):
                value=make_plan(args,stage)
                if any(m['backend'] in {'anthropic','openai_compatible'} for m in value['models']):
                    if args.max_api_calls is None or args.max_api_calls<1:
                        raise ValueError('API execution requires a positive --max-api-calls cumulative cap. No API request was sent.')
                return run(value,absolute(args.out)/stage,api_call_cap=args.max_api_calls)
            if args.command=='all':
                execute('dev');evaluate_run(absolute(args.out)/'dev',ROOT)
                if not (args.pilot or args.limit is not None):
                    freeze(absolute(args.out)/'dev',ROOT,absolute(args.models),absolute(args.protocol),absolute(args.out)/'frozen_protocol.json')
                    execute('test');evaluate_run(absolute(args.out)/'test',ROOT)
                result=build_report(absolute(args.out),ROOT)
            else:result=execute(args.command)
        print(json.dumps(result,ensure_ascii=False,indent=2,default=str))
        return 0
    except Exception as exc:
        # Backends sanitize errors; never dump request objects or credential values.
        print('ERROR: '+str(exc),file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
