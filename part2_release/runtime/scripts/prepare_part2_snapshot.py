#!/usr/bin/env python3
"""Restore A's exact benchmark snapshot; never substitute the repository's latest data."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from part2.benchmark import load_benchmark, prepare_snapshot


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',default='v2')
    parser.add_argument('--source-dir',type=Path,help='Optional already-retrieved pinned source bundle; all pins are still checked.')
    parser.add_argument('--offline',action='store_true',help='Only verify existing pinned raw data; never fetch missing files.')
    args=parser.parse_args(argv)
    try:
        if args.offline:
            bundle=load_benchmark(ROOT,args.version,require_raw=True)
            result={'status':'verified_offline','snapshot':bundle['manifest']['snapshot'],
                    'sha256':bundle['manifest']['snapshot_sha256'],'fingerprint':bundle['fingerprint']}
        else:
            result=prepare_snapshot(ROOT,args.version,args.source_dir)
    except (ValueError,OSError) as error:
        print('ERROR: '+str(error),file=sys.stderr)
        return 2
    print(json.dumps(result,indent=2))
    return 0

if __name__=='__main__':
    raise SystemExit(main())
