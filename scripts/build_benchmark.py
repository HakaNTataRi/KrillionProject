"""Snapshot -> benchmark files in data/processed/: prompt table, dev/test split, and a metadata file.

Run:  python scripts/build_benchmark.py                 (newest snapshot, version v1, newest 20% of dives = test)
      python scripts/build_benchmark.py --version v2 --cutoff-date 2026-09-22   (dives on/after the date = test)
      python scripts/build_benchmark.py --version v3 --snapshot data/raw/<file>.csv.gz
Outputs are never overwritten: a new build needs a new --version.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from common import PROCESSED, TIERS, daily_rows, newest_snapshot, norm, prompt_id, verified

ap = argparse.ArgumentParser()
ap.add_argument("--version", default="v1")
ap.add_argument("--snapshot", type=Path, default=None)
ap.add_argument("--test-frac", type=float, default=0.2, help="share of the newest dives that become test")
ap.add_argument("--cutoff-date", type=date.fromisoformat, default=None,
                help="dives on/after this date (YYYY-MM-DD) are test; overrides --test-frac")
args = ap.parse_args()

snap = verified(args.snapshot or newest_snapshot())
out_prompts = PROCESSED / f"prompts_{args.version}.csv"
out_split = PROCESSED / f"split_{args.version}.csv"
out_meta = PROCESSED / f"benchmark_{args.version}.json"
for p in (out_prompts, out_split, out_meta):
    if p.exists():
        raise SystemExit(f"{p.name} exists; benchmark files are immutable, use a new --version")

# 1. Prompt table: one row per daily prompt with its tier counts.
info, tiers = {}, defaultdict(Counter)
for r in daily_rows(snap):
    pid = prompt_id(r["game_id"], r["round"])
    info[pid] = (r["game_id"], int(r["round"]), r["prompt"], r["category"])
    tiers[pid][r["tier"]] += 1
pids = sorted(info)  # ids start with the date, so this is chronological

# 2. Near-duplicate groups. shortcut: groups only prompts whose text is identical after norm()
#    (e.g. 'ends in "-ium"' vs 'ends in -ium'); upgrade to answer-overlap matching if reworded repeats show up.
group_of, by_text = {}, {}
for pid in pids:
    key = norm(info[pid][2])
    by_text.setdefault(key, f"g{len(by_text):04d}")
    group_of[pid] = by_text[key]

# 3. Split by date: dives on/after the cutoff are test; a group touching dev goes entirely to dev.
#    Cutoff = --cutoff-date if given (e.g. a model's release date), else the newest test_frac of dives.
dates = sorted({info[p][0] for p in pids})
cutoff = str(args.cutoff_date) if args.cutoff_date else dates[-max(1, math.ceil(args.test_frac * len(dates)))]
if not dates[0] < cutoff <= dates[-1]:
    raise SystemExit(f"cutoff {cutoff} leaves dev or test empty (dives run {dates[0]} to {dates[-1]})")
dev_groups = {group_of[p] for p in pids if info[p][0] < cutoff}
split = {p: "test" if info[p][0] >= cutoff and group_of[p] not in dev_groups else "dev" for p in pids}

# Self-checks before writing anything.
assert all(sum(tiers[p].values()) > 0 for p in pids), "a prompt with no answers"
assert set().union(*(tiers[p] for p in pids)) <= set(TIERS), "unexpected tier code"
assert all(info[p][0] >= cutoff for p in pids if split[p] == "test")
assert not {group_of[p] for p in pids if split[p] == "test"} & dev_groups, "a group crosses the split"

PROCESSED.mkdir(parents=True, exist_ok=True)
with open(out_prompts, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["prompt_id", "date", "round", "prompt", "category", "n_answers"] + [f"n_{t}" for t in TIERS])
    for p in pids:
        w.writerow([p, *info[p], sum(tiers[p].values())] + [tiers[p][t] for t in TIERS])
with open(out_split, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["prompt_id", "group_id", "split"])
    w.writerows([p, group_of[p], split[p]] for p in pids)

counts = Counter(split.values())
moved = sum(1 for p in pids if info[p][0] >= cutoff and split[p] == "dev")
meta = {"version": args.version, "snapshot": snap.name,
        "snapshot_sha256": Path(str(snap) + ".sha256").read_text().split()[0],
        "test_cutoff_date": cutoff, "cutoff_rule": "fixed date" if args.cutoff_date else f"newest {args.test_frac:.0%} of dives",
        "n_dives": len(dates),
        "n_prompts": len(pids), "n_dev": counts["dev"], "n_test": counts["test"],
        "n_moved_to_dev_as_duplicates": moved, "n_groups": len(by_text)}
out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print(json.dumps(meta, indent=2))
