"""Write a model-free example results file, so the pipeline can be tested end to end before real models run.

Run:  python scripts/example_baselines.py   ->  results/example_baselines.csv
Then: python scripts/score.py results/example_baselines.csv
Methods (model = "none"), one answer per prompt:
  plankton  - a Plankton answer from the sheet (expected: ~100% valid, mean ~10)
  random    - a random answer from the sheet (expected: 100% valid, mean near the sheet's average, mostly Deep Cut)
  made_up   - an answer that is never on a sheet (expected: 0% valid, mean 0)
These are pipeline checks, not real baselines: the first two read the answer sheet.
"""
import csv
import random

from common import ROOT
from score import Scorer

print("loading the answer sheets (about a minute) ...")
s = Scorer("v2")
rng = random.Random(0)

# Check: every answer on a sheet scores at least its own tier's points (higher only if two spellings collide).
for pid, sheet in s.sheet.items():
    for answer, tier, points in sheet.values():
        assert s.score(pid, answer)[2] >= points, (pid, answer)
assert s.score("2026-07-16_r2", "Kenya")[0] and not s.score("2026-07-16_r2", "Atlantis")[0]

rows = []
for pid in sorted(s.split):
    entries = sorted(s.sheet[pid].values())
    plankton = [a for a, t, _ in entries if t == "plankton"]
    rows.append([pid, "none", "plankton", 0, plankton[0] if plankton else ""])
    rows.append([pid, "none", "random", 0, rng.choice(entries)[0]])
    rows.append([pid, "none", "made_up", 0, "Zzyzx Placeholder Answer"])

out = ROOT / "results" / "example_baselines.csv"
out.parent.mkdir(exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["prompt_id", "model", "method", "run", "answer"])
    w.writerows(rows)
print(f"self-checks passed; wrote {len(rows)} rows to {out.relative_to(ROOT)}")
