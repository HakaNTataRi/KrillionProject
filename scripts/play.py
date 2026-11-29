"""Play Krillion in the terminal against the dataset: a random daily prompt, you type answers, it tells you the tier.

Run:  python scripts/play.py            (optional: python scripts/play.py 42   to fix the random prompts)
Commands at the answer prompt:  ?  = skip to a new prompt,  "Answer" (with quotes) = show a random answer
per tier for this prompt,  blank line = quit.
Matching: case, accents, punctuation and a leading "the" are ignored. No typo correction.
"""
import csv
import gzip
import random
import sys
from collections import defaultdict
from pathlib import Path

from common import norm  # same matching as the scorer

LABELS = {"krillion": "One in a Krillion", "deepcut": "Deep Cut", "rare": "Rare",
          "schooler": "Schooler", "tooclever": "Too Clever", "plankton": "Plankton"}

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if len(sys.argv) > 1:
    random.seed(sys.argv[1])
snap = sorted((Path(__file__).resolve().parents[1] / "data" / "raw").glob("krillion-answers_*.csv.gz"))[-1]
print(f"loading {snap.name} ...")

# (date, round) -> prompt text, and -> {normalized answer: (answer, tier, score)}
prompt_of, answers = {}, defaultdict(dict)
with gzip.open(snap, "rt", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        if r["mode"] != "daily":
            continue
        key = (r["game_id"], r["round"])
        prompt_of[key] = r["prompt"]
        answers[key].setdefault(norm(r["answer"]), (r["answer"], r["tier"], int(r["score"])))

total = 0
while True:
    key = random.choice(list(prompt_of))
    sheet = answers[key]
    print(f"\n{prompt_of[key]}   [dive {key[0]}, round {key[1]}]")
    while True:
        try:
            guess = input("answer> ").strip()
        except (EOFError, KeyboardInterrupt):
            guess = ""
        if not guess:
            print(f"\nfinal score: {total}")
            sys.exit()
        if guess == "?":
            break
        if guess.lower() == '"answer"':  # show one random answer per tier, like random_answers.py
            by_tier = defaultdict(list)
            for answer, tier, _ in sheet.values():
                by_tier[tier].append(answer)
            for tier in ["krillion", "deepcut", "rare", "schooler", "plankton"]:
                pool = by_tier[tier]
                print(f"  {LABELS[tier]:<18} {random.choice(pool) if pool else '(none in this tier)'}   ({len(pool):,} in tier)")
            continue
        hit = sheet.get(norm(guess))
        if hit is None:
            print("  invalid, try again  (? to skip)")
            continue
        answer, tier, score = hit
        total += score
        print(f"  {answer}: {LABELS.get(tier, tier)}, {score} points   (total {total})")
        break
