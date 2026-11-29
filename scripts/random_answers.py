"""Sanity check for the dataset: type a prompt, get up to 3 random accepted answers per rarity tier.

Run:  python scripts/random_answers.py      (blank line or Ctrl+C to quit)
Reads the newest snapshot in data/raw/. Too Clever is skipped on purpose.
"""
import csv
import difflib
import gzip
import random
import sys
from collections import defaultdict
from pathlib import Path

TIERS = [("krillion", "One in a Krillion", 100), ("deepcut", "Deep Cut", 85), ("rare", "Rare", 60),
         ("schooler", "Schooler", 30), ("plankton", "Plankton", 10)]
N_PER_TIER = 3  # how many random answers to show per tier

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles choke on accented answers otherwise
snap = sorted((Path(__file__).resolve().parents[1] / "data" / "raw").glob("krillion-answers_*.csv.gz"))[-1]
print(f"loading {snap.name} ...")

# prompt text -> {(mode, game_id, round) -> {tier -> [answers]}}; a prompt can repeat across games.
games = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
with gzip.open(snap, "rt", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        games[r["prompt"]][(r["mode"], r["game_id"], r["round"])][r["tier"]].append(r["answer"])
prompts = list(games)
lower = [p.lower() for p in prompts]
print(f"{len(prompts)} prompts loaded. Type part of a prompt, e.g. 'bird of prey'.\n")


def pick(query):
    """Return one prompt for the query, asking the user to choose if several match."""
    q = query.lower().strip()
    hits = [p for p, l in zip(prompts, lower) if q in l]
    if not hits:
        hits = [prompts[lower.index(m)] for m in difflib.get_close_matches(q, lower, n=5, cutoff=0.4)]
        if not hits:
            print("  no matching prompt\n")
            return None
    if len(hits) == 1:
        return hits[0]
    for i, p in enumerate(hits[:15], 1):
        print(f"  {i}. {p}")
    choice = input("  pick a number: ").strip()
    return hits[int(choice) - 1] if choice.isdigit() and 1 <= int(choice) <= min(len(hits), 15) else None


while True:
    try:
        query = input("prompt> ")
    except (EOFError, KeyboardInterrupt):
        break
    if not query.strip():
        break
    prompt = pick(query)
    if prompt is None:
        continue
    key = max(games[prompt])  # if the prompt ran more than once, use the newest game
    tiers = games[prompt][key]
    print(f"\n  {prompt}   [{key[0]} {key[1]}, round {key[2]}, {sum(map(len, tiers.values())):,} answers]")
    for code, label, pts in TIERS:
        answers = tiers.get(code, [])
        unique = list(dict.fromkeys(answers))  # drop repeats so the same answer can't show up twice
        if unique:
            shown = ", ".join(random.sample(unique, min(N_PER_TIER, len(unique))))
        else:
            shown = "(none in this tier)"
        print(f"  {label:<18} {pts:>3}  {shown}   ({len(answers):,} in tier)")
    print()