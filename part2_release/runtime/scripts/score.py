"""Score model answers against the benchmark and print the evaluation metrics.

Run:  python scripts/score.py results/<file>.csv            (benchmark v2)
      python scripts/score.py results/<file>.csv --version v1   (score against another benchmark version)
Input CSV columns:  prompt_id, model, method, run, answer   (one answer per row; empty answer = failed run)
Writes results/<file>_scored.csv (input + valid, tier, points, matched, rule) and prints, per split / model / method:
  n, validity rate, mean score (invalid = 0), mean points of valid answers, and how many matched by a fallback rule.
Matching: exact after norm() first. Only if that fails, three fallback rules try other spellings of the answer
(title: drop "King ..." / "... of Tonga"; category word: drop or add the prompt's last word, "Stop sign" <-> "Stop";
first name: "Chandler Bing" -> "Chandler", character prompts only). A fallback only ever matches an existing sheet entry.
From Python:  from score import Scorer;  Scorer("v2").score("2026-07-16_r2", "Kenya")  -> (True, "plankton", 10, "Kenya", "exact")
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from common import PROCESSED, RAW, daily_rows, norm, prompt_id, verified

REQUIRED = ["prompt_id", "model", "method", "run", "answer"]


class Scorer:
    def __init__(self, version="v2"):
        meta = json.loads((PROCESSED / f"benchmark_{version}.json").read_text(encoding="utf-8"))
        snap = verified(RAW / meta["snapshot"])  # always score against the snapshot the benchmark was built from
        self.split = {r["prompt_id"]: r["split"]
                      for r in csv.DictReader(open(PROCESSED / f"split_{version}.csv", encoding="utf-8"))}
        self.sheet = defaultdict(dict)  # prompt_id -> {normalized answer: (answer, tier, points)}
        for r in daily_rows(snap):
            entry, sheet = (r["answer"], r["tier"], int(r["score"])), self.sheet[prompt_id(r["game_id"], r["round"])]
            key = norm(r["answer"])
            if key not in sheet or entry[2] > sheet[key][2]:  # two spellings that normalize alike: keep the higher tier
                sheet[key] = entry
        prompts = {r["prompt_id"]: r["prompt"]
                   for r in csv.DictReader(open(PROCESSED / f"prompts_{version}.csv", encoding="utf-8"))}
        # The prompt's last word ("Name a road or traffic sign" -> "sign"), used by the "category word" rule.
        self.head = {p: (norm(re.sub(r"\(.*?\)", "", t)).split() or [""])[-1] for p, t in prompts.items()}
        self.is_character = {p: "character" in t.lower() for p, t in prompts.items()}

    def candidates(self, pid, key):
        """Fallback spellings to try when the exact answer isn't on the sheet, as (rule, key) pairs.
        Each rule only maps to an entry that already exists on this prompt's sheet."""
        head = self.head[pid]
        # "king tupou vi of tonga" -> "tupou vi";  "hans adam ii prince of liechtenstein" -> "hans adam ii"
        yield "title", re.sub(rf"^({TITLES}) | ({TITLES})$", "", key.split(" of ")[0])
        if head and key.endswith(" " + head):
            yield "category word", key[: -len(head) - 1]  # "stop sign" -> "stop"
        if head:
            yield "category word", f"{key} {head}"  # "solar" -> "solar energy"
        if self.is_character[pid] and " " in key:
            yield "first name", key.split()[0]  # "chandler bing" -> "chandler" (character prompts only)

    def score(self, pid, answer):
        """-> (valid, tier, points, matched sheet answer, rule). rule is "exact" or the fallback that matched.
        Unknown prompt_id raises KeyError."""
        if pid not in self.split:
            raise KeyError(f"unknown prompt_id {pid!r}")
        key, sheet = norm(answer or ""), self.sheet[pid]
        # Empty/ASCII-empty replies must score zero even if a sheet entry normalizes empty.
        if not key:
            return (False, "", 0, "", "")
        if key in sheet:
            return (True, *sheet[key][1:], sheet[key][0], "exact")
        if key:
            for rule, alt in self.candidates(pid, key):
                if alt and alt != key and alt in sheet:
                    return (True, *sheet[alt][1:], sheet[alt][0], rule)
        return (False, "", 0, "", "")


TITLES = "king|queen|prince|princess|emperor|empress|sultan|emir|president|prime minister|chancellor|pope|sir|dame"
_s = type("S", (), {"head": {"p": "sign"}, "is_character": {"p": True}})()
assert [a for _, a in Scorer.candidates(_s, "p", "king tupou vi of tonga")][0] == "tupou vi"
assert [a for _, a in Scorer.candidates(_s, "p", "hans adam ii prince of liechtenstein")][0] == "hans adam ii"
assert ("category word", "stop") in Scorer.candidates(_s, "p", "stop sign")
assert ("first name", "chandler") in Scorer.candidates(_s, "p", "chandler bing")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--version", default="v2")
    args = ap.parse_args()
    print("loading the answer sheets (about a minute) ...")
    s = Scorer(args.version)

    with open(args.results, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in REQUIRED if rows and c not in rows[0]]
    if not rows or missing:
        sys.exit(f"{args.results.name}: empty or missing columns {missing}; need {REQUIRED}")
    unknown = sorted({r["prompt_id"] for r in rows} - set(s.split))
    if unknown:
        sys.exit(f"{len(unknown)} unknown prompt_id(s), e.g. {unknown[:3]}; check the benchmark version")

    groups = defaultdict(list)
    for r in rows:
        r["valid"], r["tier"], r["points"], r["matched"], r["rule"] = s.score(r["prompt_id"], r["answer"])
        groups[(s.split[r["prompt_id"]], r["model"], r["method"])].append(r)

    out = args.results.with_name(args.results.stem + "_scored.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'split':<5} {'model':<20} {'method':<20} {'n':>6} {'valid%':>7} {'mean':>6} {'mean|valid':>10} {'by rule':>8}")
    for (split, model, method), g in sorted(groups.items()):
        valid = [r["points"] for r in g if r["valid"]]
        by_rule = sum(1 for r in g if r["rule"] not in ("", "exact"))
        print(f"{split:<5} {model:<20} {method:<20} {len(g):>6} {100 * len(valid) / len(g):>6.1f}% "
              f"{sum(r['points'] for r in g) / len(g):>6.1f} {sum(valid) / len(valid) if valid else 0:>10.1f} {by_rule:>8}")
    print("\n'by rule' = valid answers matched by a fallback rule, not exactly (see the 'rule' column)")
    print(f"scored rows written to {out}")


if __name__ == "__main__":
    main()
