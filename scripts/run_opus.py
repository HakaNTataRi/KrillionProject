"""Baseline runner: ask Claude Opus 5.5 each benchmark prompt N times and save answers in the scorer's format.

Setup (once):  pip install anthropic     and set ANTHROPIC_API_KEY in your terminal (never in a file here).
Run:   python scripts/run_opus.py --method direct --limit 50 --dry-run     (shows what would be sent, no API calls)
       python scripts/run_opus.py --method direct --limit 50               (pilot: 50 dev prompts x 10 runs)
       python scripts/score.py results/opus_direct_dev.csv
Methods:  direct   = the prompt as-is
          uncommon = the prompt plus "give an uncommon answer that is still correct"
Re-running the same command resumes: rows already in the output file are skipped, so nothing is paid for twice.
No tools are given to the model, so it has no web access.
"""
import argparse
import csv
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import PROCESSED, ROOT

MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4.00, 20.00  # USD per million tokens (Claude Opus 5.5)
SYSTEM = ("You are playing a trivia game. Reply with exactly one answer to the prompt: just the answer itself, "
          "no explanation, no list, no extra words.")
METHODS = {
    "direct": "{prompt}",
    "uncommon": "{prompt}\n\nGive an uncommon answer that most people would not think of, but that is still correct.",
}
FIELDS = ["prompt_id", "model", "method", "run", "answer", "raw", "stop_reason", "input_tokens", "output_tokens", "error"]


def clean(text):
    """Model reply -> answer string: the LAST non-empty line (when Opus thinks aloud, the answer comes last),
    without an "Answer:" label, quotes, bullets or a trailing period."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    line = re.sub(r"^(final\s+)?answer\s*:\s*", "", lines[-1] if lines else "", flags=re.IGNORECASE)
    return line.lstrip("-*• ").strip().strip('"“”\'').rstrip(".").strip()


assert clean('  "Steller\'s sea eagle."\n') == "Steller's sea eagle"
assert clean("Red Rover is too common, so here is a rarer one:\n\nKick the Can") == "Kick the Can"
assert clean("Answer: Hoatzin") == "Hoatzin"
assert clean("") == ""


def ask(client, effort, prompt_text, template):
    """One API call -> (answer, raw reply, stop_reason, input tokens, output tokens, error)."""
    import anthropic
    try:
        r = client.messages.create(
            model=MODEL, max_tokens=4000, system=SYSTEM, output_config={"effort": effort},
            messages=[{"role": "user", "content": template.format(prompt=prompt_text)}],
        )
    except anthropic.APIStatusError as e:  # after the SDK's own retries (429, 5xx, ...)
        return "", "", "", 0, 0, f"API {type(e).__name__} {e.status_code}"
    except anthropic.APIConnectionError as e:
        return "", "", "", 0, 0, f"API {type(e).__name__}"
    raw = "".join(b.text for b in r.content if b.type == "text")
    # A refusal or a cut-off reply counts as a failed run (empty answer scores 0); the reason stays in the file.
    ok = r.stop_reason == "end_turn"
    return (clean(raw) if ok else ""), raw, r.stop_reason, r.usage.input_tokens, r.usage.output_tokens, ("" if ok else r.stop_reason)


def retry_later(err):
    """API failures (rate limit, network, server) say nothing about the model: don't save them, so a re-run retries
    them. Refusals and cut-off replies ARE model behavior: save them, they score 0."""
    return err.startswith("API ")


assert retry_later("API RateLimitError 429") and retry_later("API APIConnectionError")
assert not retry_later("refusal") and not retry_later("max_tokens") and not retry_later("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, default="direct")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--limit", type=int, default=None, help="use only N prompts (random but fixed by --seed)")
    ap.add_argument("--runs", type=int, default=10, help="answers per prompt")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--version", default="v2", help="benchmark version")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="parallel requests")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    split = {r["prompt_id"]: r["split"] for r in csv.DictReader(open(PROCESSED / f"split_{args.version}.csv", encoding="utf-8"))}
    text = {r["prompt_id"]: r["prompt"] for r in csv.DictReader(open(PROCESSED / f"prompts_{args.version}.csv", encoding="utf-8"))}
    pids = sorted(p for p in split if split[p] == args.split)
    if args.limit:
        pids = sorted(random.Random(args.seed).sample(pids, min(args.limit, len(pids))))
    if args.split == "test":
        print("WARNING: running on TEST. Do this once, with settings frozen on dev.")

    tag = (f"_{args.effort}" if args.effort != "low" else "") + (f"_n{args.limit}s{args.seed}" if args.limit else "")
    out = ROOT / "results" / f"opus_{args.method}_{args.split}{tag}.csv"
    done = set()
    if out.exists():
        done = {(r["prompt_id"], r["run"]) for r in csv.DictReader(open(out, encoding="utf-8"))}
    jobs = [(p, run) for p in pids for run in range(args.runs) if (p, str(run)) not in done]
    print(f"{len(pids)} {args.split} prompts x {args.runs} runs, method={args.method}: "
          f"{len(jobs)} calls to make ({len(done)} already in {out.name})")

    if args.dry_run:
        for p in pids[:3]:
            print(f"\n--- {p} ---\n[system] {SYSTEM}\n[user] {METHODS[args.method].format(prompt=text[p])}")
        print("\ndry run: no API calls made")
        return
    if not jobs:
        return

    try:
        import anthropic
    except ModuleNotFoundError:
        sys.exit("the anthropic package is missing: run  pip install anthropic")
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    out.parent.mkdir(exist_ok=True)
    new_file = not out.exists()
    tok_in = tok_out = failed = api_errors = 0
    with open(out, "a", newline="", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        futures = {pool.submit(ask, client, args.effort, text[p], METHODS[args.method]): (p, run) for p, run in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            p, run = futures[fut]
            answer, raw, stop, n_in, n_out, err = fut.result()
            if err == "API AuthenticationError 401":
                pool.shutdown(wait=False, cancel_futures=True)
                sys.exit("authentication failed: set ANTHROPIC_API_KEY in this terminal and re-run")
            if retry_later(err):
                api_errors += 1  # not saved: re-running the same command retries it
            else:
                w.writerow(dict(zip(FIELDS, [p, MODEL, args.method, run, answer, raw, stop, n_in, n_out, err])))
                f.flush()  # every finished call is saved immediately, so a crash loses nothing already paid for
                failed += bool(err)
            tok_in, tok_out = tok_in + n_in, tok_out + n_out
            if i % 50 == 0 or i == len(jobs):
                cost = tok_in / 1e6 * PRICE_IN + tok_out / 1e6 * PRICE_OUT
                print(f"  {i}/{len(jobs)} done, {failed} refused/cut off, {api_errors} API errors, "
                      f"{tok_in:,} in / {tok_out:,} out tokens, ~${cost:.2f}")
    print(f"\nwrote {out.relative_to(ROOT)}")
    if api_errors:
        print(f"{api_errors} calls hit API errors (rate limit, network or server) and were NOT saved. "
              f"Re-run the same command to retry just those (add --workers 2 if it was a rate limit).")
    else:
        print(f"next: python scripts/score.py {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
