I changed a few things from the proposal. We're using Krillion's actual daily prompts now (951 of them, Jul 16 to Nov 28) instead of making our own from Wikidata. I also found a dataset with the full official answer sheets, so we grade against those and use Krillion's own tiers for rarity. No Wikidata lists or pageviews needed for grading anymore.

I split dev/test at Opus 5.5's release date (Sept 22), so it's 475 dev and 476 test. We tune everything on dev and only run test once at the end.

If you run a model, save the answers as a CSV with prompt_id, model, method, run, answer and run python scripts/score.py on it. It gives you validity, mean score and mean points of the valid answers. The README has the rest.

First results with Opus 5.5 on 50 dev prompts: asked directly, it's 96% valid but averages 10.9 points because it always picks the obvious answer. When I add "give an uncommon answer" it drops to 89% valid but averages 62.6 and hits One in a Krillion 54 times. So VS and verify-then-pick have to beat about 63. Most of the invalid answers are real things the sheet is missing, not made-up stuff, so I want to add a judge step to sort those out.

[B], Opus was just the first model I tried. Claude models don't take temperature or top-p anymore, so the sweeps need our open-weight model. Whatever you run, just output that CSV format and the scorer handles it.

[C], since the sheets do the grading now, the Wikidata check and the self-check work as verifiers in our method instead. My judge idea overlaps with the self-check, so let's talk before either of us builds it.

Also, we should check each new model's training cutoff. Opus's data stops in June, before Krillion started, but a newer model might have seen these prompts.
