# Add Part 2 local results and Part 3 handoff

This adds the completed Qwen3-8B MLX experiments as an isolated `part2_release/` contribution, with readable English results, original per-answer CSVs, source code, portable runtime metadata, and a Part 3 integration guide.

The fixed main test shows a small, uncertain gain from temperature 1.3 (+1.26% mean points). Uncommon-answer prompting increases mean points from 11.2868 to 21.1502 while reducing answer-sheet matching from 73.424% to 49.580%. A later 19,000-call development supplement does not establish a reliable score gain; its best mean is +0.63% versus its own Direct baseline. The supplement is explicitly labeled exploratory because the original test had already been observed.

The Part 3 handoff documents the raw-generation API, fixed benchmark/scorer, baseline CSV schema, frozen main-test configuration, and candidate/verification/selection cost accounting. VS and verifier methods are not implemented or evaluated by this addition.

Validation: release hashes, full result coverage, summary arithmetic, five-column handoff exports, and the backend contract were checked offline. No new inference or API calls were made while packaging. Raw answer snapshots, model weights, environments, credentials, and per-call caches are excluded.

Suggested reviewer order: `README.md` → `RESULTS_EN.md` → `PART3_HANDOFF.md`. The team's existing root files are preserved; the root README only needs the short navigation block supplied with the package.
