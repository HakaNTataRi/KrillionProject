# Part 2: Local Model and Decoding Results

This report covers two separate experiments with **Qwen3-8B, using the 4-bit MLX model on a Mac**. The first experiment completed development-set selection, configuration freezing, and a fixed test-set evaluation. The second experiment compared additional decoding settings on the development set **after the original test results had already been viewed**. The second experiment is exploratory and does not provide a new test result.

The main finding is that decoding changes produced small score differences, while asking for uncommon answers produced a much larger change in the balance between answer-sheet matching and game score. In the later development supplement, the configuration labeled official non-thinking achieved the highest matching rate, but no candidate showed a clear average-score advantage over the local Direct baseline.

## Setup and metrics

All experiments used `Qwen/Qwen3-8B-MLX-4bit` at revision `383413e909f3bc5303ce195ebbdf0339c5a1a2a3` and the team's benchmark v2. See the [observed runtime](handoff/runtime_observed.json) and [original frozen configuration](handoff/frozen_baselines.json). The benchmark contains 475 development prompts and 476 test prompts. The development prompts form 474 text groups because one group contains two prompts. The 476 test prompts have distinct group IDs. Model thinking was disabled, and the maximum generated output length was 64 tokens.

The primary metric is **mean game points across all recorded outcomes**. An answer receives a score from the benchmark's rarity tiers: 10, 15, 30, 60, 85, or 100 points. Invalid answers and failed outcomes receive zero. They remain in the denominator, so this metric includes the cost of producing answers that do not match the answer sheet.

**Matching rate**, called `valid_percent` in the result files, is the percentage of answers accepted by the saved answer sheet and the retained scoring rules. It is not independently checked factual accuracy. A correct answer missing from the sheet may receive zero, and matching alone does not prove that an answer is factually correct. **Mean valid points** describes the average score among accepted answers only; it is not the selection metric.

The integrated scorer includes the documented guard that assigns zero to an empty normalized answer. This prevents an empty response from matching an empty normalized sheet entry. The remaining normalization and fallback rules were retained.

## Main experiment: development selection and fixed test

The development stage used two samples per prompt. It compared the Direct baseline, uncommon-answer prompting, and nine decoding settings. Direct and the identical temperature-1.0 decoding condition shared generation calls. The stage therefore contained **9,500 unique calls and 10,450 scored outcomes**.

The decoding configuration was selected using the highest development mean points, with matching rate and configuration ID as tie-breakers. Temperature 1.3 was selected and frozen before the test stage began. The test then evaluated three methods, with two samples for each of 476 prompts: **2,856 calls and scored outcomes**. No new API calls were part of this local experiment.

| Test method | Outcomes | Matching rate | Mean points, all outcomes | Mean valid points |
| --- | ---: | ---: | ---: | ---: |
| Direct, temperature 1.0 | 952 | 73.424% | 11.2868 | 15.3720 |
| Selected decoding, temperature 1.3 | 952 | 72.164% | 11.4286 | 15.8370 |
| Uncommon-answer prompting | 952 | 49.580% | 21.1502 | 42.6589 |

Source: [main test summary](reports/data/main_test_summary.csv).

Temperature 1.3 increased mean points by **0.1418 points, or 1.26%**, relative to Direct. Its matching rate decreased by 1.261 percentage points. A paired prompt-level bootstrap gave a 95% interval of **[-0.5462, 0.8246] points** for the score difference. Because the interval includes zero, these results do not establish a reliable score improvement.

Uncommon-answer prompting added an instruction to give a less common answer that was still correct. It increased mean points by **9.8634 points, or 87.39%**, with a 95% interval of **[7.8097, 11.9905] points**. However, its matching rate fell by **23.845 percentage points**, with an interval of **[-28.256, -19.538] percentage points**. The higher game score came with substantially fewer accepted answers. It should not be described as an improvement in accuracy.

The main run recorded one truncated development outcome, scored as zero, and no failed test outcomes. All planned outcomes were present. The confidence intervals above were added during the result audit: each prompt's two samples were averaged before paired resampling of 476 prompts, using 10,000 resamples and seed 20261130.

## Later development-only supplement

The supplement evaluated eight conditions on the same 475 development prompts, with **five samples per prompt and condition: 19,000 calls and outcomes**. Its generation schedule used seed 20261130, with matched per-prompt/run seeds across conditions; it did not reuse the main experiment's responses. All planned records were present. Eleven truncated outputs were counted as failures and scored zero. Uncommon-answer prompting was not included in this supplement.

| Supplement condition | Outcomes | Matching rate | Mean points | Difference from this run's Direct |
| --- | ---: | ---: | ---: | ---: |
| Temperature 1.3 + min-p 0.02 | 2,375 | 86.105% | 11.4842 | +0.0716 |
| Temperature 1.3 + top-p 0.95 | 2,375 | 86.232% | 11.4463 | +0.0337 |
| Temperature 1.0 + min-p 0.05 | 2,375 | 86.905% | 11.4274 | +0.0147 |
| Temperature 1.3 + min-p 0.05 | 2,375 | 86.484% | 11.4126 | +0.0000 |
| Direct, temperature 1.0 | 2,375 | 86.147% | 11.4126 | Reference |
| T=0.7, top-p=0.8, top-k=20 (non-thinking) | 2,375 | 87.958% | 11.4084 | -0.0042 |
| Temperature 1.1 + min-p 0.05 | 2,375 | 86.611% | 11.3979 | -0.0147 |
| Original temperature-1.3 configuration, rerun | 2,375 | 84.884% | 11.3937 | -0.0189 |

Sources: [supplement summary](reports/data/supplement_summary.csv) and [results by run](reports/data/supplement_per_run.csv).

Temperature 1.3 plus min-p 0.02 had the highest observed mean, but its advantage over the supplement's Direct baseline was only **0.63%**. The score-difference interval was **[-0.1688, 0.3207] points**. It exceeded Direct in three of the five runs. Every candidate's average-score difference interval against Direct included zero. The observed ranking therefore does not identify a confirmed better-scoring method.

The official non-thinking configuration had the highest matching rate: **1.811 percentage points above Direct**, with an exploratory interval of **[0.842, 2.821] percentage points**. Its matching rate was higher in all five runs. Across 2,375 answers, it produced 43 more matches than Direct, while its total game score was only 10 points lower. This is useful evidence about the matching-rate trade-off, although a small observed score difference does not prove score equivalence.

Compared with the temperature-1.3 configuration rerun within this supplement, temperature 1.3 plus min-p 0.02 gained 0.0905 mean points and 1.221 matching-rate percentage points. The official configuration gained 0.0147 mean points and 3.074 matching-rate percentage points. These comparisons are descriptive; no additional confidence intervals against that reference were calculated.

For supplement intervals, the five samples were first averaged within each prompt. The analysis then resampled 474 text groups, keeping every prompt in a sampled group and dividing by the number of sampled prompts. This preserves equal prompt weighting when a group contains two prompts. It used 10,000 paired resamples and seed 20261130. The seven comparisons against Direct were not adjusted for multiple comparisons.

## What these results support

The fixed test supports a clear game-score versus matching-rate trade-off for uncommon prompting. It does not establish a reliable gain from temperature-only tuning. The supplement suggests that some sampling settings can improve matching rate, while the tested score differences remain small and uncertain.

The supplement must remain separate from the original fixed test. It was conducted after test results were visible, and selecting its best development result introduces selection bias. Its 0.63% development gain must not be compared directly with the original 1.26% test gain or presented as a new test improvement.

These findings concern one model, quantization, backend, benchmark, and limited number of samples. Matching depends on the saved answer sheet, and the analysis does not establish absence of training-data contamination. A stronger claim about a newly selected configuration would require a separately reserved evaluation set and a decision rule fixed before examining those results.
