# Inspection Queue Drift Audit

**Would a richer model surface more recorded failures for review than a simple risk-and-history baseline?** In a 2025 shadow replay of Chicago’s public records, it surfaced **534 vs 522 failures** across the same **1,664 review slots**. The gain was **2.30%** versus the predeclared **10%** target; the month-resampling interval was **−1.65% to +6.26%**. Keep the baseline. Do not use this result to change actual inspection schedules.

| Period | Review slots | Risk/history baseline | Challenger | Relative gain |
|---|---:|---:|---:|---:|
| 2024 validation | 1,711 | 529 | 547 | 3.40% |
| 2025 holdout | 1,664 | 522 | 534 | 2.30% |

See [aggregate results](results.json), including all 12 months in each split. The 2025 challenger led in 7 months, tied in 1 and trailed in 4.

**What does a review slot buy?** Per 100 slots in the 2025 holdout, uniform random review would find **22.55 failures in expectation**, versus **31.37 observed** for risk/history and **32.09 observed** for the challenger. The random reference is a post hoc check, not the promotion benchmark. It uses each month's review slots multiplied by its recorded failure rate, summed across months and divided by 1,664 slots, then scaled to 100.

## Research extension: drift-triggered retraining

A separate [2026 shadow replay](https://github.com/davidgold00/inspection-queue-drift-audit/blob/dc8ac67b38dbb37e3e2d19814fff93bdefec911c/DRIFT_REPLAY.md) compared fixed, monthly and drift-triggered retraining using month-start history and a 30-day reporting-lag proxy. At 1,180 equal review slots, fixed flagged **371** recorded failures, monthly refit **364**, and adaptive **365** (−1.62% versus fixed; month-bootstrap interval −6.84% to +2.17%). Adaptive refit twice versus 11 monthly updates, but missed the +10% target. Keep the fixed method under this replay's stricter feature availability. No actual inspection schedule or production result changed. [Draft PR](https://github.com/davidgold00/inspection-queue-drift-audit/pull/1)

## Decision and data

A program analyst can use the replay to decide whether a more complex model merits prospective evaluation for *file review*. It does not select inspection visits, delay mandatory visits, or identify individual businesses.

The [Chicago Food Inspections data portal](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5/) provides reported inspection outcomes. The [City's earlier forecasting evaluation](https://chicago.github.io/food-inspections-evaluation/) looked for critical violations; this audit uses the recorded **Fail** disposition, a different outcome, and does not replicate that earlier study. Only Canvass rows with positive licenses and a Pass, Pass w/ Conditions, or Fail disposition from 2019–2025 are included. Cleaned input retains 51,485 of 51,511 downloaded rows. Duplicate IDs and same-license/same-day records are collapsed deterministically to the first ID. The raw data and individual rankings are not published.

## Replay design

- The risk-and-history baseline is logistic regression using reported risk tier and earlier Canvass failures (last outcome, count and inspection history). The challenger is histogram gradient boosting with the same features plus facility type, lagged failure rate, time since last inspection, and calendar month.
- Histories use strictly earlier inspection dates; current outcomes, future outcomes, license IDs as predictive inputs, free-text violations, geography and establishment names are excluded. Current risk tier and facility type come from the recorded inspection, not verified as-of registry snapshots. Past outcomes are assumed available before the next date; reporting latency is unobserved.
- Use 2019–20 for history only. Fit on 2021–23 and measure on 2024, then refit the prespecified models through 2024 and measure once on 2025. Both policies get the top 20% of recorded monthly inspections, rounded down, with the same deterministic tie-break. Months are resampled jointly in 5,000 bootstrap replicates; this describes instability across the 12 held-out months, not a distribution for all future programs.
- The month-level comparison is a retrospective ranking of completed visits using row-time histories, not a forecast of the roster available at the start of the month. Outcomes are observed only where the city inspected and recorded a qualifying disposition. Neither earlier detection, violations at uninspected venues nor any health effect follows from this result. No production promotion; for future qualification, preregister an unseen period and a prospective shadow workflow with genuinely as-of features.

## Reproduce

Python 3.12+; no API key is required. The CSV is pulled from the publisher's Socrata endpoint and processed in memory. The stored digest is of the normalized downloaded CSV, so later publisher edits may change it.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python audit.py > reproduced-results.json
```

## Review assistant (optional)

**Try the evidence check without downloading data or installing a model.** From a fresh clone, Python 3.12 and the saved aggregate results are enough.

```sh
python evidence.py results.json
printf '%s\n' '{"citations":["scope","outcomes","target","privacy","holdout.review_budget","holdout.baseline_failures","holdout.challenger_failures","holdout.relative_lift","holdout.month_bootstrap_95"]}' > /tmp/inspection-reply.json
python evidence.py results.json --verify /tmp/inspection-reply.json
```

The first command emits the available evidence and instructions. The second writes a hand-specified, valid example response (not a live model result). The third resolves its IDs back to the saved facts: 522 versus 534 recorded failures in 1,664 review slots, a 2.30% increase with an interval spanning zero. An unknown ID or missing required citation raises an error. The analyst still decides whether the evidence justifies further testing.

`python evidence.py results.json` builds a facts-only prompt for an offline model. The model selects supporting evidence IDs, not a ranking or a decision. `python evidence.py results.json --verify reply.json` rejects unsupported IDs, missing required support, duplicates, and free-form prose; the tool renders only the exact trusted facts. A reviewer interprets them and owns sign-off. This is a workflow prototype, not a measured AI benefit.

To test value, prepare independent aggregate replay cases with an adjudicated readiness decision and source ID checklist, including missed targets and incomplete evidence. Give reviewers the same numbers and checklist; compare manual review against local-model-selected and verified evidence, with counterbalanced assignment and distinct reviewers on the same case. Record elapsed time, readiness accuracy and citation correctness; require at least **20% faster median review** without lower decision or citation accuracy before adopting. The human comparison has not been run.

## Research extension: drift-triggered retraining

A separate, stricter [2026 shadow replay](DRIFT_REPLAY.md) compared fixed, monthly and drift-triggered retraining using only month-start history with a 30-day reporting-lag proxy. Across 1,180 review slots, the fixed model surfaced 371 recorded failures, monthly retraining 364, and the adaptive rule 365. The adaptive rule missed the 10% target; retain the fixed model. [Aggregate monthly results](drift_results.json). The original 2025 results and file-review scope remain unchanged.
