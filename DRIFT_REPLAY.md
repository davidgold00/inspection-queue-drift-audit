# Does drift-triggered retraining improve the inspection review queue?

**Decision: retain the fixed model.** In the January–November 2026 shadow replay, the adaptive policy surfaced 365 recorded failures across 1,180 slots, versus 371 for the fixed model. It missed the predeclared 10% improvement gate. Retraining every month surfaced 364. An adaptive policy saved nine refits relative to the monthly comparator but did not improve the queue against the better baseline.

| Period and reporting lag | Slots | Fixed | Monthly refit | Adaptive | Adaptive vs strongest | Adaptive refits |
|---|---:|---:|---:|---:|---:|---:|
| 2024–25 development, 30 days | 3,375 | 1,024 | 1,040 | 1,048 | +0.77% | 4 |
| Jan–Nov 2026, 30 days | 1,180 | 371 | 364 | 365 | −1.62% | 2 |
| Jan–Nov 2026, 14 days sensitivity | 1,180 | 377 | 373 | 378 | +0.27% | 0 |

The primary paired month-bootstrap interval is −6.84% to +2.17%; the sensitivity interval is −3.35% to +2.15%. The holdout used 5,927 eligible completed inspections (1,328 recorded failures). In the primary comparison, 630 cases (10.6%) had no mature inspection history; the unknown-risk fallback retains them, with zero history features. Monthly retraining refit 23 times in development and 11 times in the holdout; initial fitting is excluded from update counts.

## Protocol

- Data: [Chicago Food Inspections](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5/). Select only inspection ID, license, date, risk, facility type, disposition; 2019–November 2026; Canvass, positive license, Pass/Pass w/ Conditions or Fail. Deduplicate inspection ID, then license/date by lowest ID. 57,441 source rows, 57,412 after consolidation. No raw records or individual scores published.
- Decision: at each month's start, use one feature snapshot for each license. Only visits strictly before month-start minus 30 days are eligible for history, risk tier and training labels. Risk tier is from the most recent mature visit, never the present visit; facility type is not used. No history implies unknown risk. Only historical inspection dispositions enter features. The 30-day lag is a declared proxy because the publisher does not record report availability; 14 days is a sensitivity, not evidence of actual availability.
- All policies share the same five risk/history features and logistic classifier, initial fit on 2021–23 observed rows strictly before the first information cutoff. Fixed model never refits. Monthly model refits using trailing 36 months of eligible records, restricted to dates from 2021 onward. Adaptive fits exactly the monthly model when the absolute change in mature 90-day fail rate since its last fit reaches a threshold; at least 100 mature outcomes are required to compute the rate. This is a simple outcome-rate drift alarm, not a causal or guaranteed distribution-shift detector.
- Candidate thresholds 2.5, 5 and 7.5 percentage points were compared only on 2024–25 development: 1,048, 1,047 and 1,033 failures respectively; choose the most failures, then fewest updates, then smallest threshold. Freeze 2.5 points before computing the 2026 replay. Reconstruct the selected policy state including development for 2026. Apply the same chosen threshold in the 14-day sensitivity; do not retune.
- Every policy receives exactly floor(20% of recorded eligible visits) slots monthly, with the same deterministic license hash/inspection ID tie-break. Target: at least 10% more failures than the stronger of fixed and monthly refit. Paired resampling of the 11 holdout months uses 5,000 replicates and recomputes the stronger comparator in each replicate; not a confidence guarantee for future periods.

## Limits and decision boundary

This retrospective file-review replay conditions on visits completed and qualifying in the source dataset. The actual month-start roster, inspection scheduling, reporting timestamps, and uninspected locations are unobserved. Budgets use the retrospective completed cohort, so this is not an operational queue trial or evidence that changing inspection schedules reduces health harms. Even the 30-day proxy may admit corrected records that were unavailable at the time. Earlier 2024–25 outcomes were used in the original study; this is a different, stricter policy comparison and the 2026 period is new. Do not deploy the adaptive rule or change inspection scheduling. The existing 2025 analysis uses a different feature timing definition and the published results remain intact.

## Reproduce

From the repository root, install the existing pinned requirements. `drift_results.json` saves the aggregate monthly numbers and digest of the normalized input. Raw data stay in memory unless a local CSV is provided.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python drift_replay.py > reproduced-drift.json
```

Publisher corrections may change the digest; exact replication requires the same raw snapshot. The local tests check the strict cutoff, current/future-data invariance, duplicate consolidation, trigger selection and unsupported drift batches.
