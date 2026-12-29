"""Month-start shadow file-review replay with frozen drift-trigger selection."""
import argparse
import hashlib
import io
import json
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from audit import URL, WHERE

TARGET = .10
THRESHOLDS = (.025, .05, .075)
COLS = ["risk", "last_fail", "prior_fail", "log_n", "has_history"]
START = pd.Timestamp("2024-01-01")
HOLDOUT = pd.Timestamp("2026-01-01")
END = pd.Timestamp("2026-12-01")


def download():
    """Get only the required fields; never save individual records to Git."""
    where = WHERE.replace("2026-01-01", "2026-12-01")
    params = {"$where": where, "$select": "inspection_id,license_,inspection_date,risk,facility_type,results",
              "$order": "inspection_id", "$limit": 50000}
    parts = []
    while True:
        params["$offset"] = len(parts) * 50000
        with urlopen(URL + "?" + urlencode(params), timeout=90) as stream:
            part = pd.read_csv(io.BytesIO(stream.read()))
        parts.append(part)
        if len(part) < 50000:
            return pd.concat(parts, ignore_index=True)


def features(raw, lag):
    """Month-start information; even earlier visits in the same month are invisible."""
    d = raw.drop_duplicates("inspection_id").copy()
    d["date"] = pd.to_datetime(d.inspection_date, format="mixed").dt.normalize()
    d = d.sort_values(["license_", "date", "inspection_id"]).drop_duplicates(["license_", "date"]).reset_index(drop=True)
    d["month"] = d.date.dt.to_period("M").dt.to_timestamp()
    d["cutoff"] = d.month - pd.Timedelta(days=lag)
    d["y"] = (d.results == "Fail").astype(int)
    risk = d.risk.str.extract(r"Risk ([123])")[0].fillna("Unknown").to_numpy()
    d["risk"] = "Unknown"
    d["last_fail"] = 0
    d["prior_fail"] = 0
    d["log_n"] = 0.
    d["has_history"] = 0
    for _, g in d.groupby("license_", sort=False):
        idx = g.index.to_numpy()
        dates = g.date.to_numpy(dtype="datetime64[ns]")
        outcomes = g.y.to_numpy()
        # Strict inequality on cutoff: even a visit exactly on cutoff is excluded.
        n = np.searchsorted(dates, g.cutoff.to_numpy(dtype="datetime64[ns]"), side="left")
        valid = n > 0
        d.loc[idx, "prior_fail"] = np.r_[0, outcomes.cumsum()][n]
        d.loc[idx, "log_n"] = np.log1p(n)
        d.loc[idx, "has_history"] = valid.astype(int)
        d.loc[idx[valid], "last_fail"] = outcomes[n[valid] - 1]
        d.loc[idx[valid], "risk"] = risk[idx[n[valid] - 1]]
    d["tie"] = pd.util.hash_pandas_object(d.license_, index=False)
    return d


def cutoff(month, lag):
    return month - pd.Timedelta(days=lag)


def recent_rate(d, asof):
    batch = d[(d.date < asof) & (d.date >= asof - pd.Timedelta(days=90))]
    if len(batch) < 100:
        return None
    return float(batch.y.mean())


def fit(d, asof):
    train = d[(d.date < asof) & (d.date >= pd.Timestamp("2021-01-01"))
              & (d.date >= asof - pd.DateOffset(months=36))]
    pre = ColumnTransformer([("risk", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["risk"])],
                            remainder="passthrough")
    model = LogisticRegression(max_iter=1000).fit(pre.fit_transform(train[COLS]), train.y)
    return pre, model


def count(model, test, budget):
    pre, clf = model
    ranked = test.assign(score=clf.predict_proba(pre.transform(test[COLS]))[:, 1])
    return int(ranked.sort_values(["score", "tie", "inspection_id"], ascending=[False, True, True]).head(budget).y.sum())


def replay(d, lag, thresholds, end=END):
    months = pd.date_range(START, end, freq="MS", inclusive="left")
    initial = cutoff(START, lag)
    fixed = fit(d, initial)
    anchor = recent_rate(d, initial)
    keys = {f"drift_{t:.3f}": t for t in thresholds}
    states = {key: (fixed, anchor) for key in keys}
    rows = []
    for month in months:
        asof = cutoff(month, lag)
        test = d[d.month == month]
        if not len(test):
            raise ValueError(f"Missing month {month:%Y-%m}")
        budget = int(len(test) * .20)
        monthly = fit(d, asof) if month != START else fixed
        rate = recent_rate(d, asof)
        row = {"month": month.strftime("%Y-%m"), "eligible": len(test), "slots": budget,
               "failures": int(test.y.sum()), "no_mature_history": int((test.has_history == 0).sum()),
               "unknown_prior_risk": int((test.risk == "Unknown").sum()),
               "fixed": count(fixed, test, budget), "monthly": count(monthly, test, budget),
               "monthly_update": month != START, "mature_last90_failure_rate": rate}
        for key, threshold in keys.items():
            model, ref = states[key]
            update = rate is not None and ref is not None and abs(rate - ref) >= threshold
            if update:
                states[key] = (monthly, rate)
                model = monthly
            row[key] = count(model, test, budget)
            row[key + "_update"] = bool(update)
        rows.append(row)
    return rows


def choose(rows, keys):
    dev = [r for r in rows if r["month"] < "2026"]
    return min(keys, key=lambda k: (-sum(r[k] for r in dev), sum(r[k + "_update"] for r in dev), k))


def summary(rows, key):
    a = np.array([r["fixed"] for r in rows])
    b = np.array([r["monthly"] for r in rows])
    c = np.array([r[key] for r in rows])
    baseline = max(a.sum(), b.sum())
    ids = np.random.default_rng(173).integers(0, len(rows), (5000, len(rows)))
    boot = np.maximum(a[ids].sum(1), b[ids].sum(1))
    ci = np.quantile((c[ids].sum(1) - boot) / boot, [.025, .975]).tolist()
    lift = float((c.sum() - baseline) / baseline)
    return {"eligible": sum(r["eligible"] for r in rows), "slots": sum(r["slots"] for r in rows),
            "recorded_failures": sum(r["failures"] for r in rows),
            "no_mature_history": sum(r["no_mature_history"] for r in rows),
            "unknown_prior_risk": sum(r["unknown_prior_risk"] for r in rows),
            "fixed_failures": int(a.sum()), "monthly_failures": int(b.sum()), "adaptive_failures": int(c.sum()),
            "monthly_updates": sum(r["monthly_update"] for r in rows),
            "adaptive_updates": sum(r[key + "_update"] for r in rows),
            "relative_lift_vs_strongest": lift, "month_bootstrap_95": ci,
            "meets_target": lift >= TARGET, "monthly": [
                {k: v for k, v in r.items() if not k.startswith("drift_") or k in {key, key + "_update"}} for r in rows]}


def run(raw):
    keys = [f"drift_{t:.3f}" for t in THRESHOLDS]
    # Choose on development only before opening holdout: explicitly separate the segments.
    primary_data = features(raw, 30)
    # Replay function is sequential. Fit decisions and thresholds never use future rows.
    development = replay(primary_data, 30, THRESHOLDS, end=HOLDOUT)
    chosen = choose(development, keys)
    # Reconstruct the selected policy state before its single holdout evaluation.
    rows = replay(primary_data, 30, [float(chosen.split("_")[1])])
    holdout = [r for r in rows if r["month"] >= "2026"]
    sensitivity = replay(features(raw, 14), 14, [float(chosen.split("_")[1])])
    return {"download_rows": len(raw), "consolidated_rows": len(primary_data),
            "source_csv_sha256": hashlib.sha256(raw.to_csv(index=False).encode()).hexdigest(),
            "primary_label_lag_days": 30, "sensitivity_lag_days": 14, "target_lift": TARGET,
            "threshold_candidates": list(THRESHOLDS), "chosen_threshold": float(chosen.split("_")[1]),
            "development_threshold_scores": {k: {"failures": sum(r[k] for r in development),
                  "updates": sum(r[k + "_update"] for r in development)} for k in keys},
            "development": summary(development, chosen), "holdout": summary(holdout, chosen),
            "sensitivity": summary([r for r in sensitivity if r["month"] >= "2026"], chosen)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="Optional locally retained source records")
    args = parser.parse_args()
    print(json.dumps(run(pd.read_csv(args.csv) if args.csv else download()), indent=2, allow_nan=False))
