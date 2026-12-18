import argparse, hashlib, io, json
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

URL = "https://data.cityofchicago.org/resource/4ijn-s7e5.csv"
BASE = ["risk", "last_fail", "prior_fail", "log_n", "has_history"]
EXTRA = ["facility", "fail_rate", "days_since", "month"]
WHERE = """inspection_date >= '2019-01-01T00:00:00' AND inspection_date < '2026-01-01T00:00:00' AND inspection_type='Canvass' AND results IN ('Pass','Pass w/ Conditions','Fail') AND license_ > 0"""

def download():
    params = {"$where": WHERE, "$select": "inspection_id,license_,inspection_date,risk,facility_type,results",
              "$order": "inspection_id", "$limit": 50000}
    chunks = []
    while True:
        params["$offset"] = len(chunks) * 50000
        with urlopen(URL + "?" + urlencode(params), timeout=40) as stream:
            frame = pd.read_csv(io.BytesIO(stream.read()))
        chunks.append(frame)
        if len(frame) < 50000:
            return pd.concat(chunks, ignore_index=True)

def features(raw):
    d = raw.drop_duplicates("inspection_id").copy()
    d["date"] = pd.to_datetime(d.inspection_date, format="mixed").dt.normalize()
    d["y"] = (d.results == "Fail").astype(int)
    d = d.sort_values(["license_", "date", "inspection_id"])
    # Collapse same-license/same-day duplicates before any model fit.
    d = d.drop_duplicates(["license_", "date"], keep="first").copy()
    d["risk"] = d.risk.str.extract(r"Risk ([123])")[0].fillna("Unknown")
    d["facility"] = d.facility_type.fillna("Unknown").str.strip().str.lower()
    g = d.groupby("license_", sort=False)
    d["n"] = g.cumcount()
    d["prior_fail"] = g.y.cumsum() - d.y
    d["last_fail"] = g.y.shift().fillna(0)
    d["has_history"] = (d.n > 0).astype(int)
    d["log_n"] = np.log1p(d.n)
    d["fail_rate"] = (1 + d.prior_fail) / (2 + d.n)
    d["days_since"] = (d.date - g.date.shift()).dt.days.fillna(-1).clip(upper=1000)
    d["month"] = d.date.dt.month
    d["period"] = d.date.dt.to_period("M").astype(str)
    d["tie"] = pd.util.hash_pandas_object(d.license_, index=False)
    return d

def score(train, test, cols, model):
    cats = [c for c in cols if c in {"risk", "facility"}]
    pre = ColumnTransformer([("category", OneHotEncoder(handle_unknown="ignore", min_frequency=30,
                                                          sparse_output=False), cats)],
                            remainder="passthrough")
    model.fit(pre.fit_transform(train[cols]), train.y)
    return model.predict_proba(pre.transform(test[cols]))[:, 1]

def replay(train, test):
    test = test.copy()
    test["baseline"] = score(train, test, BASE, LogisticRegression(max_iter=1000))
    test["challenger"] = score(train, test, BASE + EXTRA, HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=12, min_samples_leaf=75, l2_regularization=5, random_state=17))
    rows = []
    for period, m in test.groupby("period"):
        budget = max(1, int(len(m) * .20))
        row = {"month":period, "eligible":len(m), "budget":budget, "failures":int(m.y.sum())}
        for key in ("baseline", "challenger"):
            pick = m.sort_values([key,"tie","inspection_id"], ascending=[False,True,True]).head(budget)
            row[key] = int(pick.y.sum())
        rows.append(row)
    return rows

def summarize(rows):
    a = np.array([r["baseline"] for r in rows])
    b = np.array([r["challenger"] for r in rows])
    i = np.random.default_rng(173).integers(0, len(rows), size=(5000, len(rows)))
    gain = lambda x, y: np.divide(y - x, x, out=np.full_like(x, np.nan, dtype=float), where=x!=0)
    return {"baseline_failures":int(a.sum()), "challenger_failures":int(b.sum()),
            "relative_lift":float(gain(a.sum(),b.sum())),
            "month_bootstrap_95":np.nanquantile(gain(a[i].sum(axis=1),b[i].sum(axis=1)),[.025,.975]).tolist(),
            "review_budget":sum(r["budget"] for r in rows), "monthly":rows}

def run(raw):
    d=features(raw)
    validation=replay(d[(d.date.dt.year>=2021)&(d.date.dt.year<=2023)], d[d.date.dt.year==2024])
    holdout=replay(d[(d.date.dt.year>=2021)&(d.date.dt.year<=2024)], d[d.date.dt.year==2025])
    return {"download_rows":len(raw), "consolidated_rows":len(d),
            "source_csv_sha256":hashlib.sha256(raw.to_csv(index=False).encode()).hexdigest(),
            "decision":"Shadow file review only, no inspection scheduling or skipped visits",
            "target_lift":.10, "validation_2024":summarize(validation), "holdout_2025":summarize(holdout)}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",help="Optional locally retained Socrata rows using this script's exact query")
    args=p.parse_args()
    print(json.dumps(run(pd.read_csv(args.csv) if args.csv else download()), indent=2, allow_nan=False))

