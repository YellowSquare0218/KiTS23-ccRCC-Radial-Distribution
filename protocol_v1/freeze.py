import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels.api as sm
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate2"))
import analyze as g
from extract_dev import data, ids

DIR = Path(__file__).resolve().parent
P = json.loads((DIR / "protocol.json").read_text())
cols = ["V_tumor", "HU_median", "HU_iqr", "F_lt40", "R", "D", "Z_spacing"]


def sha(p):
    return hashlib.sha256((DIR / p).read_bytes()).hexdigest()


def dump(name, obj):
    with (DIR / name).open("x") as fp:
        json.dump(obj, fp, indent=2, allow_nan=False)


def read(name):
    return pd.read_csv(DIR / name, float_precision="round_trip")


def write(name, df):
    pd.DataFrame(df).to_csv(DIR / name, index=False, mode="x")


def check(manifest):
    for p, h in json.loads((DIR / manifest).read_text()).items():
        assert sha(p) == h, p


def variant(df, key):
    group, q = P["variants"][key]
    tmp = df[(df.group == group) & (df.q == q)].rename(
        columns={"D_relative_rms": "D", "R_radial_ratio": "R"}
    )
    assert np.isfinite(tmp[cols]).all().all() and (tmp.V_tumor > 0).all()
    if "annotation" in tmp:
        assert (
            len(tmp) == 570 and (tmp.groupby("case_id").annotation.nunique() == 3).all()
        )
        x = tmp.groupby("case_id")[cols].median()
    else:
        assert tmp.case_id.is_unique
        x = tmp.set_index("case_id")[cols].sort_index()
    x["logV"] = np.log(x.V_tumor)
    return x


def icc(a):
    n, k = a.shape
    row = a.mean(1, keepdims=True)
    col = a.mean(0, keepdims=True)
    p = k * row.var(ddof=1)
    j = n * col.var(ddof=1)
    e = np.sum((a - row - col + a.mean()) ** 2) / ((n - 1) * (k - 1))
    return (p - e) / (p + (k - 1) * e + k * (j - e) / n)


def agreement(a, b):
    assert a.index.equals(b.index) and np.allclose(a.Z_spacing, b.Z_spacing)
    result = []
    for v in [c for c in a if c != "Z_spacing"]:
        delta = b[v] - a[v]
        result.append(
            dict(
                feature=v,
                icc21=icc(np.column_stack([a[v], b[v]])),
                mean_diff=delta.mean(),
                median_diff=delta.median(),
                median_abs=delta.abs().median(),
                p95_abs=delta.abs().quantile(0.95),
                max_abs=delta.abs().max(),
                max_id=delta.abs().idxmax(),
            )
        )
    return result


def linear(x, m):
    return ((x[m["columns"]].to_numpy() - m["mean"]) / m["scale"]) @ m["coef"] + m[
        "intercept"
    ]


def freeze():
    assert (P["seed"], P["C"]) == (g.P["seed"], g.P["C"])
    assert not (DIR / "models.json").exists()
    meta = pd.read_csv(DIR.parent / "kits_qc.csv", usecols=["case_id", "annotations"])
    hold = sorted(meta.loc[meta.annotations == 1, "case_id"])
    assert (
        len(set(hold)) == 81
        and not set(hold) & set(ids)
        and sorted(meta.loc[meta.annotations == 3, "case_id"]) == ids
    )
    y = (
        pd.read_csv(DIR.parent / "gate2/dev_endpoints.csv", usecols=["case_id", "A"])
        .set_index("case_id")
        .A
    )
    assert y.index.tolist() == ids and y.sum() == 42
    raw = read(data)
    variants = {k: variant(raw, k) for k in P["variants"]}
    primary = variants["N2+_20"]
    dev = primary.assign(necrosis=y)
    agree = agreement(primary, variant(read("dev_official.csv"), "N2+_20"))
    result = {}
    for key, x in variants.items():
        assert x.index.tolist() == ids
        result[key] = {}
        for estimator in P["estimators"]:
            fitted = {}
            for name, fields in P["models"].items():
                scaler = StandardScaler()
                z = scaler.fit_transform(x[fields])
                if estimator == "L2":
                    fit = LogisticRegression(
                        C=P["C"],
                        solver="lbfgs",
                        max_iter=1500,
                        tol=1e-9,
                        random_state=P["seed"],
                    ).fit(z, y)
                    coef, intercept = fit.coef_[0], fit.intercept_[0]
                    expected = fit.predict_proba(z)[:, 1]
                else:
                    fit = sm.Logit(y.to_numpy(), sm.add_constant(z)).fit(
                        disp=False, maxiter=150, tol=1e-9
                    )
                    assert fit.mle_retvals["converged"]
                    intercept, coef = fit.params[0], fit.params[1:]
                    expected = fit.predict()
                m = dict(
                    columns=fields,
                    mean=scaler.mean_.tolist(),
                    scale=scaler.scale_.tolist(),
                    variance=scaler.var_.tolist(),
                    coef=coef.tolist(),
                    intercept=float(intercept),
                )
                np.testing.assert_allclose(
                    expit(linear(x, m)), expected, atol=1e-12, rtol=0
                )
                fitted[name] = m
            result[key][estimator] = fitted
    assert (
        abs(
            np.exp(result["N2+_20"]["MLE"]["M0_R"]["coef"][1] * np.sqrt(190 / 189))
            - 0.59142275268
        )
        < 1e-8
    )
    print(pd.DataFrame(agree).to_string(index=False))
    write("agreement.csv", agree)
    write("dev_primary.csv", dev.reset_index())
    dump(
        "models.json",
        dict(
            created_utc=datetime.now(timezone.utc).isoformat(),
            holdout_ids=hold,
            versions=[
                platform.python_version(),
                np.__version__,
                pd.__version__,
                scipy.__version__,
                sklearn.__version__,
                sm.__version__,
            ],
            fits=result,
        ),
    )
    names = [
        "protocol.json",
        "dev_primary.csv",
        "dev_official.csv",
        "models.json",
        "agreement.csv",
        "freeze.py",
        "official.py",
        "validate.py",
        "../gate2/analyze.py",
        "../gate2/extract_dev.py",
        "../gate2/dev_endpoints.csv",
        "../gate2/lock.json",
        "../gate1/features.csv",
    ]
    dump("freeze.sha256.json", {p: sha(p) for p in names})
    print("FROZEN", sha("freeze.sha256.json"))


if __name__ == "__main__":
    freeze()
