"""Gate 2.5. Only the development necrosis endpoint is used."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate2"))
import analyze as g
from extract_dev import data, ids

OUT = Path(__file__).resolve().parent
G2 = OUT.parent / "gate2"


V = "log_volume"
N = "N2+"
methods = [N, "N2+_nocap", "I2+"]
models = {"M0": [V], "M0_R": [V, "R"], "M0_D": [V, "D"], "M0_R_10": [V, "R10"]}
y = (
    pd.read_csv(G2 / "dev_endpoints.csv", usecols=["case_id", "A"])
    .set_index("case_id")
    .A
)
assert y.index.tolist() == ids and y.sum() == 42
path_size = pd.read_csv(OUT / "size.csv").set_index("case_id").size_cm.loc[ids]
assert len(path_size) == 190 and (path_size > 0).all()
raw = pd.read_csv(data, float_precision="round_trip")


def gate1_frame(q):
    s = raw[(raw.group == N) & (raw.q == q)]
    assert (
        len(s) == 570
        and set(s.case_id) == set(ids)
        and not s.duplicated(["case_id", "annotation"]).any()
    )
    return (
        s.groupby("case_id")[
            ["V_tumor", "Z_spacing", "R_radial_ratio", "D_relative_rms"]
        ]
        .median()
        .loc[ids]
    )


base = gate1_frame(20).rename(columns={"R_radial_ratio": "R", "D_relative_rms": "D"})
base[V] = np.log(base.V_tumor)
base["R10"] = gate1_frame(10).R_radial_ratio
assert base.notna().all().all()
groups = {
    "all": base.Z_spacing > 0,
    "thin": base.Z_spacing <= 3,
    "thick": base.Z_spacing > 3,
    "le4cm": path_size <= 4,
    "gt4cm": path_size > 4,
}
assert [int(v.sum()) for v in groups.values()] == [190, 106, 84, 100, 90]
previous = pd.read_csv(G2 / "cv_splits.csv")
previous = previous[(previous.endpoint == "A") & (previous.group == N)].sort_values(
    ["repeat", "fold"]
)
assert len(previous) == 100


def folds(x, yy):
    pairs = g.splits(x, yy)
    if len(x) == 190:
        for (_, va), s in zip(pairs, previous.test_ids):
            assert x.index[va].tolist() == s.split("|")
    return pairs


def cv(x, yy, designs, pilot=False):
    splits = folds(x, yy)
    metrics = []
    yy = yy.to_numpy()
    features = list(dict.fromkeys(t for fields in designs.values() for t in fields))
    arr = x[features].to_numpy()
    indices = {k: [features.index(v) for v in fields] for k, fields in designs.items()}
    for rep in range(1 if pilot else g.P["repeats"]):
        prob = {
            (pen, model): np.full(len(yy), np.nan)
            for pen in ("MLE", "L2")
            for model in designs
        }
        count = np.zeros(len(yy), int)
        for tr, va in splits[rep * 5 : rep * 5 + 5]:
            assert not np.intersect1d(tr, va).size and len(np.unique(yy[tr])) == 2
            count[va] += 1
            scaler = StandardScaler().fit(arr[tr])
            u, v = scaler.transform(arr[tr]), scaler.transform(arr[va])
            for name, idx in indices.items():
                train = u[:, idx]
                test = v[:, idx]
                mle = sm.Logit(yy[tr], sm.add_constant(train, has_constant="add")).fit(
                    disp=False, maxiter=150, tol=1e-9
                )
                assert mle.mle_retvals["converged"] and np.isfinite(mle.params).all()
                prob["MLE", name][va] = expit(mle.params[0] + test @ mle.params[1:])
                l2 = LogisticRegression(
                    C=1,
                    solver="lbfgs",
                    tol=1e-9,
                    max_iter=1500,
                    random_state=g.P["seed"],
                ).fit(train, yy[tr])
                prob["L2", name][va] = l2.predict_proba(test)[:, 1]
        assert (count == 1).all()
        for (pen, model), p in prob.items():
            assert np.isfinite(p).all()
            metrics.append(
                dict(
                    repeat=rep + 1,
                    penalty=pen,
                    model=model,
                    auc=roc_auc_score(yy, p),
                    brier=np.mean((p - yy) ** 2),
                )
            )
    return pd.DataFrame(metrics)


def evaluate(full, method, scope, pilot=False):
    subset = full.loc[groups[scope]].dropna(subset=[V, "R"])
    yy = y.loc[subset.index]
    designs = (
        models
        if method == N and scope == "all"
        else {k: models[k] for k in ("M0", "M0_R")}
    )
    z = g.standardized(
        full[list(dict.fromkeys(c for cols in designs.values() for c in cols))]
    ).loc[subset.index]
    assert np.isfinite(z).all().all()
    meta = dict(
        method=method,
        scope=scope,
        n=len(z),
        positive=int(yy.sum()),
        R_auc=roc_auc_score(yy, subset.R),
    )
    fitted = {k: g.fit(z, yy, cols) for k, cols in designs.items()}
    reps = cv(subset, yy, designs, pilot)
    out = []
    for pen, part in reps.groupby("penalty"):
        ref = part[part.model == "M0"]
        for name, cols in designs.items():
            runs = part[part.model == name]
            m = fitted[name]
            d = dict(
                **meta,
                penalty=pen,
                model=name,
                cv_auc=runs.auc.mean(),
                sd=runs.auc.std(),
                d_auc=runs.auc.mean() - ref.auc.mean(),
                brier=runs.brier.mean(),
                d_brier=runs.brier.mean() - ref.brier.mean(),
                apparent_auc=roc_auc_score(yy, m.predict()),
                aic=m.aic,
            )
            if name != "M0":
                d.update(g.nested(m, fitted["M0"]))
                d.update(g.odds(m, cols[-1]))
            out.append(d)
    return pd.DataFrame(out), reps.assign(method=method, scope=scope)


def interaction():
    z = g.standardized(base[[V, "R"]])
    z["thick"] = groups["thick"].astype(int)
    z["RxThick"] = z.R * z.thick
    m = g.fit(z, y, [V, "R", "thick", "RxThick"])
    m0 = g.fit(z, y, [V, "R", "thick"])
    return dict(**g.odds(m, "RxThick"), **g.nested(m, m0))


def check_reference(tab, reps):
    prior = pd.read_csv(G2 / "cv_repeats.csv")
    a = prior[
        (prior.endpoint == "A") & (prior.group == N) & (prior.model == "M0")
    ].sort_values("repeat")
    b = reps[(reps.penalty == "L2") & (reps.model == "M0")].sort_values("repeat")
    np.testing.assert_allclose(
        b[["auc", "brier"]], a.iloc[: len(b)][["auc", "brier"]], atol=1e-9, rtol=1e-8
    )
    assert abs(tab[tab.model == "M0_R"].OR.iloc[0] - 0.59142) < 1e-5


def write(name, frame):
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")


def primary():
    print("interaction", interaction())
    write("interaction", pd.DataFrame([interaction()]))
    rows = []
    runs = []
    for scope in groups:
        u, v = evaluate(base, N, scope)
        if scope == "all":
            check_reference(u, v)
        rows.append(u)
        runs.append(v)
    write("native", pd.concat(rows))
    write("native_repeats", pd.concat(runs))


def agreement(a):
    n, k = a.shape
    assert k == 3
    grand = a.mean()
    p = a.mean(axis=1, keepdims=True)
    r = a.mean(axis=0, keepdims=True)
    ms_p = k * np.sum((p - grand) ** 2) / (n - 1)
    ms_r = n * np.sum((r - grand) ** 2) / (k - 1)
    ms_e = np.sum((a - p - r + grand) ** 2) / ((n - 1) * (k - 1))
    return (ms_p - ms_e) / (ms_p + (k - 1) * ms_e + k * (ms_r - ms_e) / n)


def controls():
    d = pd.read_csv(OUT / "physical.csv", float_precision="round_trip")
    assert len(d) == 1710 and set(d.case_id) == set(ids)
    reports = []
    runs = []
    qc = []
    for method in methods:
        tab = d[d.group == method]
        wide = tab.pivot(index="case_id", columns="annotation", values="R").loc[ids]
        agg = tab.groupby("case_id").median(numeric_only=True).loc[ids]
        valid = wide.notna().all(axis=1)
        x = agg[["R"]].copy()
        x[V] = np.log(agg.V.where(agg.V > 0))
        x.loc[~valid, :] = np.nan
        if method == N:
            np.testing.assert_allclose(x, base[["R", V]], rtol=1e-12, atol=1e-12)
        for scope in ("all", "thin", "thick"):
            ii = groups[scope]
            index = groups[scope].index[ii]
            sel = tab[tab.case_id.isin(index)]
            mat = wide.loc[index].dropna()
            raw_loss = agg.loc[index, "lost_ml_raw"]
            qc.append(
                dict(
                    method=method,
                    scope=scope,
                    n=len(index),
                    complete=len(mat),
                    ICC21=agreement(mat.to_numpy()),
                    empty_cases=sel.loc[sel.n == 0, "case_id"].nunique(),
                    lt50_cases=sel.loc[sel.n < 50, "case_id"].nunique(),
                    empty_masks=(sel.n == 0).sum(),
                    lt50_masks=(sel.n < 50).sum(),
                    min_vox=sel.n.min(),
                    median_vox=agg.loc[index, "n"].median(),
                    grid_loss=agg.loc[index, "lost_grid"].median(),
                    volume_loss=raw_loss.median(),
                    q25=raw_loss.quantile(0.25),
                    q75=raw_loss.quantile(0.75),
                    relative_to_N2=agg.loc[index, "lost_ml_vs_n2"].median(),
                )
            )
            if method != N:
                u, v = evaluate(x, method, scope)
                reports.append(u)
                runs.append(v)
    assert abs(qc[0]["ICC21"] - 0.99076) < 1e-5
    write("retention", pd.DataFrame(qc))
    write("controls", pd.concat(reports))
    write("control_repeats", pd.concat(runs))


if __name__ == "__main__":
    if "--pilot" in sys.argv:
        u, v = evaluate(base, N, "all", True)
        check_reference(u, v)
        print("matched Gate 2 CV M0 pilot; folds matched across 20 repeats")
        print(u[["model", "penalty", "cv_auc", "brier", "lrt_p"]])
    elif "--native" in sys.argv:
        primary()
    else:
        controls()
