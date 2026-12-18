"""Nested M3 development. Reads no holdout features or labels."""

import hashlib
import json
import platform
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from scipy.stats import mannwhitneyu, rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
P = json.loads((OUT / "design.json").read_text())
names = P["models"]
Cs = P["C_grid"]
seed = P["seed"]
warnings.simplefilter("error", ConvergenceWarning)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, mode="x")


def write(name, obj):
    with (OUT / name).open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def icc(a):
    # subjects x annotations x features
    n, k, d = a.shape
    assert k == 3 and n > 1
    subjects = a.mean(1, keepdims=True)
    readers = a.mean(0, keepdims=True)
    grand = subjects.mean(0, keepdims=True)
    p = k * subjects[:, 0, :].var(0, ddof=1)
    r = n * readers[0].var(0, ddof=1)
    error = ((a - subjects - readers + grand) ** 2).sum((0, 1)) / ((n - 1) * (k - 1))
    denom = p + (k - 1) * error + k * (r - error) / n
    return np.divide(p - error, denom, out=np.full(d, np.nan), where=denom > 0)


def reliability(a, thin, features):
    med = np.median(a, axis=1)
    rho = icc(a)
    u, p = mannwhitneyu(
        med[thin],
        med[~thin],
        axis=0,
        method="asymptotic",
        alternative="two-sided",
        use_continuity=True,
    )
    return pd.DataFrame(
        dict(
            feature=features,
            family=[
                x.split("_")[1] if x.startswith("original_") else "R" for x in features
            ],
            ICC21=rho,
            stable=rho >= P["icc_min"],
            thin_median=np.median(med[thin], axis=0),
            thick_median=np.median(med[~thin], axis=0),
            U=u,
            p=p,
            nominal=p < 0.05,
        )
    )


def design(a, tr, va):
    med = np.median(a[tr], axis=1)
    sc = StandardScaler().fit(med)
    train = sc.transform(med)
    test = sc.transform(np.median(a[va], axis=1)) if len(va) else None
    selected = icc(a[tr]) >= P["icc_min"]
    return train, test, selected, sc


def fit(x, y, name, c):
    if name == "M3_l2":
        lr = LogisticRegression(
            solver="lbfgs", C=c, tol=1e-8, max_iter=10000, random_state=seed
        )
    else:
        lr = LogisticRegression(
            solver="liblinear",
            l1_ratio=1.0,
            C=c,
            tol=1e-6,
            max_iter=50000,
            random_state=seed,
        )
    lr.fit(x, y)
    assert np.isfinite(lr.coef_).all() and np.isfinite(lr.intercept_).all()
    return lr


def inner_auc(pred, y):
    pos = y == 1
    n = pos.sum()
    return (rankdata(pred)[pos].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def tune(a, y, train):
    # Refit medians, ICC and scale within every inner training set.
    curves = np.zeros((3, len(Cs), 5))
    sk = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for j, (t, v) in enumerate(sk.split(train, y[train])):
        tr, va = train[t], train[v]
        x, w, stable, _ = design(a, tr, va)
        for mi, model in enumerate(names):
            mask = stable if mi == 2 else np.ones_like(stable)
            xt = np.ascontiguousarray(x[:, mask])
            xv = w[:, mask]
            for z, c in enumerate(Cs):
                lr = fit(xt, y[tr], model, c)
                curves[mi, z, j] = inner_auc(lr.predict_proba(xv)[:, 1], y[va])
    means = curves.mean(2)
    best = np.argmax(means.round(12), axis=1)
    return [Cs[j] for j in best], means


def run_split(a, y, tr, va):
    assert not np.intersect1d(tr, va).size
    chosen, scores = tune(a, y, tr)
    x, w, stable, sc = design(a, tr, va)
    estimates = []
    preds = []
    for j, name in enumerate(names):
        selected = stable if j == 2 else np.ones_like(stable)
        lr = fit(np.ascontiguousarray(x[:, selected]), y[tr], name, chosen[j])
        coef = lr.coef_[0]
        estimates.append(
            dict(
                model=name,
                C=chosen[j],
                n_in=int(selected.sum()),
                nonzero=int(np.count_nonzero(coef)),
                selected=np.flatnonzero(selected).tolist(),
                mean=sc.mean_[selected].tolist(),
                scale=sc.scale_[selected].tolist(),
                intercept=float(lr.intercept_[0]),
                coef=coef.tolist(),
                mean_inner_auc=scores[j].tolist(),
            )
        )
        if len(va):
            preds.append(lr.predict_proba(w[:, selected])[:, 1])
        else:
            expected = lr.predict_proba(x[:, selected])[:, 1]
            zz = (
                np.median(a[tr], axis=1)[:, selected] - sc.mean_[selected]
            ) / sc.scale_[selected]
            np.testing.assert_allclose(
                expected, expit(zz @ coef + lr.intercept_[0]), atol=1e-11, rtol=0
            )
    return estimates, np.asarray(preds)


def init_worker(features, labels, splits):
    # Spawned workers need the same development inputs as forked workers.
    global A, y, test_indices
    A, y, test_indices = features, labels, splits


def split_job(k):
    va = test_indices[k]
    tr = np.setdiff1d(np.arange(190), va)
    return run_split(A, y, tr, va)


def load():
    df = pd.read_csv(
        OUT / "dev_features.csv", float_precision="round_trip"
    ).sort_values(["case_id", "annotation"])
    ids = df.case_id.unique().tolist()
    lock = json.loads((ROOT / "gate2/lock.json").read_text())
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == lock["dev_ids_sha256"]
    assert (
        len(ids) == 190
        and len(df) == 570
        and (df.annotation.to_numpy().reshape(190, 3) == [1, 2, 3]).all()
    )
    features = [k for k in df if k.startswith("original_")]
    a = df[features].to_numpy().reshape(190, 3, 107)
    assert np.isfinite(a).all()
    th = df.Z_spacing.to_numpy().reshape(190, 3)[:, 0] <= 3
    assert th.sum() == 106
    labels = (
        pd.read_csv(ROOT / "gate2/dev_endpoints.csv", usecols=["case_id", "A"])
        .set_index("case_id")
        .loc[ids, "A"]
        .to_numpy()
    )
    assert labels.sum() == 42
    splits = (
        pd.read_csv(ROOT / "gate2/cv_splits.csv")
        .query("endpoint=='A' and group=='N2+'")
        .sort_values(["repeat", "fold"])
    )
    val = [
        np.array([ids.index(i) for i in fold.split("|")]) for fold in splits.test_ids
    ]
    assert len(val) == 100 and all(
        sorted(np.concatenate(val[k : k + 5])) == list(range(190))
        for k in range(0, 100, 5)
    )
    return a, labels, ids, features, th, val


def benchmark(a, ids, features, th):
    g = pd.read_csv(ROOT / "gate1/features.csv", float_precision="round_trip")
    g = g[(g.group == "N2+") & (g.q == 20)].sort_values(["case_id", "annotation"])
    assert g.case_id.tolist() == np.repeat(ids, 3).tolist()
    r = g.R_radial_ratio.to_numpy().reshape(190, 3, 1)
    result = reliability(
        np.concatenate([a, r], axis=2), th, features + ["R_radial_ratio"]
    )
    ref = result.iloc[-1]
    assert abs(ref.ICC21 - 0.99076) < 1e-5 and abs(ref.p - 0.10601) < 1e-5
    summary = []
    for family, x in [("All", result.iloc[:-1]), *result.groupby("family")]:
        summary.append(
            dict(
                family=family,
                n=len(x),
                median_ICC=x.ICC21.median(),
                stable=int(x.stable.sum()),
                stable_pct=100 * x.stable.mean(),
                p_lt_05=int(x.nominal.sum()),
                p_lt_05_pct=100 * x.nominal.mean(),
            )
        )
    return result, summary


def develop():
    assert not (OUT / "models.json").exists()
    result, summary = benchmark(A, ids, features, thin)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    oof = np.full((20, 3, 190), np.nan)
    folds = []
    with ProcessPoolExecutor(
        max_workers=8, initializer=init_worker, initargs=(A, y, test_indices)
    ) as pool:
        for k, (fits, p) in enumerate(pool.map(split_job, range(100))):
            oof[k // 5][:, test_indices[k]] = p
            for m in fits:
                folds.append(
                    dict(
                        repeat=k // 5 + 1,
                        fold=k % 5 + 1,
                        model=m["model"],
                        C=m["C"],
                        n_in=m["n_in"],
                        nonzero=m["nonzero"],
                    )
                )
            if (k + 1) % 20 == 0:
                print("folds", k + 1, flush=True)
    assert np.isfinite(oof).all()
    metrics = []
    pred = []
    for i in range(20):
        for j, name in enumerate(names):
            p = oof[i, j]
            metrics.append(
                dict(
                    repeat=i + 1,
                    model=name,
                    auc=roc_auc_score(y, p),
                    brier=np.mean((y - p) ** 2),
                )
            )
        for k, case in enumerate(ids):
            pred.append(
                dict(
                    repeat=i + 1,
                    case_id=case,
                    **{name: oof[i, j, k] for j, name in enumerate(names)},
                )
            )
    frozen, _ = run_split(A, y, np.arange(190), np.array([], int))
    coefficients = []
    for model in frozen:
        model["columns"] = [features[k] for k in model["selected"]]
        for col, b in zip(model["columns"], model["coef"]):
            if b != 0:
                coefficients.append(
                    dict(model=model["model"], feature=col, coefficient=b)
                )
        print(model["model"], model["C"], model["n_in"], model["nonzero"])
    frame = pd.DataFrame(metrics)
    group = (
        frame.groupby("model", sort=False)
        .agg(auc=("auc", "mean"), sd=("auc", "std"), brier=("brier", "mean"))
        .reset_index()
    )
    print(group.to_string(index=False))
    csv("reliability", result)
    csv("families", summary)
    csv(
        "dev_median",
        pd.DataFrame(np.median(A, axis=1), index=ids, columns=features)
        .rename_axis("case_id")
        .reset_index(),
    )
    csv("outer_tuning", folds)
    csv("oof", pred)
    csv("repeats", frame)
    csv("cv", group)
    csv("coefficients", coefficients)
    write(
        "models.json",
        dict(
            frozen_utc=datetime.now(timezone.utc).isoformat(),
            versions=dict(
                python=platform.python_version(),
                sklearn=sklearn.__version__,
                numpy=np.__version__,
                scipy=scipy.__version__,
                pandas=pd.__version__,
            ),
            dev_ids=ids,
            fits=frozen,
        ),
    )
    files = [
        "design.json",
        "radiomics.json",
        "extract.py",
        "train.py",
        "evaluate.py",
        "models.json",
        "dev_features.csv",
        "cv.csv",
        "reliability.csv",
        "../gate2/cv_splits.csv",
        "../gate2/dev_endpoints.csv",
        "../gate25/physical.py",
        "../gate25/prepare.py",
        "protocol_v1_before.json",
    ]
    write("frozen.sha256.json", {name: digest(OUT / name) for name in files})


if __name__ == "__main__":
    if "--test" in sys.argv:
        rng = np.random.default_rng(seed)
        data = rng.normal(size=(190, 1, 107)) + rng.normal(
            size=(190, 3, 107)
        ) * np.linspace(0.01, 0.6, 107)
        assert abs(icc(np.repeat(data[:, :1, :], 3, axis=1)) - 1).max() < 1e-12
        labels = np.arange(190) % 5 == 0
        fits, p = run_split(
            data, labels.astype(int), np.arange(152), np.arange(152, 190)
        )
        assert p.shape == (3, 38) and np.isfinite(p).all()
        print("Synthetic fold checked")
    else:
        A, y, ids, features, thin, test_indices = load()
        if "--pilot" in sys.argv:
            out, s = benchmark(A, ids, features, thin)
            fits, p = split_job(0)
            assert p.shape == (3, 38) and np.isfinite(p).all()
            print(
                "outer fold check",
                [(m["model"], m["n_in"], m["C"], m["nonzero"]) for m in fits],
            )
        else:
            develop()
