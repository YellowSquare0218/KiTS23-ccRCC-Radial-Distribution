"""Gate 2. Run only with the locked development-only feature and endpoint files."""

import hashlib
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels.api as sm
from scipy.stats import chi2, mannwhitneyu, norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / "lock.json").read_text())
V = "log_volume"
S = {"D": "D_relative", "R": "R_radial_ratio", "C": "C_offset", "L": "L_lcc"}
CORE = [V, "HU_median", "HU_iqr"]
FRACTIONS = {"M1b_lt40": "F_lt40", "M1b_rel": "F_rel_low"}
ALL = CORE + ["HU_p85"] + list(FRACTIONS.values()) + list(S.values())
G = P["group"]
Q = P["q"]
warnings.simplefilter("error", ConvergenceWarning)


def save(name, rows):
    pd.DataFrame(rows).to_csv(ROOT / (name + ".csv"), index=False, float_format="%.12g")


def dataset():
    src = ROOT.parent / "gate1" / "features.csv"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == P["feature_sha256"]
    df = pd.read_csv(src, float_precision="round_trip").rename(columns=P["columns"])
    ids = sorted(df.case_id.unique())
    assert (
        len(ids) == 190
        and hashlib.sha256("\n".join(ids).encode()).hexdigest() == P["dev_ids_sha256"]
    )
    frames = {}
    for group, q in [(G, 10), (G, Q), (G, 30), ("N0", Q)]:
        sub = df[(df.group == group) & (df.q == q)]
        assert (
            len(sub) == 570
            and set(sub.case_id) == set(ids)
            and set(sub.annotation) == {1, 2, 3}
        )
        assert not sub.duplicated(["case_id", "annotation"]).any()
        cols = ["V_tumor", "Z_spacing"] + ALL[1:]
        assert np.isfinite(sub[cols].to_numpy()).all() and sub.V_tumor.gt(0).all()
        x = sub.groupby("case_id")[cols].median().loc[ids]
        x[V] = np.log(x.V_tumor)
        assert (x.Z_spacing <= 3).sum() == 106
        frames[group, q] = x
    for q in (10, 30):
        assert frames[G, q][ALL[:6]].equals(frames[G, Q][ALL[:6]])
    y = pd.read_csv(ROOT / "dev_endpoints.csv").set_index("case_id")
    assert y.index.tolist() == ids and y.isin([0, 1]).all().all()
    assert (y.A | y.B).equals(y.C) and y.sum().tolist() == [42, 71, 83]
    return frames, y


def standardized(x):
    return (x - x.mean()) / x.std(ddof=1)


def fit(x, y, cols):
    assert len(set(cols)) == len(cols)
    design = sm.add_constant(x[cols], has_constant="add")
    assert np.linalg.matrix_rank(design) == len(cols) + 1
    m = sm.Logit(y, design).fit(method="newton", disp=False, maxiter=150, tol=1e-9)
    assert m.mle_retvals["converged"] and np.isfinite(m.bse).all()
    return m


def odds(m, v, prefix=""):
    b = m.params[v]
    d = norm.ppf(0.975) * m.bse[v]
    return {
        prefix + k: t
        for k, t in zip(
            ["OR", "lo", "hi", "wald_p"],
            [np.exp(b), np.exp(b - d), np.exp(b + d), m.pvalues[v]],
        )
    }


def nested(m, ref):
    assert set(ref.model.exog_names).issubset(m.model.exog_names) and m.nobs == ref.nobs
    stat = 2 * (m.llf - ref.llf)
    assert stat >= -1e-7 and m.df_model > ref.df_model
    return dict(
        lr=stat,
        df=m.df_model - ref.df_model,
        lrt_p=chi2.sf(max(0, stat), m.df_model - ref.df_model),
        delta_aic=m.aic - ref.aic,
    )


def auc_ci(x, y):
    # Empirical AUC with higher values predicting positive. DeLong placement variance, ties get 1/2.
    a = x[y == 1].to_numpy()[:, None]
    b = x[y == 0].to_numpy()[None, :]
    phi = (a > b).astype(float) + 0.5 * (a == b)
    auc = phi.mean()
    var = phi.mean(1).var(ddof=1) / a.size + phi.mean(0).var(ddof=1) / b.size
    half = norm.ppf(0.975) * np.sqrt(var)
    u, p = mannwhitneyu(
        a.ravel(), b.ravel(), alternative="two-sided", method="asymptotic"
    )
    assert abs(auc - u / phi.size) < 1e-10 and abs(auc - roc_auc_score(y, x)) < 1e-10
    return dict(
        auc=auc, auc_lo=max(0, auc - half), auc_hi=min(1, auc + half), u=u, mw_p=p
    )


def associations(x, y, e):
    z = standardized(x[ALL])
    z["V2"] = z[V] ** 2
    for v in ALL:
        a = dict(endpoint=e, feature=v, sd=x[v].std(ddof=1), **auc_ci(x[v], y))
        if v != V:
            a.update(odds(fit(z, y, [V, v]), v, "linear_"))
            a.update(odds(fit(z, y, [V, "V2", v]), v, "quadratic_"))
        else:
            a.update(odds(fit(z, y, [V]), V, "unadjusted_"))
        yield a


def base_models():
    return {
        "M0": [V],
        "M1a": CORE,
        **{name: CORE + [v] for name, v in FRACTIONS.items()},
    }


def additions(bestcols, extra=False, control=False):
    add = {k: [v] for k, v in S.items() if not control or k in ("D", "R")}
    if not control:
        add["combo"] = [S["D"], S["C"]]
        if extra:
            add["DRC"] = [S["D"], S["R"], S["C"]]
    return {"M2_" + k: bestcols + cols for k, cols in add.items()}


def choose(z, y):
    fits = {k: fit(z, y, CORE + [v]) for k, v in FRACTIONS.items()}
    return min(fits, key=lambda k: fits[k].aic), fits


def compare(x, y, e, group, extra):
    z = standardized(x[ALL])
    best, models = choose(z, y)
    designs = base_models()
    designs.update(additions(designs[best], extra, group == "N0"))
    models["null"] = fit(z, y, [])
    report = []
    ors = []
    for name, cols in designs.items():
        if name not in models:
            models[name] = fit(z, y, cols)
        m = models[name]
        ref = {"M0": "null", "M1a": "M0", "M1b_lt40": "M1a", "M1b_rel": "M1a"}.get(
            name, best
        )
        vif = np.diag(np.linalg.inv(z[cols].corr().to_numpy()))
        key = dict(endpoint=e, group=group, model=name, baseline=best)
        report.append(
            dict(
                **key,
                reference=ref,
                aic=m.aic,
                max_vif=vif.max(),
                **nested(m, models[ref]),
            )
        )
        for v, b in zip(cols, vif):
            ors.append(dict(**key, feature=v, vif=b, **odds(m, v)))
    return best, report, ors


def splits(x, y):
    kf = RepeatedStratifiedKFold(
        n_splits=P["folds"], n_repeats=P["repeats"], random_state=P["seed"]
    )
    return list(kf.split(x, y))


def cv(x, y, e, group, extra, splitlist, pilot=False):
    base = base_models()
    rows = []
    details = []
    assignment = []
    repeats = 1 if pilot else P["repeats"]
    for r in range(repeats):
        oof = {}
        covered = np.zeros(len(y), int)
        for j, (tr, va) in enumerate(
            splitlist[r * P["folds"] : (r + 1) * P["folds"]], 1
        ):
            covered[va] += 1
            assert not set(tr) & set(va)
            sc = StandardScaler().fit(x.iloc[tr][ALL])
            train = pd.DataFrame(
                sc.transform(x.iloc[tr][ALL]), columns=ALL, index=x.index[tr]
            )
            valid = pd.DataFrame(
                sc.transform(x.iloc[va][ALL]), columns=ALL, index=x.index[va]
            )
            yt = y.iloc[tr]
            best, options = choose(train, yt)
            meta = dict(
                endpoint=e,
                group=group,
                repeat=r + 1,
                fold=j,
                choice=best,
                aic_lt40=options["M1b_lt40"].aic,
                aic_rel=options["M1b_rel"].aic,
            )
            assignment.append(dict(**meta, test_ids="|".join(x.index[va])))
            designs = {**base, **additions(base[best], extra, group == "N0")}
            prob = {}
            for k, cols in designs.items():
                model = LogisticRegression(
                    C=P["C"],
                    solver="lbfgs",
                    max_iter=1500,
                    tol=1e-9,
                    random_state=P["seed"],
                )
                model.fit(train[cols], yt)
                prob[k] = model.predict_proba(valid[cols])[:, 1]
            prob["M1_best"] = prob[best]
            for k, p in prob.items():
                oof.setdefault(k, np.full(len(y), np.nan))[va] = p
                details.append(
                    dict(
                        **meta,
                        model=k,
                        auc=roc_auc_score(y.iloc[va], p),
                        brier=np.mean((y.iloc[va].to_numpy() - p) ** 2),
                    )
                )
        assert (covered == 1).all()
        assert all(np.isfinite(p).all() for p in oof.values())
        auc = {k: roc_auc_score(y, p) for k, p in oof.items()}
        brier = {k: np.mean((y.to_numpy() - p) ** 2) for k, p in oof.items()}
        for k in oof:
            ref = (
                "M1_best"
                if k.startswith("M2_")
                else ("M0" if k == "M1a" else "M1a" if k != "M0" else None)
            )
            rows.append(
                dict(
                    endpoint=e,
                    group=group,
                    repeat=r + 1,
                    model=k,
                    auc=auc[k],
                    brier=brier[k],
                    reference=ref,
                    delta_auc=auc[k] - auc[ref] if ref else np.nan,
                    delta_brier=brier[k] - brier[ref] if ref else np.nan,
                )
            )
    summary = []
    for k, sub in pd.DataFrame(rows).groupby("model", sort=False):
        folds = pd.DataFrame([a for a in details if a["model"] == k])
        summary.append(
            dict(
                endpoint=e,
                group=group,
                model=k,
                auc=sub.auc.mean(),
                auc_sd=sub.auc.std(),
                brier=sub.brier.mean(),
                brier_sd=sub.brier.std(),
                cv_reference=sub.reference.iloc[0],
                delta_auc=sub.delta_auc.mean(),
                delta_brier=sub.delta_brier.mean(),
                fold_auc=folds.auc.mean(),
                fold_auc_sd=folds.auc.std(),
                train_lt40=int((folds.choice == "M1b_lt40").sum()),
                train_rel=int((folds.choice == "M1b_rel").sum()),
            )
        )
    return summary, rows, assignment


def sensitivity(frames, y, e, best, v):
    tables = []
    layers = []
    core = base_models()[best]
    for q in (10, Q, 30):
        x = frames[G, q]
        z = standardized(x[ALL])
        for label, cols in [("M0", [V]), (best, core)]:
            fit1 = fit(z, y, cols + [v])
            tables.append(
                dict(
                    endpoint=e,
                    feature=v,
                    q=q,
                    reference=label,
                    **odds(fit1, v),
                    **nested(fit1, fit(z, y, cols)),
                )
            )
    x = frames[G, Q]
    z = standardized(x[ALL])
    for layer, mask in [("thin", x.Z_spacing <= 3), ("thick", x.Z_spacing > 3)]:
        yy = y[mask]
        layers.append(
            dict(
                endpoint=e,
                feature=v,
                stratum=layer,
                n=len(yy),
                positive=int(yy.sum()),
                **auc_ci(x.loc[mask, v], yy),
                **odds(fit(z.loc[mask], yy, [V, v]), v),
            )
        )
    return tables, layers


def run():
    pilot = "--pilot" in sys.argv
    frames, ys = dataset()
    x = frames[G, Q]
    rho = x[ALL].corr(method="spearman")
    extra = bool(abs(rho.loc[S["D"], S["R"]]) < P["drc_if_abs_spearman_below"])
    print("Spearman D,R", rho.loc[S["D"], S["R"]], "add DRC", extra, flush=True)
    univariate = []
    tests = []
    coefs = []
    overview = []
    reps = []
    splits_log = []
    quantiles = []
    layers = []
    top = {}
    foldsets = {e: splits(x, ys[e]) for e in ys}
    scores = {}

    def ladder(e, group):
        xx = frames[group, Q]
        best, tab, co = compare(xx, ys[e], e, group, extra)
        report, repeated, who = cv(xx, ys[e], e, group, extra, foldsets[e], pilot)
        tests.extend(tab)
        coefs.extend(co)
        overview.extend(report)
        reps.extend(repeated)
        splits_log.extend(who)
        return best, tab, report

    for e in ys:
        univariate.extend(associations(x, ys[e], e))
        best, tab, report = ladder(e, G)
        names = {"M2_" + k for k in S}
        choice = min([t for t in tab if t["model"] in names], key=lambda t: t["lrt_p"])
        v = S[choice["model"][-1]]
        scores[e] = max(t["delta_auc"] for t in report if t["model"] in names)
        top[e] = (best, v)
        print(e, best, v, flush=True)
    alternate = max(["B", "C"], key=scores.get)
    print("robustness A and", alternate, flush=True)
    for e in ("A", alternate):
        ladder(e, "N0")
        q, strata = sensitivity(frames, ys[e], e, *top[e])
        quantiles.extend(q)
        layers.extend(strata)
    if pilot:
        return
    rho.to_csv(ROOT / "spearman.csv", float_format="%.12g")
    keys = ["endpoint", "group", "model"]
    model_table = pd.DataFrame(overview).merge(
        pd.DataFrame(tests), on=keys, how="left", validate="1:1"
    )
    assert set(model_table.loc[model_table.aic.isna(), "model"]) == {"M1_best"}
    for name, t in [
        ("models", model_table),
        ("associations", univariate),
        ("coefficients", coefs),
        ("cv_repeats", reps),
        ("cv_splits", splits_log),
        ("quantiles", quantiles),
        ("strata", layers),
    ]:
        save(name, t)
    meta = dict(
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
            statsmodels=sm.__version__,
        ),
        positive=ys.sum().to_dict(),
        best=top,
        alternate=alternate,
        delta_ranking=scores,
        sd=x[ALL].std().to_dict(),
        auc="Empirical, positive = higher, DeLong Wald 95% CI, two-sided U test",
        inference="Unpenalized likelihood, Wald OR per sample SD, full-development SD retained in strata. P values nominal. Delta AIC = extended - reference.",
        hashes={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [ROOT / "lock.json", ROOT / "dev_endpoints.csv", Path(__file__)]
        },
    )
    (ROOT / "run.json").write_text(json.dumps(meta, indent=2, default=float))


if __name__ == "__main__":
    run()
