"""Apply frozen scores once. All validation fits are descriptive only."""

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import statsmodels.api as sm
from freeze import DIR, P, check, dump, g, linear, read, sha, variant, write
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score


def score_stats(scores, y):
    # Stratified patient bootstrap with the same case multiplicities across all predictions.
    n = int(y.sum())
    m = len(y) - n
    rng = np.random.default_rng(P["seed"])
    w1 = rng.multinomial(n, np.full(n, 1 / n), size=P["bootstrap"]) / n
    w0 = rng.multinomial(m, np.full(m, 1 / m), size=P["bootstrap"]) / m
    table = {}
    for name, logits in scores.items():
        p = expit(logits)
        a = p[y == 1, None]
        b = p[None, y == 0]
        kernel = (a > b).astype(float) + 0.5 * (a == b)
        auc = kernel.mean()
        assert np.isclose(auc, roc_auc_score(y, p))
        v1 = kernel.mean(axis=1)
        v0 = kernel.mean(axis=0)
        z = norm.ppf(0.975) * np.sqrt(v1.var(ddof=1) / n + v0.var(ddof=1) / m)
        boot = ((w1 @ kernel) * w0).sum(axis=1)
        citl = brentq(lambda shift: expit(logits + shift).sum() - n, -100, 100)
        slope = sm.Logit(y, sm.add_constant(logits)).fit(
            disp=False, maxiter=150, tol=1e-9
        )
        assert slope.mle_retvals["converged"]
        metrics = dict(
            model=name,
            auc=auc,
            auc_lo=max(auc - z, 0.0),
            auc_hi=min(1.0, auc + z),
            brier=np.mean((p - y) ** 2),
            citl=citl,
            slope=slope.params[1],
            mean_prediction=p.mean(),
        )
        table[name] = (metrics, boot, v1, v0)
    for name, (metrics, boot, v1, v0) in table.items():
        for ref in ("M0", "M1b_lt40"):
            baseline, s, u, v = table[ref]
            delta = metrics["auc"] - baseline["auc"]
            se = np.sqrt((v1 - u).var(ddof=1) / n + (v0 - v).var(ddof=1) / m)
            lo, hi = np.percentile(boot - s, [2.5, 97.5])
            p = 2 * norm.sf(abs(delta) / se) if se > 0 else (1.0 if delta == 0 else 0.0)
            metrics.update(
                {
                    ref + "_dauc": delta,
                    ref + "_lo": lo,
                    ref + "_hi": hi,
                    ref + "_delong_p": p if name != ref else np.nan,
                    ref + "_dbrier": metrics["brier"] - baseline["brier"],
                }
            )
        yield metrics


def validation(x, labels, fits, dev, primary=True):
    y = labels.necrosis.to_numpy()
    assert x.index.equals(labels.index) and x.notna().all().all()
    predictions = pd.DataFrame(index=x.index)
    reports = []
    for est, coefs in fits.items():
        scores = {k: linear(x, m) for k, m in coefs.items()}
        for k, val in scores.items():
            predictions[est + "_" + k] = expit(val)
        reports.extend(dict(estimator=est, **row) for row in score_stats(scores, y))
    assoc = []
    if not primary:
        return predictions.reset_index(), reports, assoc
    groups = {
        "all": x.Z_spacing > 0,
        "thin": x.Z_spacing <= 3,
        "thick": x.Z_spacing > 3,
        "le4cm": labels.size_cm <= 4,
        "gt4cm": labels.size_cm > 4,
    }
    z = g.standardized(x[["logV", "R", "D"]])
    for scope, mask in groups.items():
        target = labels.necrosis[mask]
        assert target.nunique() == 2
        for field in ["R", "D"] if scope == "all" else ["R"]:
            u = g.auc_ci(x.loc[mask, field], target)
            fit = g.fit(z.loc[mask], target, ["logV", field])
            adj = g.odds(fit, field)
            ratio = dev[field].std() / x[field].std()
            out = dict(
                scope=scope,
                feature=field,
                n=len(target),
                positive=int(target.sum()),
                **u,
                reverse_auc=1 - u["auc"],
                **adj,
                sample_sd=x[field].std(),
                dev_sd=dev[field].std(),
                OR_dev_sd=adj["OR"] ** ratio,
                lo_dev_sd=adj["lo"] ** ratio,
                hi_dev_sd=adj["hi"] ** ratio,
            )
            for k in ("M0", "M0_R"):
                probs = predictions.loc[mask, "L2_" + k]
                out[k + "_auc"] = roc_auc_score(target, probs)
                out[k + "_brier"] = np.mean((target - probs) ** 2)
            assoc.append(out)
    return predictions.reset_index(), reports, assoc


def validate():
    check("freeze.sha256.json")
    assert not (DIR / "holdout.sealed.json").exists()
    m = json.loads((DIR / "models.json").read_text())
    labels = read("holdout_labels.csv").set_index("case_id")
    assert (
        labels.index.tolist() == m["holdout_ids"]
        and labels.necrosis.sum() == 26
        and labels.size_cm.gt(0).all()
    )
    raw = read("holdout_official.csv")
    dev = read("dev_primary.csv").set_index("case_id")
    assert not set(labels.index) & set(dev.index)
    assert len(raw) == 324 and raw.kept_vox.gt(0).all()
    pred = []
    results = []
    assoc = []
    for k in P["variants"]:
        x = variant(raw, k)
        p, t, a = validation(x, labels, m["fits"][k], dev, k == "N2+_20")
        pred.append(p.assign(variant=k))
        results.extend(dict(variant=k, **u) for u in t)
        if k == "N2+_20":
            assoc = a
    assert len(results) == 40 and len(assoc) == 6
    check("freeze.sha256.json")
    write("holdout_predictions.csv", pd.concat(pred))
    write("holdout_metrics.csv", results)
    write("holdout_associations.csv", assoc)
    names = [
        "freeze.sha256.json",
        "holdout_official.csv",
        "holdout_labels.csv",
        "holdout_predictions.csv",
        "holdout_metrics.csv",
        "holdout_associations.csv",
    ]
    dump(
        "holdout.sealed.json",
        dict(
            sealed_utc=datetime.now(timezone.utc).isoformat(),
            files={p: sha(p) for p in names},
        ),
    )
    print("SEALED", sha("holdout.sealed.json"))


def smoke():
    # Independent development-only execution to check shapes and paired tests.
    from freeze import data
    from sklearn.linear_model import LogisticRegression

    f = variant(read(data), "N2+_20")
    d = (
        read("../gate2/dev_endpoints.csv")
        .set_index("case_id")
        .rename(columns={"A": "necrosis"})
    )
    d["size_cm"] = read("../gate25/size.csv").set_index("case_id").size_cm
    assert d.index.equals(f.index)
    models = {}
    for k, fields in P["models"].items():
        a = f[fields]
        sc = a.std(ddof=0)
        fit = LogisticRegression(max_iter=1500).fit((a - a.mean()) / sc, d.necrosis)
        models[k] = dict(
            columns=fields,
            mean=a.mean().to_numpy(),
            scale=sc.to_numpy(),
            coef=fit.coef_[0],
            intercept=fit.intercept_[0],
        )
    pr, t, a = validation(f, d, {"L2": models}, f)
    assert len(t) == 5 and len(a) == 6 and t[0]["M0_dauc"] == 0
    assert np.isclose(t[0]["M1b_lt40_delong_p"], t[3]["M0_delong_p"])
    assert np.isclose(t[0]["M1b_lt40_lo"], -t[3]["M0_hi"])
    assert np.isclose(a[0]["OR"], 0.59142275)
    print("development-only smoke passed")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        smoke()
    else:
        validate()
