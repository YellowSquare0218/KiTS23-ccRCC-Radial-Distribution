"""One pass through the frozen M3 models, paired with sealed L2 M0_R predictions."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent
V1 = OUT.parent / "protocol_v1"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    for path, dir_ in [("frozen.sha256.json", OUT), ("protocol_v1_before.json", V1)]:
        for name, h in json.loads((OUT / path).read_text()).items():
            assert sha(dir_ / name) == h, name


def placements(p, y):
    a, b = p[y == 1, None], p[None, y == 0]
    phi = (a > b).astype(float) + 0.5 * (a == b)
    assert np.isclose(phi.mean(), roc_auc_score(y, p))
    return phi.mean(), phi.mean(1), phi.mean(0)


def se(v, w):
    return np.sqrt(v.var(ddof=1) / len(v) + w.var(ddof=1) / len(w))


def report(name, p, y, ref, lp):
    np.testing.assert_allclose(p, expit(lp), atol=1e-13, rtol=0)
    auc, v, w = placements(p, y)
    a0, v0, w0 = ref
    delta = auc - a0
    width = norm.ppf(0.975) * se(v, w)
    s = se(v - v0, w - w0)
    paired = 2 * norm.sf(abs(delta) / s) if s else float(delta == 0)
    citl = brentq(lambda shift: expit(lp + shift).sum() - y.sum(), -100, 100)
    slope = np.nan
    if np.ptp(lp) > 1e-10:
        diag = sm.Logit(y, sm.add_constant(lp)).fit(disp=False, maxiter=200)
        assert diag.mle_retvals["converged"]
        slope = diag.params[1]
    return dict(
        model=name,
        n=len(y),
        events=int(y.sum()),
        auc=auc,
        lo=max(0, auc - width),
        hi=min(1, auc + width),
        brier=((p - y) ** 2).mean(),
        CITL=citl,
        slope=slope,
        delta_auc=delta,
        paired_DeLong_P=paired if name != "M0_R" else np.nan,
    )


def main():
    assert not (OUT / "evaluated.json").exists()
    verify()
    bundle = json.loads((OUT / "models.json").read_text())
    x = (
        pd.read_csv(OUT / "holdout_features.csv", float_precision="round_trip")
        .set_index("case_id", verify_integrity=True)
        .sort_index()
    )
    assert len(x) == 81 and (x.annotation == "official").all()
    assert not set(x.index) & set(bundle["dev_ids"])
    assert (
        x.filter(regex="^original_").shape == (81, 107)
        and np.isfinite(x.filter(regex="^original_")).all().all()
    )
    scores = pd.DataFrame(index=x.index)
    for m in bundle["fits"]:
        z = (x[m["columns"]].to_numpy() - m["mean"]) / m["scale"]
        scores[m["model"]] = z @ np.asarray(m["coef"]) + m["intercept"]
    assert scores.shape == (81, 3) and np.isfinite(scores).all().all()
    pred = pd.read_csv(V1 / "holdout_predictions.csv", float_precision="round_trip")
    refp = (
        pred[pred.variant == "N2+_20"]
        .set_index("case_id", verify_integrity=True)
        .sort_index()
    )
    lab = (
        pd.read_csv(V1 / "holdout_labels.csv")
        .set_index("case_id", verify_integrity=True)
        .sort_index()
    )
    assert x.index.equals(refp.index) and x.index.equals(lab.index)
    y = lab.necrosis.to_numpy(dtype=int)
    assert y.sum() == 26 and set(y) == {0, 1}
    ref = refp.L2_M0_R.to_numpy()
    comp = placements(ref, y)
    rows = [report("M0_R", ref, y, comp, logit(ref))]
    preds = pd.DataFrame(dict(M0_R=ref), index=x.index)
    for name in scores:
        lp = scores[name].to_numpy()
        p = expit(lp)
        rows.append(report(name, p, y, comp, lp))
        preds[name] = p
    metrics = pd.DataFrame(rows)
    verify()
    preds.to_csv(OUT / "predictions.csv", mode="x")
    metrics.to_csv(OUT / "holdout_metrics.csv", index=False, mode="x")
    files = [
        "frozen.sha256.json",
        "holdout_features.csv",
        "predictions.csv",
        "holdout_metrics.csv",
    ]
    with (OUT / "evaluated.json").open("x") as f:
        json.dump(
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                sha256={k: sha(OUT / k) for k in files},
            ),
            f,
            indent=2,
        )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    if "--test" in sys.argv:
        rng = np.random.default_rng(123)
        y = np.arange(81) % 3 == 0
        z = rng.normal(size=len(y)).round(1)
        p = expit(z)
        comp = placements(p, y)
        a = report("t", p, y, comp, z)
        b = report("u", expit(-z), y, comp, -z)
        assert (
            np.isclose(a["auc"] + b["auc"], 1)
            and a["paired_DeLong_P"] == 1
            and np.isclose(a["slope"], -b["slope"])
        )
        print("Paired synthetic check OK")
    else:
        main()
