"""Gate 1. Input is restricted to three developer masks and the cropped CT."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "gate1"
Q = (10, 20, 30)
CONV = ["V_tumor", "HU_median", "HU_iqr", "HU_p85", "F_lt40", "F_rel_low"]
SPACE = [
    "D_relative_mean",
    "D_relative_rms",
    "R_radial_ratio",
    "C_offset_mean",
    "C_offset_rms",
    "L_lcc",
]
GROUPS = ["N0", "N0+", "N1", "N1+", "N2", "N2+", "I1+"]


def dev_ids():
    with open(ROOT / "kits_qc.csv", encoding="utf-8-sig") as f:
        dev = {row["case_id"] for row in csv.DictReader(f) if row["annotations"] == "3"}
    assert len(dev) == 190
    return dev


DEV = dev_ids()


def edt(m, s):
    return ndi.distance_transform_edt(np.pad(m, 1), sampling=s)[1:-1, 1:-1, 1:-1]


def isotropic(ct, m, s):
    obj = ndi.find_objects(m, max_label=1)[0]
    margin = np.ceil(10 / s).astype(int)
    box = tuple(
        slice(max(0, sl.start - pad), min(n, sl.stop + pad))
        for sl, pad, n in zip(obj, margin, m.shape)
    )
    sub = ct[box]
    extent = (np.array(sub.shape) - 1) * s
    shape = np.floor(extent + 1e-8).astype(int) + 1
    kwargs = dict(
        matrix=np.diag(1 / s),
        offset=(extent - (shape - 1)) / (2 * s),
        output_shape=tuple(shape),
        mode="nearest",
        prefilter=False,
    )
    return (
        ndi.affine_transform(sub, order=1, output=np.float64, **kwargs),
        ndi.affine_transform(m[box], order=0, output=bool, **kwargs),
    )


def conditions(ct, m, s):
    dist = edt(m, s)
    for d in (0, 1, 2):
        inside = m if d == 0 else dist > d
        yield f"N{d}", ct, inside, s
        yield f"N{d}+", ct, inside & (ct >= 0), s
    iso, mask = isotropic(ct, m, s)
    yield "I1+", iso, (edt(mask, np.ones(3)) > 1) & (iso >= 0), np.ones(3)


def radii(x):
    c = x.mean(axis=0, dtype=np.float64)
    dx = x - c
    sq = np.einsum("ij,ij->i", dx, dx)
    rad = np.sqrt(sq)
    return c, rad, rad.mean(), np.sqrt(sq.mean())


def ratio(x, y):
    return x / y if y > 0 else np.nan


def features(ct, m, s, base):
    idx = np.nonzero(m)
    n = idx[0].size
    info = dict(**base, n=n, V_tumor=n * np.prod(s) / 1000)
    if n == 0:
        for q in Q:
            yield dict(**info, q=q, n_low=0)
        return
    hu = ct[idx].astype(np.float64, copy=False)
    assert np.isfinite(hu).all()
    qs = np.percentile(hu, [10, 20, 30, 25, 50, 75, 85], method="linear")
    p25, p50, p75, p85 = qs[3:]
    info.update(
        HU_median=p50,
        HU_iqr=p75 - p25,
        HU_p85=p85,
        F_lt40=np.mean((hu >= 0) & (hu < 40)),
        F_rel_low=np.mean(hu < p85 - 40),
    )
    if base["group"] == "N0":
        info.update(neg=np.mean(hu < 0), below_m20=np.mean(hu < -20))
    x = np.column_stack(idx) * s
    c, rad, r, rms = radii(x)
    start = np.array([a.min() for a in idx])
    shape = tuple(a.max() - v + 1 for a, v in zip(idx, start))
    for q, t in zip(Q, qs[:3]):
        low = hu <= t
        count = low.sum()
        cl, _, rl, rmsl = radii(x[low])
        delta = np.linalg.norm(cl - c)
        volume = np.zeros(shape, dtype=bool)
        volume[tuple(a[low] - b for a, b in zip(idx, start))] = True
        labels, k = ndi.label(volume, structure=np.ones((3, 3, 3), dtype=bool))
        largest = np.bincount(labels.ravel())[1:].max()
        row = dict(
            **info,
            q=q,
            threshold=t,
            n_low=count,
            low_frac=count / n,
            D_relative_mean=ratio(rl, r),
            D_relative_rms=ratio(rmsl, rms),
            R_radial_ratio=ratio(rad[low].mean(), r),
            C_offset_mean=ratio(delta, r),
            C_offset_rms=ratio(delta, rms),
            L_lcc=largest / count,
        )
        if base["group"] == "N0":
            row.update(
                low_neg=np.mean(hu[low] < 0), low_below_m20=np.mean(hu[low] < -20)
            )
        yield row


def analyze(i):
    if i not in DEV:
        raise PermissionError(i)
    with np.load(OUT / "tmp_roi" / (i + ".npz"), allow_pickle=False) as f:
        ct, masks, s = f["ct"], f["masks"], f["spacing"]
    assert masks.shape == (3, *ct.shape) and masks.dtype == bool and s.shape == (3,)
    rows = []
    for j, m in enumerate(masks, 1):
        original = m.sum() * s.prod() / 1000
        for group, image, roi, spacing in conditions(ct, m, s):
            base = dict(
                case_id=i,
                annotation=j,
                group=group,
                Z_spacing=s[0],
                V_original=original,
            )
            rows.extend(features(image, roi, spacing, base))
    return rows


def smoke():
    a = np.zeros((7, 7, 7), bool)
    a[1:6, 1:6, 1:6] = True
    s = np.array([5.0, 1.0, 1.0])
    assert (edt(a, s) > 1).sum() == 45 and (edt(a, s) > 2).sum() == 5
    u = np.ones(a.shape)
    assert np.array_equal(isotropic(u, a, np.ones(3))[1], a)
    tied = list(features(u, a, s, {"group": "N0"}))[1]
    assert (
        tied["low_frac"] == 1
        and tied["L_lcc"] == 1
        and tied["D_relative_mean"] == 1
        and tied["C_offset_mean"] == 0
    )
    for i in sorted(DEV)[:2]:
        rows = analyze(i)
        assert len(rows) == 63
        for r in rows:
            assert (
                r["n"] > 0
                and 0 < r["L_lcc"] <= 1
                and r["n_low"] >= int(r["q"] * r["n"] / 100)
            )
            assert r["C_offset_mean"] <= r["R_radial_ratio"] + 1e-10
        print(
            i,
            [
                (r["group"], r["n"], round(r["D_relative_mean"], 4))
                for r in rows
                if r["annotation"] == 1 and r["q"] == 20
            ],
        )


if __name__ == "__main__":
    if "--pilot" in sys.argv:
        smoke()
    else:
        assert {p.stem for p in (OUT / "tmp_roi").glob("*.npz")} == DEV
        res = []
        with ProcessPoolExecutor(max_workers=8) as pool:
            for j, block in enumerate(pool.map(analyze, sorted(DEV)), 1):
                res.extend(block)
                if j % 20 == 0:
                    print(j, flush=True)
        assert len(res) == 190 * 3 * 7 * 3
        with open(OUT / "features.csv", "w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for row in res for k in row))
            )
            w.writeheader()
            w.writerows(res)
