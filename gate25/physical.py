"""Physical controls on the 190 development subjects only."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate2"))
from extract_dev import data, ids

OUT = Path(__file__).resolve().parent


def n2(ct, mask, s):
    d = ndi.distance_transform_edt(np.pad(mask, 1), sampling=s)[1:-1, 1:-1, 1:-1]
    return (d > 2) & (ct >= 0)


def resample(ct, m, s):
    # Gate 1: centred voxel grid, 10 mm margins on each individual mask.
    bounds = ndi.find_objects(m, max_label=1)[0]
    pad = np.ceil(10 / s).astype(int)
    box = tuple(
        slice(max(a.start - b, 0), min(a.stop + b, n))
        for a, b, n in zip(bounds, pad, m.shape)
    )
    ct = ct[box]
    extent = (np.array(ct.shape) - 1) * s
    shape = np.floor(extent + 1e-8).astype(int) + 1
    kw = dict(
        matrix=np.diag(1 / s),
        offset=(extent - (shape - 1)) / (2 * s),
        output_shape=tuple(shape),
        mode="nearest",
        prefilter=False,
    )
    return ndi.affine_transform(
        ct, order=1, output=np.float64, **kw
    ), ndi.affine_transform(m[box], order=0, output=bool, **kw)


def measure(ct, m, s):
    idx = np.nonzero(m)
    n = idx[0].size
    row = dict(
        n=n, V=n * np.prod(s) / 1000, z_planes=np.count_nonzero(m.any(axis=(1, 2)))
    )
    if n < 2:
        return dict(**row, R=np.nan)
    x = np.column_stack(idx) * s
    dx = x - x.mean(0)
    dist = np.sqrt(np.einsum("ij,ij->i", dx, dx))
    u = ct[idx]
    low = u <= np.percentile(u, 20, method="linear")
    return dict(**row, R=dist[low].mean() / dist.mean())


def nocap(m):
    z = np.flatnonzero(m.any(axis=(1, 2)))
    out = m.copy()
    if z.size:
        out[z[[0, -1]]] = False
    assert (not out.any()) == (len(z) <= 2)
    return out


def compute(i):
    if i not in ids:
        raise PermissionError(i)
    with np.load(OUT / "tmp_roi" / (i + ".npz"), allow_pickle=False) as f:
        ct, masks, s = f["ct"], f["masks"], f["spacing"]
    assert masks.shape == (3, *ct.shape)
    out = []
    for j, m in enumerate(masks, 1):
        native = n2(ct, m, s)
        a, b = resample(ct, m, s)
        ones = np.ones(3)
        for group, img, roi, sp, original in [
            ("N2+", ct, native, s, m),
            ("N2+_nocap", ct, nocap(native), s, m),
            ("I2+", a, n2(a, b, ones), ones, b),
        ]:
            out.append(
                dict(
                    case_id=i,
                    annotation=j,
                    Z_spacing=s[0],
                    group=group,
                    n_grid_raw=original.sum(),
                    native_raw_ml=m.sum() * s.prod() / 1000,
                    **measure(img, roi, sp),
                )
            )
    return out


if __name__ == "__main__":
    pilot = "--pilot" in sys.argv
    cases = ids[:2] if pilot else ids
    test = np.zeros((6, 3, 3), bool)
    test[[1, 4]] = True
    assert not nocap(test).any()
    test[2] = True
    assert nocap(test).sum() == 9
    with ProcessPoolExecutor(max_workers=8 if not pilot else 2) as pool:
        d = pd.DataFrame(row for block in pool.map(compute, cases) for row in block)
    k = ["case_id", "annotation"]
    base = pd.read_csv(data, float_precision="round_trip")
    base = (
        base[(base.group == "N2+") & (base.q == 20) & base.case_id.isin(cases)]
        .set_index(k)
        .sort_index()
    )
    v = d[d.group == "N2+"].set_index(k).sort_index()
    assert v.index.equals(base.index)
    for src, dst in [
        ("R", "R_radial_ratio"),
        ("n", "n"),
        ("V", "V_tumor"),
        ("Z_spacing", "Z_spacing"),
        ("native_raw_ml", "V_original"),
    ]:
        np.testing.assert_allclose(v[src], base[dst], atol=1e-12, rtol=1e-12)
    assert (d.n <= d.n_grid_raw).all()
    d["lost_grid"] = 1 - d.n / d.n_grid_raw
    d["lost_ml_raw"] = 1 - d.V / d.native_raw_ml
    d["lost_ml_vs_n2"] = 1 - d.V / d.set_index(k).index.map(v.V).to_numpy()
    print("baseline matched", len(v))
    print(d.groupby("group")[["n", "V", "z_planes", "R"]].min())
    print(d[d.n < 50].to_string(index=False))
    if not pilot:
        d.to_csv(OUT / "physical.csv", index=False)
