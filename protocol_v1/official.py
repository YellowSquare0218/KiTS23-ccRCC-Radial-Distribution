"""Read only official label 2 for the requested split. No endpoint is used in feature calculations."""

import csv
import hashlib
import json
import os
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagecodecs as ic
import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate2"))
from extract_dev import ids

root = Path(__file__).resolve().parent
archive = Path(os.environ["KITS23_ZIP"])
local = threading.local()


def read(i, name):
    if not hasattr(local, "z"):
        local.z = zipfile.ZipFile(archive)
        local.buf = np.empty(0, "u1")
    d = local.z.read(f"KiTS23/dataset/{i}/" + name + ".nii.gz")
    n = int.from_bytes(d[-4:], "little")
    if local.buf.size < n:
        local.buf = np.empty(n, "u1")
    raw = ic.gzip_decode(d, out=local.buf[:n])
    h = nib.Nifti1Header(raw[:348].tobytes())
    assert h.get_slope_inter() in ((None, None), (1.0, 0.0))
    return np.frombuffer(raw, h.get_data_dtype(), offset=int(h["vox_offset"])).reshape(
        h.get_data_shape(), order="F"
    ), h.get_best_affine()


def compute(i):
    seg, aff = read(i, "segmentation")
    shape = seg.shape
    spacing = np.linalg.norm(aff[:3, :3], axis=0)
    assert np.allclose(abs(aff[:3, :3] / spacing), np.eye(3)[::-1])
    box = find_objects(seg, max_label=2)[1]
    mask = seg[box] == 2
    ct, a = read(i, "imaging")
    assert ct.shape == shape and np.allclose(aff, a, atol=1e-4, rtol=0)
    u = ct[box]
    assert np.isfinite(u[mask]).all()
    dist = distance_transform_edt(np.pad(mask, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    inside = dist > 2
    clean = inside & (u >= 0)
    n = mask.sum()
    assert clean.any() and clean.sum() <= n
    common = dict(
        case_id=i,
        Z_spacing=spacing[0],
        raw_vox=n,
        neg_raw=np.mean(u[mask] < 0),
        below_m20_raw=np.mean(u[mask] < -20),
        eroded_vox=inside.sum(),
        neg_eroded=np.mean(u[inside] < 0),
        kept_vox=clean.sum(),
        retention=clean.sum() / n,
    )
    rows = []
    for group, m, qs in [
        ("N2+", clean, [20] if i in ids else [20, 10, 30]),
        ("N0", mask, [] if i in ids else [20]),
    ]:
        if not qs:
            continue
        idx = np.nonzero(m)
        hu = u[idx].astype(float, copy=False)
        p25, p50, p75 = np.percentile(hu, [25, 50, 75], method="linear")
        x = np.column_stack(idx) * spacing
        dx = x - x.mean(0)
        ss = np.einsum("ij,ij->i", dx, dx)
        rad = np.sqrt(ss)
        for q in qs:
            low = hu <= np.percentile(hu, q, method="linear")
            dl = x[low] - x[low].mean(0)
            rows.append(
                dict(
                    **common,
                    group=group,
                    q=q,
                    V_tumor=len(hu) * spacing.prod() / 1000,
                    HU_median=p50,
                    HU_iqr=p75 - p25,
                    F_lt40=np.mean((hu >= 0) & (hu < 40)),
                    low_fraction=low.mean(),
                    R_radial_ratio=rad[low].mean() / rad.mean(),
                    D_relative_rms=np.sqrt(
                        np.einsum("ij,ij->i", dl, dl).mean() / ss.mean()
                    ),
                )
            )
    return rows


def save(name, rows):
    with (root / name).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pilot":
        for i in ids[:2]:
            print(compute(i))
        sys.exit()
    assert mode in ("dev", "holdout")
    cases = ids
    if mode == "holdout":
        frozen = json.loads((root / "freeze.sha256.json").read_text())
        for name, h in frozen.items():
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == h
        cases = json.loads((root / "models.json").read_text())["holdout_ids"]
        assert len(set(cases)) == 81 and not set(cases) & set(ids)
    assert not (root / (mode + "_official.csv")).exists()
    with ThreadPoolExecutor(2) as pool:
        results = []
        for k, rows in enumerate(pool.map(compute, cases), 1):
            results.extend(rows)
            if k % 20 == 0:
                print(k, flush=True)
    assert len(results) == (190 if mode == "dev" else 324)
    save(mode + "_official.csv", results)
    if mode == "holdout":
        # Validate the official aggregation for the supplementary tumor mask.
        with (root.parent / "kits_qc.csv").open(encoding="utf-8-sig") as f:
            (supplement,) = [r["case_id"] for r in csv.DictReader(f)
                             if "tumor" in r["supplement"] and r["case_id"] in cases]
        assert next(r for r in results if r["case_id"] == supplement)["raw_vox"] == 279665
        with zipfile.ZipFile(archive) as z:
            patients = json.loads(z.read("KiTS23/dataset/kits23.json"))
        labels = [
            dict(
                case_id=r["case_id"],
                necrosis=int(r["tumor_necrosis"]),
                size_cm=float(r["pathologic_size"]),
            )
            for r in patients
            if r["case_id"] in cases
        ]
        assert [r["case_id"] for r in labels] == cases and sum(
            r["necrosis"] for r in labels
        ) == 26
        save("holdout_labels.csv", labels)
    print(mode, "complete", len(results))
