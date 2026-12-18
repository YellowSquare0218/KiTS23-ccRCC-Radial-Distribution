"""Local-only PyRadiomics 3.0.1 extraction. Invoke with dev or holdout."""

import csv
import hashlib
import io
import json
import logging
import sys
import threading
import zipfile
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from pathlib import Path

import imagecodecs as ic
import nibabel as nib
import numpy as np
import radiomics
import SimpleITK as sitk
from radiomics import featureextractor
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate25"))
from physical import n2
from prepare import archive, crop, ids

OUT = Path(__file__).resolve().parent
CLASSES = ["firstorder", "shape", "glcm", "glrlm", "glszm", "ngtdm", "gldm"]
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
logging.getLogger("radiomics").setLevel(logging.ERROR)
assert radiomics.__version__.lstrip("v") == "3.0.1"
ext = featureextractor.RadiomicsFeatureExtractor(
    binWidth=25,
    additionalInfo=False,
    distances=[1],
    normalize=False,
    force2D=False,
    resampledPixelSpacing=None,
    voxelArrayShift=0,
    weightingNorm=None,
    symmetricalGLCM=True,
    gldm_a=0,
)
ext.disableAllFeatures()
for cls in CLASSES:
    ext.enableFeatureClassByName(cls)
assert ext.enabledImagetypes == {"Original": {}}
local = threading.local()


def get_holdout(i):
    assert i not in ids
    if not hasattr(local, "z"):
        local.z = zipfile.ZipFile(archive)
        local.buf = np.empty(0, "u1")

    def read(name):
        d = local.z.read(f"KiTS23/dataset/{i}/{name}.nii.gz")
        n = int.from_bytes(d[-4:], "little")
        if n > local.buf.size:
            local.buf = np.empty(n, "u1")
        raw = ic.gzip_decode(d, out=local.buf[:n])
        h = nib.Nifti1Header(raw[:348].tobytes())
        assert h.get_slope_inter() in [(1.0, 0.0), (None, None)]
        arr = np.frombuffer(
            raw, dtype=h.get_data_dtype(), offset=int(h["vox_offset"])
        ).reshape(h.get_data_shape(), order="F")
        return arr, h.get_best_affine()

    seg, aff = read("segmentation")
    shape = seg.shape
    s = np.linalg.norm(aff[:3, :3], axis=0)
    assert np.allclose(abs(aff[:3, :3] / s), np.eye(3)[::-1])
    box = ndi.find_objects(seg, max_label=2)[1]
    m = seg[box] == 2
    ct, a = read("imaging")
    assert ct.shape == shape and np.allclose(aff, a, atol=1e-4, rtol=0)
    stream = io.BytesIO()
    np.savez(stream, ct=ct[box], masks=m[None, ...], spacing=s)
    return i, stream.getvalue()


def extract(item, expected, only=None):
    i, payload = item
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        ct, masks, s = f["ct"], f["masks"], f["spacing"]
    assert masks.shape == (len(expected), *ct.shape)
    out = []
    for j, m in enumerate(masks):
        if only is not None and j != only:
            continue
        mask = n2(ct, m, s)
        n, vol, median, iqr, frac, rad, z = expected[j]
        assert (
            mask.sum() == n
            and abs(n * s.prod() / 1000 - vol) < 1e-8
            and np.isclose(z, s[0])
        )
        u = ct[mask]
        assert np.isfinite(u).all() and np.isclose(((u >= 0) & (u < 40)).mean(), frac)
        coords = np.argwhere(mask) * s
        r = np.linalg.norm(coords - coords.mean(0), axis=1)
        assert np.isclose(
            r[u <= np.percentile(u, 20)].mean() / r.mean(), rad, rtol=1e-10, atol=1e-12
        )
        # Native Z,Y,X voxels. Only add a one-voxel margin for the feature extractor.
        bounds = ndi.find_objects(mask, max_label=1)[0]
        box = tuple(
            slice(max(0, b.start - 1), min(b.stop + 1, length))
            for b, length in zip(bounds, ct.shape)
        )

        def sitk_img(a):
            image = sitk.GetImageFromArray(np.ascontiguousarray(a))
            image.SetSpacing(tuple(s[::-1]))
            image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0))
            return image

        image = sitk_img(ct[box].astype(np.float64, copy=False))
        roi = sitk_img(mask[box].astype("uint8"))
        values = {k: float(v) for k, v in ext.execute(image, roi, label=1).items()}
        assert len(values) == 107 and all(k.startswith("original_") for k in values)
        assert np.isfinite(list(values.values())).all(), (i, j)
        assert np.isclose(values["original_shape_VoxelVolume"], vol * 1000, rtol=1e-9)
        assert abs(values["original_firstorder_Median"] - median) < 1e-8
        assert abs(values["original_firstorder_InterquartileRange"] - iqr) < 1e-8
        out.append(
            dict(
                case_id=i,
                annotation=j + 1 if i in ids else "official",
                Z_spacing=z,
                n_vox=int(n),
                **values,
            )
        )
    return out


def reference(mode):
    dev = mode == "dev"
    path = OUT.parent / (
        "gate1/features.csv" if dev else "protocol_v1/holdout_official.csv"
    )
    bycase = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["group"] == "N2+" and r["q"] == "20":
                rows = bycase.setdefault(r["case_id"], [])
                if dev:
                    assert int(r["annotation"]) == len(rows) + 1
                rows.append(
                    [
                        float(r[k])
                        for k in (
                            "n" if dev else "kept_vox",
                            "V_tumor",
                            "HU_median",
                            "HU_iqr",
                            "F_lt40",
                            "R_radial_ratio",
                            "Z_spacing",
                        )
                    ]
                )
    if dev:
        assert sorted(bycase) == ids and all(len(v) == 3 for v in bycase.values())
    else:
        assert (
            len(bycase) == 81
            and not set(bycase) & set(ids)
            and all(len(v) == 1 for v in bycase.values())
        )
    return bycase


def main(mode):
    assert mode in ["dev", "holdout"]
    if mode == "holdout":
        for name, h in json.loads((OUT / "frozen.sha256.json").read_text()).items():
            assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == h
    else:
        settings = dict(
            version=radiomics.__version__,
            simpleitk=sitk.Version_VersionString(),
            numpy=np.__version__,
            settings=ext.settings,
            images=ext.enabledImagetypes,
            classes=ext.enabledFeatures,
            mask="native 3D EDT >2 mm, then HU >=0; voxel grid ZYX mapped to SITK XYZ; no resampling or filters",
        )
        (OUT / "radiomics.json").write_text(json.dumps(settings, indent=2))
    target = OUT / (mode + "_features.csv")
    assert not target.exists()
    refs = reference(mode)
    reader = crop if mode == "dev" else get_holdout
    done = {}
    temp = OUT / (mode + "_work")
    temp.mkdir(exist_ok=True)
    for p in temp.glob("case_*.json"):
        assert p.stem in refs
        done[p.stem] = json.loads(p.read_text())

    def accept(rows):
        i = rows[0]["case_id"]
        assert i not in done and len(rows) == len(refs[i])
        done[i] = rows
        (temp / (i + ".json")).write_text(json.dumps(rows))
        if len(done) % 10 == 0 or len(done) == 1:
            print("checked", len(done), i, flush=True)

    todo = [i for i in sorted(refs) if i not in done]
    if mode == "dev" and todo and not done:
        i = todo.pop(0)
        accept(extract(reader(i), refs[i]))
        print("pilot", i, len(done[i]), len(done[i][0]) - 4, flush=True)

    # Keep large independent shape extractions concurrent. Only scheduling changes.
    def largest(i):
        return max(row[0] for row in refs[i])

    todo.sort(key=largest, reverse=True)
    workers = 8 if mode == "dev" else 3
    pending = set()
    partial = {}

    def collect():
        ready, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in ready:
            pending.remove(future)
            rows = future.result()
            i = rows[0]["case_id"]
            if len(rows) < len(refs[i]):
                partial.setdefault(i, []).extend(rows)
                print("large", i, rows[0]["annotation"], flush=True)
                if len(partial[i]) < len(refs[i]):
                    continue
                rows = sorted(partial.pop(i), key=lambda row: row["annotation"])
                assert [r["annotation"] for r in rows] == [1, 2, 3]
            accept(rows)

    with ThreadPoolExecutor(2) as inp, ProcessPoolExecutor(workers) as pool:
        for item in inp.map(reader, todo):
            i = item[0]
            jobs = range(3) if mode == "dev" and largest(i) > 1000000 else [None]
            for j in jobs:
                pending.add(pool.submit(extract, item, refs[i], j))
            if len(pending) >= workers + 2:
                collect()
        while pending:
            collect()
    assert set(refs) == set(done)
    with target.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(done[sorted(refs)[0]][0]))
        w.writeheader()
        for i in sorted(refs):
            w.writerows(done[i])
    assert len(target.read_text().splitlines()) == 1 + sum(map(len, refs.values()))
    for i in done:
        (temp / (i + ".json")).unlink()
    temp.rmdir()
    print(mode, len(done), "complete")


if __name__ == "__main__":
    main(sys.argv[1])
