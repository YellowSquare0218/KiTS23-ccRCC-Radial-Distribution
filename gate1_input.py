import csv
import io
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import imagecodecs as ic
import nibabel as nib
import numpy as np

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "gate1"


def roster():
    with open(BASE / "kits_qc.csv", encoding="utf-8-sig") as f:
        rows = [(r["case_id"], int(r["annotations"])) for r in csv.DictReader(f)]
    assert len(dict(rows)) == 271 and Counter(n for i, n in rows) == {3: 190, 1: 81}
    assert all(re.fullmatch("case_[0-9]{5}", i) for i, n in rows)
    return dict(rows)


IDS = roster()
DEV = {i for i, n in IDS.items() if n == 3}


def source():
    return Path(os.environ["KITS23_ZIP"])


def folder(i):
    return "KiTS23/dataset/" + i + "/"


def tumor_files(i):
    assert i in DEV
    return [
        folder(i) + f"instances/tumor_instance-1_annotation-{j}.nii.gz"
        for j in (1, 2, 3)
    ]


def precheck(z):
    entries = Counter(z.namelist())
    sup = []
    for i in sorted(DEV):
        pref = folder(i) + "instances/"
        sup.extend(
            n for n in entries if n.startswith(pref + ".suppl.") and "tumor" in n
        )
        actual = [
            n
            for n in entries
            if n.startswith(pref + "tumor_") and n.endswith(".nii.gz")
        ]
        assert sorted(actual) == tumor_files(i) and all(entries[n] == 1 for n in actual)
    print(len(DEV), len(DEV) * 3, "supplement", sup, flush=True)
    if sup:
        raise ValueError("Unexpected supplement. Review before running.")


buf = np.empty(0, "u1")


def load_volume(z, i, name):
    global buf
    file = folder(i) + name
    if i not in DEV or (
        name not in ("imaging.nii.gz", "segmentation.nii.gz")
        and file not in tumor_files(i)
    ):
        raise PermissionError(file)
    stream = z.read(file)
    size = int.from_bytes(stream[-4:], "little")
    if buf.size < size:
        buf = np.empty(size, dtype="u1")
    raw = ic.gzip_decode(stream, out=buf[:size])
    h = nib.Nifti1Header(raw[:348].tobytes())
    assert h.get_slope_inter() in ((None, None), (1.0, 0.0))
    arr = np.frombuffer(
        raw, dtype=h.get_data_dtype(), offset=int(h["vox_offset"])
    ).reshape(h.get_data_shape(), order="F")
    return arr, h.get_best_affine()


def get_masks(z, i, shape, aff):
    assert i in DEV
    inds = []
    for file in tumor_files(i):
        mask, a = load_volume(z, i, file.removeprefix(folder(i)))
        assert mask.shape == shape and np.allclose(aff, a, atol=1e-4, rtol=0)
        idx = np.nonzero(mask.ravel(order="F"))[0]
        assert idx.size > 0 and np.all(mask.ravel(order="F")[idx] == 1)
        inds.append(np.array(np.unravel_index(idx, shape, order="F")))
    spacing = np.linalg.norm(aff[:3, :3], axis=0)
    assert np.allclose(abs(aff[:3, :3] / spacing), np.eye(3)[::-1])
    margin = np.ceil(10 / spacing).astype(int)
    lo = np.maximum(0, np.min([x.min(axis=1) for x in inds], axis=0) - margin)
    hi = np.minimum(shape, np.max([x.max(axis=1) for x in inds], axis=0) + margin + 1)
    masks = np.zeros((3, *tuple(hi - lo)), bool)
    for j, x in enumerate(inds):
        masks[j][tuple(x - lo[:, None])] = True
        assert masks[j].sum() == x.shape[1]
    return masks, tuple(slice(left, right) for left, right in zip(lo, hi)), spacing


def process(z, i):
    seg, aff = load_volume(z, i, "segmentation.nii.gz")
    shape = seg.shape
    masks, box, spacing = get_masks(z, i, shape, aff)
    ct, a = load_volume(z, i, "imaging.nii.gz")
    assert shape == ct.shape and np.allclose(a, aff, rtol=0, atol=1e-4)
    payload = io.BytesIO()
    crop = np.ascontiguousarray(ct[box])
    if (
        crop.min() >= -32768
        and crop.max() <= 32767
        and np.array_equal(crop, crop.astype("i2"))
    ):
        crop = crop.astype("i2")
    np.savez(payload, ct=crop, masks=masks, spacing=spacing)
    return payload.getvalue()


def main():
    OUT.mkdir(exist_ok=True)
    pilot = "--pilot" in sys.argv
    with zipfile.ZipFile(source()) as z:
        precheck(z)
        if pilot:
            for i in sorted(DEV)[:2]:
                d = process(z, i)
                print(i, len(d))
                with np.load(io.BytesIO(d)) as data:
                    print(
                        data["ct"].shape,
                        data["ct"].dtype,
                        data["masks"].sum(axis=(1, 2, 3)),
                        data["spacing"],
                    )
            return
        crops = OUT / "tmp_roi"
        crops.mkdir()
        ordered = sorted(DEV, key=lambda i: z.getinfo(folder(i) + "imaging.nii.gz").header_offset)
        for n, i in enumerate(ordered, 1):
            (crops / (i + ".npz")).write_bytes(process(z, i))
            if n % 10 == 0:
                print(n, flush=True)
        print("dev crops", len(DEV))


if __name__ == "__main__":
    main()
