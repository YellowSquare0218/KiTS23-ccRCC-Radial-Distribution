"""Prepare development crops and pathologic sizes in the local work directory."""

import csv
import io
import os
import re
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagecodecs as ic
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate2"))
from extract_dev import ids

HERE = Path(__file__).resolve().parent


archive = Path(os.environ["KITS23_ZIP"])
local = threading.local()


def sizes():
    data = {}
    with zipfile.ZipFile(archive) as z, z.open("KiTS23/dataset/kits23.json") as stream:
        active = False
        for line in stream:
            if b'"case_id"' in line:
                i = re.fullmatch(rb'\s*"case_id": "(case_\d{5})",\s*', line)[1].decode()
                assert i <= ids[-1]
                active = i in ids
            if active and b'"pathologic_size"' in line:
                data[i] = float(line.split(b":")[1].strip().rstrip(b","))
                active = False
                if i == ids[-1]:
                    break
    assert list(data) == ids and min(data.values()) > 0
    with (HERE / "size.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "size_cm"])
        w.writerows(data.items())
    print("size <=4", sum(x <= 4 for x in data.values()), flush=True)


def read(i, name):
    assert i in ids
    if not hasattr(local, "z"):
        local.z = zipfile.ZipFile(archive)
        local.buf = np.empty(0, "u1")
    d = local.z.read(f"KiTS23/dataset/{i}/" + name)
    n = int.from_bytes(d[-4:], "little")
    if local.buf.size < n:
        local.buf = np.empty(n, "u1")
    data = ic.gzip_decode(d, out=local.buf[:n])
    h = nib.Nifti1Header(data[:348].tobytes())
    assert h.get_slope_inter() in ((None, None), (1.0, 0.0))
    return np.frombuffer(data, h.get_data_dtype(), offset=int(h["vox_offset"])).reshape(
        h.get_data_shape(), order="F"
    ), h.get_best_affine()


def crop(i):
    points = []
    for j in (1, 2, 3):
        mask, a = read(i, f"instances/tumor_instance-1_annotation-{j}.nii.gz")
        if j == 1:
            shape, aff = mask.shape, a
        assert mask.shape == shape and np.allclose(a, aff, atol=1e-4, rtol=0)
        idx = np.flatnonzero(mask.ravel(order="F"))
        points.append(np.array(np.unravel_index(idx, shape, order="F")))
    s = np.linalg.norm(aff[:3, :3], axis=0)
    assert np.allclose(abs(aff[:3, :3] / s), np.eye(3)[::-1])
    pad = np.ceil(10 / s).astype(int)
    lo = np.maximum(0, np.min([p.min(1) for p in points], 0) - pad)
    hi = np.minimum(shape, np.max([p.max(1) for p in points], 0) + pad + 1)
    masks = np.zeros((3, *(hi - lo)), bool)
    for j, p in enumerate(points):
        masks[j][tuple(p - lo[:, None])] = True
    ct, a = read(i, "imaging.nii.gz")
    assert ct.shape == shape and np.allclose(a, aff, atol=1e-4, rtol=0)
    u = np.ascontiguousarray(ct[tuple(slice(lft, rgt) for lft, rgt in zip(lo, hi))])
    if u.min() >= -32768 and u.max() <= 32767 and np.array_equal(u, u.astype("i2")):
        u = u.astype("i2")
    buf = io.BytesIO()
    np.savez(buf, ct=u, masks=masks, spacing=s)
    return i, buf.getvalue()


if __name__ == "__main__":
    if "--pilot" in sys.argv:
        sizes()
        for i in ids[:2]:
            with np.load(io.BytesIO(crop(i)[1])) as data:
                print(
                    i, data["ct"].shape, data["spacing"], data["masks"].sum((1, 2, 3))
                )
    else:
        sizes()
        crops = HERE / "tmp_roi"
        crops.mkdir()
        with ThreadPoolExecutor(2) as pool:
            for k, (i, data) in enumerate(pool.map(crop, ids), 1):
                (crops / (i + ".npz")).write_bytes(data)
                if k % 20 == 0:
                    print(k, flush=True)
