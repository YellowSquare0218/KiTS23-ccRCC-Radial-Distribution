import concurrent.futures as cf
import csv
import json
import os
import pathlib
import re
import threading
import zipfile
from collections import Counter, defaultdict, deque

import imagecodecs as ic
import nibabel as nib
import numpy as np

kp = pathlib.Path(os.environ["KITS23_ZIP"])
z = zipfile.ZipFile(kp)
a = json.loads(z.read("KiTS23/dataset/kits23.json"))
files = defaultdict(list)
for n in z.namelist():
    if "/case_" in n:
        files[n.split("/")[2]].append(n)


def attr(i):
    annotations = [
        re.search(r"/tumor_instance-(\d+)_annotation-(\d+)\.nii\.gz$", n)
        for n in files[i]
    ]
    matches = [m.groups() for m in annotations if m]
    return len({inst for inst, ann in matches}), len(matches)


b = [
    r
    for r in a
    if r["tumor_histologic_subtype"] == "clear_cell_rcc" and attr(r["case_id"])[0] == 1
]


b = [
    r
    for r in b
    if r["surgical_procedure"] in ("partial_nephrectomy", "radical_nephrectomy")
]
ids = {r["case_id"]: attr(r["case_id"])[1] for r in b}
assert Counter(ids.values()) == {3: 190, 1: 81}
local = threading.local()


def check(n, d):
    sz = int.from_bytes(d[-4:], "little")
    if sz > getattr(local, "cap", 0):
        local.buf = np.empty(sz, "u1")
        local.cap = sz
    raw = ic.gzip_decode(d, out=local.buf[:sz])
    h = nib.Nifti1Header(raw[:348].tobytes())
    arr = np.frombuffer(raw, dtype=h.get_data_dtype(), offset=int(h["vox_offset"]))
    assert arr.size == np.prod(h.get_data_shape())
    aff = h.get_best_affine()
    sp = np.linalg.norm(aff[:3, :3], axis=0)
    orient = aff[:3, :3] / sp
    tilt = np.degrees(np.arccos(np.minimum(1, np.max(abs(orient), axis=0)))).max()
    axes = np.argmax(abs(orient), axis=0)
    axis = sp[np.argsort(axes)]
    name = n.split("/")[-1]
    fields = dict(
        shape="x".join(map(str, h.get_data_shape())),
        orientation="".join(nib.aff2axcodes(aff)),
        x=axis[0],
        y=axis[1],
        z=axis[2],
        tilt=tilt,
        unit=h.get_xyzt_units()[0],
        dtype=arr.dtype.name,
    )
    s, t = h.get_slope_inter() if h.get_slope_inter()[0] is not None else (1.0, 0.0)
    extra = []
    if name == "imaging.nii.gz":
        fields.update(low=float(arr.min()) * s + t, high=float(arr.max()) * s + t)
        if not np.isfinite([fields["low"], fields["high"]]).all():
            extra.append("nonfinite")
    else:
        assert (s, t) == (1.0, 0.0)
        if name == "segmentation.nii.gz":
            for i, k in enumerate(("kidney", "tumor", "cyst"), 1):
                fields[k] = np.count_nonzero(arr == i)
            if arr.max() > 3 or arr.min() < 0 or arr.dtype.kind not in "iu":
                extra.append("label")
        elif not name.startswith(".suppl."):
            fields["ones"] = 0
            for j in range(0, arr.size, 524288):
                u = arr[j : j + 524288]
                yes = np.count_nonzero(u == 1)
                fields["ones"] += yes
                if yes + np.count_nonzero(u == 0) != u.size:
                    extra.append("binary")
            if not fields["ones"]:
                extra.append("empty")
    return fields, aff, sorted(set(extra))


# Verify the local reference using KiTS23/kits23/annotation/import.py voting rules.
def verify_masks(i):
    root = "KiTS23/dataset/" + i + "/"
    names = {
        n.removeprefix(root + "instances/") for n in files[i] if "/instances/" in n
    }

    def read(n):
        d = z.read(root + n)
        sz = int.from_bytes(d[-4:], "little")
        if sz > getattr(local, "cap", 0):
            local.buf = np.empty(sz, "u1")
            local.cap = sz
        raw = ic.gzip_decode(d, out=local.buf[:sz])
        h = nib.Nifti1Header(raw[:348].tobytes())
        return np.frombuffer(raw, dtype=h.get_data_dtype(), offset=int(h["vox_offset"]))

    ref = read("segmentation.nii.gz").copy()
    merged = np.zeros_like(ref)
    votes = np.empty_like(ref)
    for part, label in [("kidney", 1), ("cyst", 3), ("tumor", 2)]:
        objs = defaultdict(list)
        for name in sorted(names):
            if name.startswith(part + "_"):
                objs[name.split("_annotation-")[0]].append(name)
        for ann in objs.values():
            votes.fill(0)
            for name in ann:
                votes += read("instances/" + name).astype("u1")
            if ".suppl." + ann[0] in names:
                votes[read("instances/.suppl." + ann[0]) == 2] = 1
                import gzip

                from scipy.ndimage import binary_propagation

                with gzip.GzipFile(fileobj=z.open(root + "segmentation.nii.gz")) as f:
                    shape = nib.Nifti1Header(f.read(348)).get_data_shape()
                for sl in votes.reshape(shape, order="F"):
                    if sl.any() and sl[0, 0] == 0:
                        seed = np.zeros_like(sl)
                        seed[0, 0] = 1
                        sl[:] = ~binary_propagation(seed, mask=sl == 0)
            merged[votes > len(ann) // 2] = label
    return i, np.count_nonzero(merged != ref)


def verify_all():
    with cf.ThreadPoolExecutor(3) as ex:
        return dict(ex.map(verify_masks, ids))


def run():
    data = defaultdict(dict)
    pending = deque()

    def finish():
        n, f = pending.popleft()
        data[n.split("/")[2]][n.split("/")[-1]] = f.result()

    with cf.ThreadPoolExecutor(3) as ex:
        for idx, n in enumerate(z.namelist()):
            if (
                "/case_" not in n
                or n.split("/")[2] not in ids
                or not n.endswith(".nii.gz")
            ):
                continue
            if len(pending) >= 5:
                finish()
            pending.append((n, ex.submit(check, n, z.read(n))))
            if idx % 100 == 0:
                print(idx, flush=True)
        while pending:
            finish()
    mismatches = verify_all()
    rows = []
    for i, m in ids.items():
        ds = data[i]
        ct, aff, _ = ds["imaging.nii.gz"]
        seg = ds["segmentation.nii.gz"][0]
        issues = []
        sets = defaultdict(set)
        for name, (q, af, err) in ds.items():
            if q["shape"] != ct["shape"] or not np.allclose(aff, af, rtol=0, atol=1e-4):
                issues.append(name + " grid")
            issues.extend(name + " " + e for e in err)
            if "_instance-" in name and not name.startswith("."):
                obj, ann = name.split("_annotation-")
                sets[obj].add(int(ann[0]))
        if len(ds) != len([n for n in files[i] if n.endswith(".nii.gz")]):
            issues.append("duplicate")
        for obj, anns in sets.items():
            if anns != set(range(1, m + 1)):
                issues.append(obj + " annotation " + str(anns))
        nums = {
            k: sum(o.startswith(k) for o in sets) for k in ["kidney", "tumor", "cyst"]
        }
        for k, v in nums.items():
            if bool(v) != bool(seg[k]) or (k != "cyst" and not v):
                issues.append(k + " presence")
        rows.append(
            dict(
                case_id=i,
                annotations=m,
                **ct,
                **{k + "_vox": seg[k] for k in nums},
                **{k + "_instances": v for k, v in nums.items()},
                files=len(ds),
                tumor_annotation_vox="|".join(
                    str(q["ones"])
                    for n, (q, af, err) in ds.items()
                    if n.startswith("tumor_")
                ),
                supplement="|".join(n for n in ds if n.startswith(".")),
                mismatched_vox=mismatches[i],
                issues="; ".join(issues),
            )
        )
    with open("kits_qc.csv", "w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run()
