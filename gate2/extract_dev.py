"""Create the development-only endpoint table from the ordered KiTS archive."""

import csv
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "lock.json").read_text())
data = ROOT.parent / "gate1" / "features.csv"
assert hashlib.sha256(data.read_bytes()).hexdigest() == LOCK["feature_sha256"]
with data.open() as f:
    ids = sorted({r["case_id"] for r in csv.DictReader(f)})
assert (
    len(ids) == 190
    and hashlib.sha256("\n".join(ids).encode()).hexdigest() == LOCK["dev_ids_sha256"]
)
assert ids[-1] == f"case_{298:05d}"


def endpoints(stream):
    # This release is sorted by case_id with identifiers on standalone lines.
    rows = []
    active = False
    last = -1
    for line in stream:
        if b'"case_id"' in line:
            case = re.fullmatch(rb'\s*"case_id": "(case_(\d{5}))",\s*', line)
            assert case
            i = case[1].decode()
            assert last < int(case[2]) <= 298
            last = int(case[2])
            active = i in ids
            if active:
                assert ids[len(rows)] == i
                nec = None
        elif active:
            if b'"tumor_necrosis"' in line:
                v = re.fullmatch(rb'\s*"tumor_necrosis": (true|false),\s*', line)
                assert v and nec is None
                nec = int(v[1] == b"true")
            elif b'"tumor_isup_grade"' in line:
                v = re.fullmatch(rb'\s*"tumor_isup_grade": "([1-4])",\s*', line)
                assert v and nec is not None
                high = int(int(v[1]) >= 3)
                rows.append((i, nec, high, nec | high))
                active = False
                if i == ids[-1]:
                    break
    assert (
        [r[0] for r in rows] == ids
        and sum(r[1] for r in rows) == 42
        and sum(r[2] for r in rows) == 71
    )
    return rows


if __name__ == "__main__":
    archive = Path(os.environ["KITS23_ZIP"])
    with zipfile.ZipFile(archive) as z, z.open("KiTS23/dataset/kits23.json") as stream:
        rows = endpoints(stream)
        print(
            "stop",
            stream.tell(),
            "of",
            z.getinfo("KiTS23/dataset/kits23.json").file_size,
            "bytes at",
            rows[-1][0],
        )
    print("positive A,B,C", *[sum(row[j] for row in rows) for j in range(1, 4)])
    with (ROOT / "dev_endpoints.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "A", "B", "C"])
        w.writerows(rows)
