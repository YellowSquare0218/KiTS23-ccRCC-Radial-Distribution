"""Run the KiTS23 analysis in a new, separate work directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


SOURCE = Path(__file__).resolve().parent
CONFIGS = ("gate2/lock.json", "protocol_v1/protocol.json", "benchmark_m3/design.json")
STAGES = ("gate2", "gate25", "protocol_v1", "benchmark_m3")


def check_source():
    files = [SOURCE / name for name in CONFIGS]
    for path in files:
        json.loads(path.read_text(encoding="utf-8"))
    for folder in (SOURCE, *(SOURCE / name for name in STAGES)):
        for path in sorted(folder.glob("*.py")):
            compile(path.read_bytes(), str(path), "exec")
            files.append(path)
    if len(files) != 18:
        raise ValueError("Expected 15 Python files and three analysis configurations.")
    return files


def check_archive(path):
    with zipfile.ZipFile(path) as archive:
        archive.getinfo("KiTS23/dataset/kits23.json")
        names = archive.namelist()
        for ending in ("/imaging.nii.gz", "/segmentation.nii.gz",
                       "/instances/tumor_instance-1_annotation-3.nii.gz"):
            if not any(n.startswith("KiTS23/dataset/case_") and n.endswith(ending) for n in names):
                raise ValueError("Missing archive entries for " + ending)


def snapshot(root, paths, dest):
    hashes = {f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted(paths) if f.is_file()}
    with dest.open("x", encoding="utf-8") as f:
        json.dump(hashes, f, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help="KiTS23 ZIP with the original dataset hierarchy")
    p.add_argument("--work", type=Path, help="New work directory outside the source tree")
    p.add_argument("--radiomics-python", type=Path, help="Python executable for PyRadiomics extraction")
    p.add_argument("--check", action="store_true", help="Check sources and optional ZIP layout only")
    args = p.parse_args()
    files = check_source()
    if args.archive:
        check_archive(args.archive)
    if args.check:
        print("Source syntax and JSON OK." + (" ZIP layout OK." if args.archive else ""))
        return
    if not args.archive or not args.work:
        p.error("Provide --archive and --work, or use --check.")
    work = args.work.resolve()
    if work.exists() or work == SOURCE or SOURCE in work.parents:
        p.error("--work must be a new directory outside the source tree.")
    rad = args.radiomics_python.resolve() if args.radiomics_python else Path(sys.executable)
    if not rad.is_file():
        p.error("Cannot find the PyRadiomics interpreter.")
    env = dict(os.environ, KITS23_ZIP=str(args.archive.resolve()), PYTHONUTF8="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    for python, imports in [
        (sys.executable, "numpy, pandas, scipy, sklearn, statsmodels.api, nibabel, imagecodecs"),
        (rad, "radiomics, SimpleITK, numpy, pandas, scipy, nibabel, imagecodecs"),
    ]:
        subprocess.run([str(python), "-B", "-c", "import " + imports], env=env, check=True)
    work.mkdir(parents=True)
    for f in files:
        dest = work / f.relative_to(SOURCE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)

    def run(script, *args, python=sys.executable):
        print("Running", script, *args, flush=True)
        subprocess.run([str(python), "-B", script, *args], cwd=work, env=env, check=True)

    run("kits_qc.py")
    run("gate1_input.py")
    run("gate1_features.py")
    run("gate2/extract_dev.py")
    run("gate2/analyze.py")
    run("gate25/prepare.py")
    run("gate25/diagnose.py", "--native")
    run("gate25/physical.py")
    run("gate25/diagnose.py")
    run("protocol_v1/official.py", "dev")
    run("protocol_v1/freeze.py")
    run("protocol_v1/official.py", "holdout")
    run("protocol_v1/validate.py")
    protocol = work / "protocol_v1"
    snapshot(protocol, protocol.iterdir(), work / "benchmark_m3/protocol_v1_before.json")
    run("benchmark_m3/extract.py", "dev", python=rad)
    run("benchmark_m3/train.py")
    run("benchmark_m3/extract.py", "holdout", python=rad)
    run("benchmark_m3/evaluate.py")
    print("Completed in", work)


if __name__ == "__main__":
    main()
