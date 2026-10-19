"""Run the water benchmark from start to finish and record the results.

Prepares the models and structures from deepmd-kit's water example (prepare.py), times
DeepMDMolly on 1 thread and on one per core (bench.jl) and deepmd-kit with several thread
settings (bench_deepmd.py), and writes to results/<date>-<commit>/:

    results.csv      one row per code, thread setting, model and structure
    tables.md        the tables for README.md, made from results.csv (report.py)
    environment.txt  the machine, the versions used, deepmd-kit's commit, and checksums
    Manifest.toml    the Julia packages used
    code.diff        uncommitted changes to DeepMDMolly's code, if any

Run with a Python that has deepmd-kit 3.2.0 and its TensorFlow backend:
    python run.py [--cores N] [--julia CMD] [--workdir DIR]
About 25 minutes on a 6-core laptop, 5 of them to prepare the models.

deepmd-kit's cases that need more memory than is free can be taken from an earlier run
with the same models and versions instead of timed:
    python run.py --reuse results/<run>/results.csv --reuse-case water_se_e2_a:12288
"""

import argparse
import csv
import datetime
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile

from prepare import prepare
from report import report

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CODE = ("src", "ext", "Project.toml")   # what bench.jl's version refers to
THREAD_VARS = ("OMP_NUM_THREADS", "DP_INTRA_OP_PARALLELISM_THREADS", "DP_INTER_OP_PARALLELISM_THREADS")
COLUMNS = ["date", "cpu", "code", "version", "runtime", "threads", "settings", "model", "atoms", "median_ms",
           "fastest_ms", "gc_percent", "cores_busy", "max_abs_dE_eV", "max_abs_dF_eV_per_A", "max_abs_dW_eV"]
PACKAGES = ("python", "deepmd-kit", "libdeepmd", "tensorflow", "tensorflow-base", "tensorflow-cpu",
            "libtensorflow_cc", "numpy", "h5py")


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, check=True).stdout


def code_version():
    """The commit of DeepMDMolly's code, marked dirty if the code differs from it (as in bench.jl)."""
    commit = git("rev-parse", "--short", "HEAD").strip()
    return commit + "-dirty" if git("status", "--porcelain", "--", *CODE) else commit


def physical_cores():
    try:
        out = subprocess.run(["lscpu", "-p=core,socket"], capture_output=True, text=True, check=True).stdout
        return len({line for line in out.splitlines() if not line.startswith("#")})
    except (OSError, subprocess.CalledProcessError):
        return os.cpu_count()


def cpu():
    model = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            model = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return f"{model} ({physical_cores()} cores, {os.cpu_count()} hardware threads)"


def python_packages():
    meta = [json.load(open(p)) for p in glob.glob(os.path.join(sys.prefix, "conda-meta", "*.json"))]
    if meta:
        return [f"{d['name']} {d['version']} ({d['build']}, {d['channel']})"
                for d in sorted(meta, key=lambda d: d["name"]) if d["name"] in PACKAGES]
    from importlib import metadata
    found = []
    for name in PACKAGES[1:]:
        try:
            found.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    return found


def checksums(work):
    """sha256 of what defines the benchmark: each model's graph, serialized deterministically
    (the files' bytes differ between identical graphs), and the structures' coordinates, cells
    and types (deepmd-kit's reference virials vary in the last digits between runs)."""
    import h5py
    import tensorflow as tf
    lines = []
    for name in ("water_se_e2_a.pb", "water_se_e2_a_compressed.pb"):
        graph = tf.compat.v1.GraphDef()
        with open(os.path.join(work, name), "rb") as f:
            graph.ParseFromString(f.read())
        lines.append(f"  {hashlib.sha256(graph.SerializeToString(deterministic=True)).hexdigest()}  {name}")
    structures = hashlib.sha256()
    with h5py.File(os.path.join(work, "structures.h5")) as f:
        for group in sorted(f):
            for key in ("coord", "cell", "atype"):
                structures.update(f[group][key][()].tobytes())
    return lines + [f"  {structures.hexdigest()}  structures.h5 (coordinates, cells and types)"]


def reused_rows(path, cases, settings):
    """deepmd-kit's rows for `cases` (model:atoms) in an earlier results.csv, one per thread setting."""
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["code"] == "deepmd-kit" and f"{r['model']}:{r['atoms']}" in cases]
    for case in cases:
        found = sorted(r["settings"] for r in rows if f"{r['model']}:{r['atoms']}" == case)
        if found != sorted(settings):
            sys.exit(f"{path} has deepmd-kit's {case} for {found}, not for {sorted(settings)}")
    return rows


def record_environment(out, work, julia, version, machine, reused=""):
    info = subprocess.run([julia, f"--project={REPO}", "-e",
                           "using InteractiveUtils; versioninfo(); println(Base.active_manifest())"],
                          capture_output=True, text=True, check=True).stdout.rstrip().splitlines()
    shutil.copy(info[-1], os.path.join(out, "Manifest.toml"))
    try:
        with open(os.path.join(work, "upstream.txt")) as f:
            upstream = f.read().strip()
    except OSError:
        upstream = "unknown (fetched before prepare.py recorded it)"
    dirty = version.endswith("-dirty")
    lines = [f"Run {datetime.datetime.now():%Y-%m-%d %H:%M}: python {' '.join(sys.argv)}",
             f"Machine: {machine}, {platform.platform()}",
             f"DeepMDMolly: {git('rev-parse', 'HEAD').strip()}"
             + (", with the changes in code.diff and these files changed:" if dirty else ""),
             *(["  " + line for line in git("status", "--short", "--", *CODE).splitlines()] if dirty else []),
             f"deepmd-kit source: {upstream}",
             *([reused] if reused else []),
             "", "Models and structures (sha256, see checksums in run.py):", *checksums(work),
             "", f"Python {platform.python_version()}:", *("  " + p for p in python_packages()),
             "", *info[:-1]]
    with open(os.path.join(out, "environment.txt"), "w") as f:
        f.write("\n".join(lines).replace(os.path.expanduser("~"), "~") + "\n")
    diff = os.path.join(out, "code.diff")
    if dirty:
        with open(diff, "w") as f:
            f.write(git("diff", "HEAD", "--", *CODE))
    elif os.path.exists(diff):
        os.remove(diff)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workdir", default=os.path.join(HERE, "work"), help="for the models and structures")
    parser.add_argument("--source", help="an existing deepmd-kit checkout at the tag in prepare.py")
    parser.add_argument("--cores", type=int, default=physical_cores(),
                        help="threads for the multithreaded runs (default: the number of cores)")
    parser.add_argument("--julia", default="julia", help="the Julia command (default: julia)")
    parser.add_argument("--out", help="the results directory (default: results/<date>-<commit>)")
    parser.add_argument("--reuse", metavar="CSV", help="an earlier results.csv to take the --reuse-case rows from")
    parser.add_argument("--reuse-case", action="append", default=[], metavar="MODEL:ATOMS",
                        help="a deepmd-kit case to take from --reuse instead of timing it, e.g. water_se_e2_a:12288")
    args = parser.parse_args()
    if bool(args.reuse) != bool(args.reuse_case):
        parser.error("--reuse and --reuse-case go together")
    work, n = os.path.abspath(args.workdir), args.cores
    date, version, machine = datetime.date.today().isoformat(), code_version(), cpu()
    out = os.path.abspath(args.out or os.path.join(HERE, "results", f"{date}-{version}"))

    deepmd = [sys.executable, os.path.join(HERE, "bench_deepmd.py"), *(a for c in args.reuse_case for a in ("--skip", c))]
    deepmd_settings = [dict(zip(THREAD_VARS, (omp, intra, 1))) for omp, intra in [(1, 1)] + ([(1, n), (n, n)] if n > 1 else [])]
    deepmd_settings.append({})   # deepmd-kit's defaults
    label = lambda s: " ".join(f"{k}={v}" for k, v in s.items()) or "defaults"   # as in bench_deepmd.py
    reused = reused_rows(args.reuse, args.reuse_case, [label(s) for s in deepmd_settings]) if args.reuse else []
    note = (f"deepmd-kit's {', '.join(args.reuse_case)}: from {os.path.relpath(os.path.abspath(args.reuse), HERE)} "
            f"(timed {', '.join(sorted({r['date'] for r in reused}))}), not timed in this run" if reused else "")
    os.makedirs(out, exist_ok=True)

    prepare(work, args.source)
    subprocess.run([args.julia, f"--project={REPO}", "-e", "using Pkg; Pkg.instantiate()"], check=True)
    record_environment(out, work, args.julia, version, machine, note)

    julia = [args.julia, f"--project={REPO}", "-t"]
    runs = [([*julia, str(t), os.path.join(HERE, "bench.jl")], {}) for t in sorted({1, n})]
    runs += [(deepmd, s) for s in deepmd_settings]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (cmd, settings) in enumerate(runs):
            env = {k: v for k, v in os.environ.items() if k not in THREAD_VARS}
            env.update({k: str(v) for k, v in settings.items()})
            print("==", *(f"{k}={v}" for k, v in settings.items()), *cmd[-3:], flush=True)
            part = os.path.join(tmp, f"{i}.csv")
            subprocess.run([*cmd, work, part], env=env, check=True)
            with open(part, newline="") as f:
                rows += [dict(r, date=date, cpu=machine) for r in csv.DictReader(f)]
    rows += reused

    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tables = report(rows)
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write(tables)
    print("\n" + tables + f"\nResults in {out}")


if __name__ == "__main__":
    main()
