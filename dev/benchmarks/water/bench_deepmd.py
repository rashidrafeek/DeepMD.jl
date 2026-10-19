"""Time deepmd-kit's Python interface on the water benchmark structures.

Set the thread counts through deepmd-kit's environment variables, e.g.
    OMP_NUM_THREADS=1 DP_INTRA_OP_PARALLELISM_THREADS=6 DP_INTER_OP_PARALLELISM_THREADS=1 \
        python bench_deepmd.py [--skip MODEL:ATOMS ...] [workdir [csvfile]]
Each evaluation computes energy, forces and virial; the median of 10 (after 2 warm-up
evaluations) is reported. With a csvfile, the results are also written there (run.py
collects these). `--skip water_se_e2_a:12288` leaves out that model on that structure.
"""

import argparse
import csv
import os
import time

THREAD_VARS = ("OMP_NUM_THREADS", "DP_INTRA_OP_PARALLELISM_THREADS", "DP_INTER_OP_PARALLELISM_THREADS")
setting = [os.environ.get(v) for v in THREAD_VARS]   # before deepmd-kit sets its defaults

import h5py
import numpy as np
import deepmd
from deepmd.infer import DeepPot
import deepmd.tf.env as tfenv


def threads_label(omp, intra, inter):
    if (omp, intra, inter) == (None, None, None):
        return "defaults"
    if (omp, intra, inter) == ("1", "1", "1"):
        return "1 thread"
    if (omp, inter) == ("1", "1"):
        return f"{intra} TensorFlow threads"
    if inter == "1" and omp == intra:
        return f"{intra} TensorFlow and {omp} OpenMP threads"
    return " ".join(f"{v}={x}" for v, x in zip(THREAD_VARS, (omp, intra, inter)) if x is not None)


parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("workdir", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"))
parser.add_argument("csvfile", nargs="?")
parser.add_argument("--skip", action="append", default=[], metavar="MODEL:ATOMS", help="a case not to time")
args = parser.parse_args()
work, csvfile = os.path.abspath(args.workdir), args.csvfile
cfg = tfenv.default_tf_session_config
print(f"OMP_NUM_THREADS={setting[0]}: TensorFlow intra-op "
      f"{cfg.intra_op_parallelism_threads}, inter-op {cfg.inter_op_parallelism_threads}")
setup = {"code": "deepmd-kit", "version": deepmd.__version__, "runtime": f"TensorFlow {tfenv.tf.__version__}",
         "threads": threads_label(*setting),
         "settings": " ".join(f"{v}={x}" for v, x in zip(THREAD_VARS, setting) if x is not None) or "defaults"}
rows = []
with h5py.File(os.path.join(work, "structures.h5")) as f:
    names = sorted(f.keys(), key=lambda k: int(k.split("_")[1]))
    for model in ("water_se_e2_a", "water_se_e2_a_compressed"):
        dp = DeepPot(os.path.join(work, f"{model}.pb"))
        for name in names:
            g = f[name]
            x, c, t = g["coord"][()].reshape(1, -1), g["cell"][()].reshape(1, -1), g["atype"][()]
            if f"{model}:{len(t)}" in args.skip:
                print(f"{model:26s} {len(t):6d} atoms: skipped")
                continue
            for _ in range(2):
                dp.eval(x, c, t)
            wall, cpu = [], []
            for _ in range(10):
                w0, c0 = time.perf_counter(), time.process_time()
                dp.eval(x, c, t)
                wall.append(time.perf_counter() - w0)
                cpu.append(time.process_time() - c0)
            w = np.median(wall)
            busy = np.median(cpu) / w
            print(f"{model:26s} {len(t):6d} atoms: {1000 * w:8.1f} ms (fastest {1000 * min(wall):.1f}), "
                  f"{busy:.1f} cores busy")
            rows.append(dict(setup, model=model, atoms=len(t), median_ms=f"{1000 * w:.1f}",
                             fastest_ms=f"{1000 * min(wall):.1f}", cores_busy=f"{busy:.1f}"))

if csvfile is not None:
    with open(csvfile, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
