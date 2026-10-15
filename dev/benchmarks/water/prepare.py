"""Models and structures for the water benchmark, from deepmd-kit's own water example.

Downloads the se_e2_a water example (input and training data) from deepmd-kit at a fixed
tag, trains it briefly with the TensorFlow backend, freezes and compresses the model, and
writes the benchmark structures (one frame replicated 1, 2 and 4 times along each axis)
with deepmd-kit's energy, forces and virial for each model. The model is trained only
long enough to be a realistic network; its accuracy does not matter for timing.

Run with a Python that has deepmd-kit (with TensorFlow), e.g.
    ~/micromamba/envs/dpmolly/bin/python prepare.py [--workdir DIR] [--source CHECKOUT]
Everything goes into the work directory (default: ./work). The example is fetched with a
sparse git clone, or copied from `--source`, a deepmd-kit checkout at the same tag; the
commit used is recorded in upstream.txt.
About 5 minutes on a laptop.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

import h5py
import numpy as np

TAG = "v3.2.0"
REPO = "https://github.com/deepmodeling/deepmd-kit"
SYSTEMS = ["data_0", "data_1", "data_2", "data_3"]
STEPS = 1000
REPLICAS = (1, 2, 4)


def fetch(work, source):
    if os.path.exists(os.path.join(work, "input_upstream.json")):
        return
    if source is None:
        source = os.path.join(work, "deepmd-kit")
        if not os.path.exists(source):
            subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "-q", "--depth", "1", "--branch", TAG,
                            "--filter=blob:none", "--sparse", REPO, source], check=True)
            subprocess.run(["git", "-C", source, "sparse-checkout", "set", "examples/water/data",
                            "examples/water/se_e2_a"], check=True)
    git = lambda *args: subprocess.run(["git", "-C", source, *args], capture_output=True, text=True).stdout.strip()
    tag = git("describe", "--tags")
    if tag != TAG:
        raise SystemExit(f"{source} is at {tag or 'an unknown version'}, not {TAG}")
    with open(os.path.join(work, "upstream.txt"), "w") as f:
        print(REPO, TAG, git("rev-parse", "HEAD"), file=f)
    example = os.path.join(source, "examples", "water")
    for system in SYSTEMS:
        shutil.copytree(os.path.join(example, "data", system), os.path.join(work, "data", system), dirs_exist_ok=True)
    shutil.copy(os.path.join(example, "se_e2_a", "input.json"), os.path.join(work, "input_upstream.json"))


def train(work):
    with open(os.path.join(work, "input_upstream.json")) as f:
        config = json.load(f)
    training = config["training"]
    training["training_data"]["systems"] = [f"../data/{s}" for s in SYSTEMS[:3]]
    training["validation_data"]["systems"] = ["../data/data_3"]
    training["numb_steps"] = STEPS
    training["save_freq"] = STEPS
    run_dir = os.path.join(work, "train")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "input.json"), "w") as f:
        json.dump(config, f, indent=2)
    dp = os.path.join(os.path.dirname(sys.executable), "dp")
    for args in (["train", "input.json"], ["freeze", "-o", "../water_se_e2_a.pb"],
                 ["compress", "-i", "../water_se_e2_a.pb", "-o", "../water_se_e2_a_compressed.pb"]):
        with open(os.path.join(run_dir, args[0] + ".log"), "w") as log:
            subprocess.run([dp, "--tf", *args], cwd=run_dir, stdout=log, stderr=subprocess.STDOUT, check=True)


def replicate(coord, cell, types, n):
    shifts = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)], dtype=float) @ cell
    coords = (coord[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    return coords, cell * n, np.tile(types, len(shifts))


def structures(work):
    from deepmd.infer import DeepPot

    system = os.path.join(work, "data", "data_3")
    coord = np.load(os.path.join(system, "set.000", "coord.npy"))[0].reshape(-1, 3)
    cell = np.load(os.path.join(system, "set.000", "box.npy"))[0].reshape(3, 3)
    types = np.loadtxt(os.path.join(system, "type.raw"), dtype=np.int32)
    models = {name: DeepPot(os.path.join(work, f"{name}.pb")) for name in ("water_se_e2_a", "water_se_e2_a_compressed")}
    with h5py.File(os.path.join(work, "structures.h5"), "w") as f:
        for n in REPLICAS:
            x, c, t = replicate(coord, cell, types, n)
            g = f.create_group(f"water_{len(t)}")
            g["coord"], g["cell"], g["atype"] = x, c, t   # rows are vectors (deepmd-kit's layout)
            for name, dp in models.items():
                e, force, virial = dp.eval(x.reshape(1, -1), c.reshape(1, -1), t)
                r = g.create_group(name)
                r["energy"], r["force"], r["virial"] = e[0, 0], force[0], virial[0].reshape(3, 3)
            print(f"water_{len(t)}: {len(t)} atoms, cell {np.diag(c).round(2)} Å")


def prepare(work, source=None):
    os.makedirs(work, exist_ok=True)
    fetch(work, source)
    if not os.path.exists(os.path.join(work, "water_se_e2_a_compressed.pb")):
        train(work)
    structures(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"))
    parser.add_argument("--source", help=f"an existing deepmd-kit checkout at {TAG}")
    args = parser.parse_args()
    prepare(os.path.abspath(args.workdir), args.source)
