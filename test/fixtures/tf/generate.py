"""TensorFlow frozen models (.pb), plain and compressed, with deepmd-kit reference outputs.

Trains two small se_e2_a models (type_one_side true and false) for a few hundred steps on
the Lennard-Jones data from ../lj (run ../lj/generate_data.py first), freezes them and
compresses them. Writes ../models/se_e2_a_tf*.pb and ../tf_reference.h5.

Run with deepmd-kit >= 3.2 and TensorFlow, e.g. the dpmolly micromamba environment:
    ~/micromamba/envs/dpmolly/bin/python generate.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.dirname(HERE)
DATA = os.path.join(FIXTURES, "lj", "data")
DP = os.path.join(os.path.dirname(sys.executable), "dp")
STEPS = 300


def train_input(type_one_side):
    return {
        "model": {
            "type_map": ["Ar", "Kr"],
            "descriptor": {
                "type": "se_e2_a", "rcut": 6.0, "rcut_smth": 1.0, "sel": [24, 24],
                "neuron": [4, 8], "axis_neuron": 4, "resnet_dt": False,
                "type_one_side": type_one_side, "seed": 1,
            },
            "fitting_net": {"neuron": [16, 16], "resnet_dt": True, "seed": 1},
        },
        "learning_rate": {"type": "exp", "start_lr": 0.002, "stop_lr": 1e-4, "decay_steps": 100},
        "loss": {"type": "ener", "start_pref_e": 0.02, "limit_pref_e": 1,
                 "start_pref_f": 1000, "limit_pref_f": 1, "start_pref_v": 0, "limit_pref_v": 0},
        "training": {
            # Relative, as the frozen graph embeds this input.
            "training_data": {"systems": ["train"], "batch_size": 1},
            "numb_steps": STEPS, "seed": 1, "disp_freq": STEPS, "save_freq": STEPS,
        },
    }


def run(args, cwd):
    subprocess.run([DP, "--tf", *args], cwd=cwd, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_models():
    paths = {}
    for name, one_side in (("se_e2_a_tf", False), ("se_e2_a_tf_one_side", True)):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(os.path.join(DATA, "train"), os.path.join(tmp, "train"))
            with open(os.path.join(tmp, "input.json"), "w") as f:
                json.dump(train_input(one_side), f)
            run(["train", "input.json"], tmp)
            run(["freeze", "-o", "frozen.pb"], tmp)
            run(["compress", "-i", "frozen.pb", "-o", "compressed.pb", "-s", "0.05"], tmp)
            for src, dst in (("frozen.pb", name), ("compressed.pb", name + "_compressed")):
                paths[dst] = os.path.join(FIXTURES, "models", dst + ".pb")
                shutil.copy(os.path.join(tmp, src), paths[dst])
    return paths


def structures():
    rng = np.random.default_rng(7)
    with h5py.File(os.path.join(FIXTURES, "lj_reference.h5")) as f:
        g = f["frame_0"]
        frame = (g["coord"][()], g["cell"][()], g["atype"][()])

    def spread(n, box, min_dist):
        x = []
        while len(x) < n:
            p = rng.uniform(0, box, 3)
            if all(np.linalg.norm(p - q) > min_dist for q in x):
                x.append(p)
        return np.array(x)

    # Small skewed cell: atoms see several images of each other.
    cell = np.array([[7.0, 0.0, 0.0], [2.0, 6.5, 0.0], [1.0, -1.5, 6.8]])
    frac = rng.uniform(0, 1, (12, 3))
    small = (frac @ cell, cell, rng.integers(0, 2, 12))
    # Nonperiodic cluster.
    cluster = (spread(10, 8.0, 3.0), None, rng.integers(0, 2, 10))
    # One pair at 2.2 Å, closer than any in the training data, so the compressed models
    # evaluate their tables' extrapolation range.
    x, c, t = frame
    x = x.copy()
    d = x[1] - x[0]
    x[1] = x[0] + 2.2 * d / np.linalg.norm(d)
    return {"lj_frame": frame, "small_triclinic": small, "cluster": cluster, "close_pair": (x, c, t)}


def main():
    from deepmd.infer import DeepPot

    paths = make_models()
    with h5py.File(os.path.join(FIXTURES, "tf_reference.h5"), "w") as out:
        for sname, (x, cell, atype) in structures().items():
            g = out.create_group(f"configs/{sname}")
            g["coord"] = x
            g["atype"] = atype.astype(np.int32)
            if cell is not None:
                g["cell"] = cell
        for mname, path in paths.items():
            dp = DeepPot(path)
            for sname, (x, cell, atype) in structures().items():
                e, f, v, ae, av = dp.eval(x.reshape(1, -1), None if cell is None else cell.reshape(1, -1),
                                          atype, atomic=True)
                g = out.create_group(f"models/{mname}/{sname}")
                g["energy"] = e.reshape(())
                g["force"] = f.reshape(-1, 3)
                g["virial"] = v.reshape(3, 3)
                g["atom_energy"] = ae.reshape(-1)
                g["atom_virial"] = av.reshape(-1, 3, 3)
            print(mname, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
