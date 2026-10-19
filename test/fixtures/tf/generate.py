"""TensorFlow frozen models (.pb) with deepmd-kit reference outputs.

Trains small se_e2_a, se_e2_r and se_e3 models (some also compressed), hybrid and
se_atten models for a few hundred steps on the Lennard-Jones data from ../lj (run
../lj/generate_data.py first) and freezes them. Two more are trained on from their frozen
models with a larger sel, which deepmd-kit records as an adjusted sel. Writes
../models/<name>.pb and adds deepmd-kit's outputs to ../tf_reference.h5. The uncompressed
se_e2_a models are also converted to deepmd-kit's .dp format (../models/<name>.dp), which
read_pb's trees must match.

Models that already exist are kept, and only references missing from tf_reference.h5 are
added, so committed fixtures do not change; --retrain trains and evaluates everything again.

Run with a Python that has deepmd-kit >= 3.2 and TensorFlow:
    python generate.py [--retrain]
"""

import argparse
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
ZBL_TABLE = "zbl_table.txt"


def se_e2_a(type_one_side):
    return {"type": "se_e2_a", "rcut": 6.0, "rcut_smth": 1.0, "sel": [24, 24],
            "neuron": [4, 8], "axis_neuron": 4, "resnet_dt": False,
            "type_one_side": type_one_side, "seed": 1}


def se_e2_r(type_one_side, rcut=6.0, sel=(24, 24)):
    return {"type": "se_e2_r", "rcut": rcut, "rcut_smth": 1.0, "sel": list(sel),
            "neuron": [4, 8], "resnet_dt": False, "type_one_side": type_one_side, "seed": 2}


def se_e3():
    return {"type": "se_e3", "rcut": 6.0, "rcut_smth": 1.0, "sel": [24, 24],
            "neuron": [2, 4], "resnet_dt": False, "seed": 3}


# sel 24 leaves empty slots in lj_frame and cluster and truncates small_triclinic's
# neighbors. set_davg_zero = false makes the empty slots matter.
def se_atten(type_one_side, attn_dotr):
    return {"type": "se_atten", "rcut": 6.0, "rcut_smth": 1.0, "sel": 24,
            "neuron": [4, 8], "axis_neuron": 4, "resnet_dt": False, "attn": 8,
            "attn_layer": 2, "attn_dotr": attn_dotr, "attn_mask": False,
            "set_davg_zero": False, "type_one_side": type_one_side, "seed": 1}


def train_input(descriptor, type_embedding=None, fitting=None, **model_options):
    model = {"type_map": ["Ar", "Kr"], "descriptor": descriptor,
             "fitting_net": {"neuron": [16, 16], "resnet_dt": True, "seed": 1, **(fitting or {})},
             **model_options}
    if type_embedding is not None:
        model["type_embedding"] = type_embedding
    return {
        "model": model,
        "learning_rate": {"type": "exp", "start_lr": 0.002, "stop_lr": 1e-4, "decay_steps": 100},
        "loss": {"type": "ener", "start_pref_e": 0.02, "limit_pref_e": 1,
                 "start_pref_f": 1000, "limit_pref_f": 1, "start_pref_v": 0, "limit_pref_v": 0},
        "training": {
            # Relative, as the frozen graph embeds this input.
            "training_data": {"systems": ["train"], "batch_size": 1},
            "numb_steps": STEPS, "seed": 1, "disp_freq": STEPS, "save_freq": STEPS,
        },
    }


# name: (training input, whether to compress it as well, sel to train on with or None)
MODELS = {
    "se_e2_a_tf": (train_input(se_e2_a(False)), True, None),
    "se_e2_a_tf_one_side": (train_input(se_e2_a(True)), True, None),
    # A two-layer type embedding, with and without biases.
    "se_atten_tf": (train_input(se_atten(False, True),
                                {"neuron": [2, 4], "use_tebd_bias": True, "seed": 1}), False, None),
    "se_atten_tf_one_side": (train_input(se_atten(True, False),
                                         {"neuron": [2, 4], "use_tebd_bias": False, "seed": 1}), False, None),
    # Trained on with a larger sel from the frozen model (dp train --init-frz-model), which
    # needs set_davg_zero. deepmd-kit keeps dividing by the original number of slots.
    "se_e2_a_tf_adjusted_sel": (train_input({**se_e2_a(False), "set_davg_zero": True}), False, [36, 28]),
    "se_atten_tf_adjusted_sel": (train_input({**se_atten(False, True), "set_davg_zero": True},
                                             {"neuron": [2, 4], "use_tebd_bias": True, "seed": 1}), False, 40),
    "se_e2_r_tf": (train_input(se_e2_r(False)), True, None),
    "se_e2_r_tf_one_side": (train_input(se_e2_r(True)), True, None),
    "se_e3_tf": (train_input(se_e3()), True, None),
    # Each descriptor has its own neighbor list in TensorFlow; se_e2_r's is shorter.
    "hybrid_tf": (train_input({"type": "hybrid", "list": [se_e2_a(False), se_e2_r(True, 4.0, (12, 12))]}),
                  False, None),
    # Excluded pairs of types: Ar-Kr in se_e2_a with one network per type pair (whose
    # Ar-Kr networks are then left out) and Kr-Kr in se_e2_r with one per neighbor type.
    "se_e2_a_tf_exclude": (train_input({**se_e2_a(False), "exclude_types": [[0, 1]]}), False, None),
    "se_e2_r_tf_exclude": (train_input({**se_e2_r(True), "exclude_types": [[1, 1]]}), False, None),
    # Frame and atomic parameters, random in the training data and in each structure.
    "se_e2_a_tf_fparam": (train_input(se_e2_a(True), fitting={"numb_fparam": 1, "numb_aparam": 2}), False, None),
    # DP+ZBL with a table of the ZBL repulsion (written by zbl_table), switched on below 3.6 Å:
    # fully for close_pair's pair at 2.2 Å.
    "se_e2_a_tf_zbl": (train_input(se_e2_a(False), use_srtab=ZBL_TABLE, smin_alpha=0.1, sw_rmin=3.0,
                                   sw_rmax=3.6), False, None),
}

ADJUSTED_STEPS = 20


def zbl_table(path, rcut=6.0):
    """Write the ZBL screened nuclear repulsion of Ar and Kr (in eV) as a deepmd-kit pair
    table: distance, then the Ar-Ar, Ar-Kr and Kr-Kr energies."""
    z = [18, 36]
    r = np.arange(0.01, rcut + 1e-9, 0.01)
    columns = [r]
    for i in range(len(z)):
        for j in range(i, len(z)):
            x = r * (z[i] ** 0.23 + z[j] ** 0.23) / 0.46850
            screening = (0.18175 * np.exp(-3.19980 * x) + 0.50986 * np.exp(-0.94229 * x)
                         + 0.28022 * np.exp(-0.40290 * x) + 0.02817 * np.exp(-0.20162 * x))
            columns.append(14.399645 * z[i] * z[j] / r * screening)
    np.savetxt(path, np.column_stack(columns))


def parameter_counts(train):
    fitting = train["model"]["fitting_net"]
    return fitting.get("numb_fparam", 0), fitting.get("numb_aparam", 0)

# Converted to .dp by deepmd-kit (dp convert-backend).
CONVERTED = ["se_e2_a_tf", "se_e2_a_tf_one_side"]


def model_path(name, ext=".pb"):
    return os.path.join(FIXTURES, "models", name + ext)


def run(args, cwd):
    subprocess.run([DP, "--tf", *args], cwd=cwd, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_model(name, train, compress, new_sel):
    """Train, freeze and maybe compress a model; returns the names of the files written."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(os.path.join(DATA, "train"), os.path.join(tmp, "train"))
        nfp, nap = parameter_counts(train)
        if nfp or nap:
            rng = np.random.default_rng(3)
            data = os.path.join(tmp, "train", "set.000")
            nframes, natoms = np.load(os.path.join(data, "coord.npy")).shape[0], 64
            if nfp:
                np.save(os.path.join(data, "fparam.npy"), rng.normal(size=(nframes, nfp)))
            if nap:
                np.save(os.path.join(data, "aparam.npy"), rng.normal(size=(nframes, natoms * nap)))
        if "use_srtab" in train["model"]:
            zbl_table(os.path.join(tmp, ZBL_TABLE))
        with open(os.path.join(tmp, "input.json"), "w") as f:
            json.dump(train, f)
        run(["train", "input.json"], tmp)
        run(["freeze", "-o", "frozen.pb"], tmp)
        if new_sel is not None:
            adjusted = json.loads(json.dumps(train))
            adjusted["model"]["descriptor"]["sel"] = new_sel
            adjusted["training"].update(numb_steps=ADJUSTED_STEPS, disp_freq=ADJUSTED_STEPS,
                                        save_freq=ADJUSTED_STEPS)
            with open(os.path.join(tmp, "adjusted.json"), "w") as f:
                json.dump(adjusted, f)
            os.rename(os.path.join(tmp, "frozen.pb"), os.path.join(tmp, "original.pb"))
            run(["train", "adjusted.json", "--init-frz-model", "original.pb"], tmp)
            run(["freeze", "-o", "frozen.pb"], tmp)
        shutil.copy(os.path.join(tmp, "frozen.pb"), model_path(name))
        if not compress:
            return [name]
        run(["compress", "-i", "frozen.pb", "-o", "compressed.pb", "-s", "0.05"], tmp)
        shutil.copy(os.path.join(tmp, "compressed.pb"), model_path(name + "_compressed"))
        return [name, name + "_compressed"]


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
    # lj_frame compressed to 65 % with a fifth of the atoms Kr: every atom has more
    # neighbors than the se_e2_a models' 48 slots, more than 24 of them Ar, so which
    # neighbors fill the Kr section depends on how the backend selects them.
    x0, c0, _ = frame
    crowded = (0.65 * x0, 0.65 * c0, (rng.random(len(x0)) < 0.2).astype(np.int32))
    return {"lj_frame": frame, "small_triclinic": small, "cluster": cluster, "close_pair": (x, c, t),
            "crowded": crowded}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--retrain", action="store_true", help="train and evaluate all models again")
    args = parser.parse_args()
    from deepmd.infer import DeepPot

    names, fresh = [], set()
    for name, (train, compress, new_sel) in MODELS.items():
        written = [name] + ([name + "_compressed"] if compress else [])
        if args.retrain or not all(os.path.exists(model_path(n)) for n in written):
            fresh.update(make_model(name, train, compress, new_sel))
        names += written
    for name in CONVERTED:
        if name in fresh or not os.path.exists(model_path(name, ".dp")):
            run(["convert-backend", model_path(name), model_path(name, ".dp")], FIXTURES)
    with h5py.File(os.path.join(FIXTURES, "tf_reference.h5"), "w" if args.retrain else "a") as out:
        for sname, (x, cell, atype) in structures().items():
            if f"configs/{sname}" in out:
                continue
            g = out.create_group(f"configs/{sname}")
            g["coord"] = x
            g["atype"] = atype.astype(np.int32)
            if cell is not None:
                g["cell"] = cell
        for mname in names:
            todo = [s for s in structures() if mname in fresh or f"models/{mname}/{s}" not in out]
            if not todo:
                continue
            dp = DeepPot(model_path(mname))
            nfp, nap = dp.get_dim_fparam(), dp.get_dim_aparam()
            for sname in todo:
                x, cell, atype = structures()[sname]
                rng = np.random.default_rng(list(sname.encode()))
                params = {}
                if nfp:
                    params["fparam"] = rng.normal(size=(1, nfp))
                if nap:
                    params["aparam"] = rng.normal(size=(1, len(atype) * nap))
                e, f, v, ae, av = dp.eval(x.reshape(1, -1), None if cell is None else cell.reshape(1, -1),
                                          atype, atomic=True, **params)
                if f"models/{mname}/{sname}" in out:
                    del out[f"models/{mname}/{sname}"]
                g = out.create_group(f"models/{mname}/{sname}")
                for key, value in params.items():
                    g[key] = value.reshape(-1) if key == "fparam" else value.reshape(len(atype), nap)
                g["energy"] = e.reshape(())
                g["force"] = f.reshape(-1, 3)
                g["virial"] = v.reshape(3, 3)
                g["atom_energy"] = ae.reshape(-1)
                g["atom_virial"] = av.reshape(-1, 3, 3)
            print(mname, os.path.getsize(model_path(mname)), "bytes")


if __name__ == "__main__":
    main()
