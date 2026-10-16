"""Generate DeePMD reference fixtures for DeepMDMolly.

Run with deepmd-kit >= 3.2 (TensorFlow is not needed, PyTorch is):

    python generate_fixtures.py

Writes small random-weight models to ``models/<name>.dp`` and reference
outputs to ``references.h5``. Models are built with ``deepmd.dpmodel``. Their
normalization statistics and output biases are set to nonzero values so every
code path has an effect. Energies, forces and virials come from the PyTorch
backend, because the dpmodel backend returns NaN for forces and virials. The
dpmodel energy is stored as a second reference.
"""

import datetime
import json
import tempfile
from itertools import product
from pathlib import Path

import h5py
import numpy as np
from deepmd import __version__ as deepmd_version
from deepmd.dpmodel.model.model import get_model
from deepmd.dpmodel.utils.serialization import load_dp_model, save_dp_model
from deepmd.infer import DeepPot
from deepmd.pt.utils.serialization import deserialize_to_file

HERE = Path(__file__).resolve().parent
TYPE_MAP = ["O", "H", "C"]
RCUT = 4.0
RCUT_SMTH = 0.5
# 1 -> 8 has no residual; 8 -> 16 and 16 -> 32 use the [x, x] residual.
EMBED = [8, 16, 32]
FITTING = {"neuron": [32, 32, 32], "resnet_dt": True, "seed": 11}
SEL = [16, 28, 10]
SEL_MIXED = 54
RCUT_SHORT = 3.0
SEL_SHORT = [8, 14, 6]

SE_E2_A = {
    "type": "se_e2_a", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": SEL,
    "neuron": EMBED, "axis_neuron": 4, "resnet_dt": True, "seed": 1,
}
DPA1 = {
    "type": "dpa1", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": SEL_MIXED,
    "neuron": EMBED, "axis_neuron": 4, "tebd_dim": 8, "attn": 16, "attn_layer": 2,
    "tebd_input_mode": "concat", "smooth_type_embedding": False, "resnet_dt": True,
    "seed": 5,
}
MODELS = {
    "se_e2_a": SE_E2_A,
    "se_e2_a_two_side": {**SE_E2_A, "type_one_side": False, "seed": 2},
    "se_e2_r": {
        "type": "se_e2_r", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": SEL,
        "neuron": EMBED, "resnet_dt": True, "seed": 3,
    },
    "se_e3": {
        "type": "se_e3", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": SEL,
        "neuron": [4, 8, 16], "resnet_dt": True, "seed": 4,
    },
    "dpa1": DPA1,
    "se_atten_v2": {
        "type": "se_atten_v2", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": SEL_MIXED,
        "neuron": EMBED, "axis_neuron": 4, "tebd_dim": 8, "attn": 16, "attn_layer": 2,
        "resnet_dt": True, "seed": 6,
    },
    # Sub-descriptors with different cutoffs need separate neighbor lists.
    "hybrid": {
        "type": "hybrid",
        "list": [
            {**SE_E2_A, "seed": 7},
            {
                "type": "se_e2_r", "rcut": RCUT_SHORT, "rcut_smth": RCUT_SMTH, "sel": SEL_SHORT,
                "neuron": [4, 8], "resnet_dt": True, "seed": 8,
            },
        ],
    },
    "se_e2_a_atom_ener": {**SE_E2_A, "seed": 9},
    "dpa1_atom_ener": {**DPA1, "seed": 10},
}
# With atom_ener, deepmd-kit subtracts the fitting network's output for a zero descriptor:
# for the types given an energy (here O and C), or for all types with mixed types.
FITTINGS = {
    "se_e2_a_atom_ener": {**FITTING, "atom_ener": [1.0, None, -0.5]},
    "dpa1_atom_ener": {**FITTING, "atom_ener": [None, 0.3, None]},
}


def min_image_distance(d, cell):
    if cell is None:
        return np.linalg.norm(d)
    frac = d @ np.linalg.inv(cell)
    frac -= np.round(frac)
    shifts = np.array(list(product((-1, 0, 1), repeat=3)))
    return np.min(np.linalg.norm((frac + shifts) @ cell, axis=1))


def random_positions(rng, n, cell=None, radius=None, min_dist=0.9):
    points = []
    for _ in range(200_000):
        if cell is not None:
            p = rng.random(3) @ cell
        else:
            v = rng.normal(size=3)
            p = v / np.linalg.norm(v) * radius * rng.random() ** (1 / 3)
        if all(min_image_distance(p - q, cell) >= min_dist for q in points):
            points.append(p)
            if len(points) == n:
                return np.array(points)
    raise RuntimeError("could not place atoms; lower the density")


def random_types(rng, n, probs=(0.3, 0.55, 0.15)):
    while True:
        atype = rng.choice(len(probs), size=n, p=probs)
        if len(set(atype)) == len(probs):
            return atype.astype(np.int32)


def neighbor_counts(coord, atype, cell, rcut):
    """Return, for each atom, the number of neighbors of each type within rcut,
    counting every periodic image."""
    n = len(coord)
    counts = np.zeros((n, len(TYPE_MAP)), dtype=int)
    if cell is None:
        shifts = np.zeros((1, 3))
    else:
        volume = abs(np.linalg.det(cell))
        reps = [
            int(np.ceil(rcut / (volume / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])))))
            for k in range(3)
        ]
        shifts = np.array(list(product(*[range(-r, r + 1) for r in reps]))) @ cell
    for i in range(n):
        d = (coord[None, :, :] + shifts[:, None, :]) - coord[i]
        r = np.linalg.norm(d, axis=-1)
        r[np.isclose(r, 0)] = np.inf  # the atom itself
        within = r < rcut
        for t in range(len(TYPE_MAP)):
            counts[i, t] = np.sum(within[:, atype == t])
    return counts


def make_configs(rng):
    configs = {}

    def periodic(name, cell, n, description, types=None, **kw):
        cell = np.asarray(cell, dtype=float)
        coord = random_positions(rng, n, cell=cell, **kw)
        atype = random_types(rng, n) if types is None else types
        configs[name] = dict(coord=coord, cell=cell, atype=atype, description=description)

    periodic("small_cubic", np.eye(3) * 5.0, 10,
             "5 A cubic cell, smaller than 2 * rcut: several images of an atom are neighbors")
    periodic("triclinic", [[7.0, 0.0, 0.0], [1.5, 6.5, 0.0], [-1.0, 1.2, 6.8]], 25,
             "triclinic cell; three atoms shifted outside the cell by lattice vectors")
    tri = configs["triclinic"]
    tri["coord"][0] += tri["cell"][0]
    tri["coord"][1] -= tri["cell"][1] + tri["cell"][2]
    tri["coord"][2] += 2 * tri["cell"][2]
    periodic("large_cubic", np.eye(3) * 11.0, 106, "11 A cubic cell, larger than 2 * rcut")
    periodic("single_type", np.eye(3) * 5.5, 12, "only hydrogen present",
             types=np.full(12, 1, dtype=np.int32))
    periodic("dense_overflow", np.eye(3) * 6.0, 48,
             "dense enough that some atoms have more neighbors than sel", min_dist=0.8)
    periodic("isolated", np.eye(3) * 10.0, 2, "two atoms farther apart than rcut",
             types=np.array([0, 2], dtype=np.int32))
    iso = configs["isolated"]
    iso["coord"] = np.array([[1.0, 1.0, 1.0], [6.0, 6.0, 6.0]])

    coord = random_positions(rng, 16, radius=3.6)
    configs["cluster"] = dict(coord=coord, cell=None, atype=random_types(rng, 16),
                              description="nonperiodic cluster")
    return configs


def set_statistics(rng, node, sel=None):
    """Replace descriptor statistics and output biases with nonzero values."""
    if isinstance(node, list):
        for item in node:
            set_statistics(rng, item, sel)
        return
    if not isinstance(node, dict):
        return
    sel = node.get("sel", sel)
    variables = node.get("@variables", {})
    if "davg" in variables and variables["davg"] is not None:
        sections = sel if isinstance(sel, list) else [sel]
        ntypes, nnei, ncomp = variables["davg"].shape
        assert sum(sections) == nnei, (sections, nnei)
        # Trained models use davg = [r, 0, 0, 0] and dstd = [r, a, a, a] per
        # center type; anything else breaks rotational invariance. Values here
        # also vary by neighbor section to exercise the slot indexing.
        avg = np.zeros((ntypes, len(sections), ncomp))
        avg[..., 0] = rng.uniform(0.05, 0.3, size=(ntypes, len(sections)))
        std = np.empty((ntypes, len(sections), ncomp))
        std[..., 0] = rng.uniform(0.3, 1.2, size=(ntypes, len(sections)))
        std[..., 1:] = rng.uniform(0.3, 1.2, size=(ntypes, len(sections), 1))
        variables["davg"] = np.repeat(avg, sections, axis=1).astype(variables["davg"].dtype)
        variables["dstd"] = np.repeat(std, sections, axis=1).astype(variables["dstd"].dtype)
    for key in ("bias_atom_e", "out_bias"):
        if key in variables and variables[key] is not None:
            variables[key] = rng.normal(scale=0.5, size=variables[key].shape).astype(variables[key].dtype)
    for key, value in node.items():
        if key != "@variables":
            set_statistics(rng, value, sel)


def variable_paths(node, prefix=""):
    """Yield (path, shape) for every array in a serialized model."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from variable_paths(value, f"{prefix}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from variable_paths(value, f"{prefix}/{i}")
    elif isinstance(node, np.ndarray):
        yield prefix, node.shape


class FreshPot:
    """deepmd-kit 3.2's PyTorch models with atom_ener fail on every evaluation after the
    first ("a view of a leaf Variable that requires grad is being used in an in-place
    operation"), so this loads the model again for each one."""

    def __init__(self, path):
        self.path = path

    def eval(self, *args, **kwargs):
        return DeepPot(self.path).eval(*args, **kwargs)


def evaluate(pot, cfg):
    cell = None if cfg["cell"] is None else cfg["cell"].reshape(1, 9)
    return pot.eval(cfg["coord"].reshape(1, -1), cell, cfg["atype"], atomic=True)


def check_forces(pot, cfg, force, rng, h=1e-5):
    """Central differences on a few coordinates, to confirm the reference."""
    worst = 0.0
    for _ in range(3):
        i, k = rng.integers(len(cfg["coord"])), rng.integers(3)
        energies = []
        for sign in (1, -1):
            moved = dict(cfg, coord=cfg["coord"].copy())
            moved["coord"][i, k] += sign * h
            energies.append(evaluate(pot, moved)[0].item())
        worst = max(worst, abs(-(energies[0] - energies[1]) / (2 * h) - force[i, k]))
    return worst


def main():
    rng = np.random.default_rng(20261014)
    configs = make_configs(rng)
    (HERE / "models").mkdir(exist_ok=True)
    print(f"max neighbors per type within {RCUT} A (sel {SEL}, mixed {SEL_MIXED}) "
          f"and {RCUT_SHORT} A (sel {SEL_SHORT}):")
    for name, cfg in configs.items():
        counts = neighbor_counts(cfg["coord"], cfg["atype"], cfg["cell"], RCUT)
        short = neighbor_counts(cfg["coord"], cfg["atype"], cfg["cell"], RCUT_SHORT)
        cfg["max_neighbors"] = counts.max(axis=0)
        print(f"  {name:15s} {cfg['max_neighbors']} total {counts.sum(axis=1).max()}"
              f"  short {short.max(axis=0)}")
        overflow = (np.any(counts.max(axis=0) > SEL) or counts.sum(axis=1).max() > SEL_MIXED
                    or np.any(short.max(axis=0) > SEL_SHORT))
        assert overflow == (name == "dense_overflow"), name

    with h5py.File(HERE / "references.h5", "w") as out, tempfile.TemporaryDirectory() as tmp:
        out.attrs["deepmd_version"] = deepmd_version
        out.attrs["generated"] = str(datetime.datetime.now(tz=datetime.timezone.utc))
        out.attrs["type_map"] = json.dumps(TYPE_MAP)
        out.attrs["layout"] = (
            "Arrays are row-major (NumPy). Readers in column-major languages see "
            "reversed axes: coord (natoms, 3) reads as (3, natoms) and a 3x3 "
            "virial reads transposed. Units: A, eV, eV/A; virial in eV."
        )
        for name, cfg in configs.items():
            group = out.create_group(f"configs/{name}")
            group["coord"] = cfg["coord"]
            group["atype"] = cfg["atype"]
            if cfg["cell"] is not None:
                group["cell"] = cfg["cell"]
            group.attrs["pbc"] = cfg["cell"] is not None
            group.attrs["description"] = cfg["description"]
            group.attrs["max_neighbors_per_type"] = cfg["max_neighbors"]

        for model_name, descriptor in MODELS.items():
            config = {"type_map": TYPE_MAP, "descriptor": descriptor,
                      "fitting_net": FITTINGS.get(model_name, FITTING)}
            model = get_model(json.loads(json.dumps(config)))
            serialized = model.serialize()
            set_statistics(rng, serialized)
            dp_path = HERE / "models" / f"{model_name}.dp"
            save_dp_model(str(dp_path), {
                "model": serialized, "backend": "dpmodel", "model_def_script": config,
            })
            pth_path = Path(tmp) / f"{model_name}.pth"
            deserialize_to_file(str(pth_path), load_dp_model(str(dp_path)))
            pot_dp = DeepPot(str(dp_path))
            pot_pt = (FreshPot if "atom_ener" in config["fitting_net"] else DeepPot)(str(pth_path))

            group = out.create_group(f"models/{model_name}")
            group.attrs["file"] = f"models/{model_name}.dp"
            group.attrs["config"] = json.dumps(config)
            print(f"\n{model_name} ({dp_path.stat().st_size // 1024} KiB)")
            for path, shape in variable_paths(serialized):
                print(f"    {path} {shape}")
            for name, cfg in configs.items():
                e, f, v, ae, av = evaluate(pot_pt, cfg)
                e_dp = evaluate(pot_dp, cfg)[0].item()
                fd_error = check_forces(pot_pt, cfg, f[0], rng)
                result = group.create_group(name)
                result["energy"] = e.item()
                result["energy_dpmodel"] = e_dp
                result["force"] = f[0]
                result["virial"] = v.reshape(3, 3)
                result["atom_energy"] = ae.reshape(-1)
                result["atom_virial"] = av.reshape(-1, 3, 3)
                print(f"  {name:15s} E = {e.item(): .6f}  |E_pt - E_dpmodel| = {abs(e.item() - e_dp):.1e}"
                      f"  |sum F| = {np.abs(f[0].sum(axis=0)).max():.1e}  FD error = {fd_error:.1e}")


if __name__ == "__main__":
    main()
