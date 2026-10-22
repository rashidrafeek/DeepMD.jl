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
import os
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
MODELS_BASE = {
    "se_e2_r": {
        "type": "se_e2_r", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": SEL,
        "neuron": EMBED, "resnet_dt": True, "seed": 3,
    },
    "se_e3": {
        "type": "se_e3", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": SEL,
        "neuron": [4, 8, 16], "resnet_dt": True, "seed": 4,
    },
}
MODELS = {
    "se_e2_a": SE_E2_A,
    "se_e2_a_two_side": {**SE_E2_A, "type_one_side": False, "seed": 2},
    "se_e2_r": MODELS_BASE["se_e2_r"],
    "se_e3": MODELS_BASE["se_e3"],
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
    # Type exclusions, in the descriptor (exclude_types), the model (pair_exclude_types,
    # atom_exclude_types, in MODEL_OPTIONS) and the fitting (FITTINGS).
    "se_e2_a_exclude": {**SE_E2_A, "type_one_side": False, "exclude_types": [[0, 1]], "seed": 12},
    "se_e2_r_exclude": {**MODELS_BASE["se_e2_r"], "exclude_types": [[1, 1]], "seed": 13},
    "se_e3_exclude": {**MODELS_BASE["se_e3"], "exclude_types": [[0, 2]], "seed": 14},
    "dpa1_exclude": {**DPA1, "exclude_types": [[0, 1]], "seed": 15},
    # Frame and atomic parameters (FITTINGS), given in each structure's results (PARAMS).
    "se_e2_a_fparam": {**SE_E2_A, "seed": 18},
    "dpa1_default_fparam": {**DPA1, "seed": 19},
    # Three-body with type embeddings; nonzero davg makes the empty slots matter.
    "se_e3_tebd": {
        "type": "se_e3_tebd", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": SEL_MIXED, "neuron": [2, 4, 8],
        "tebd_dim": 4, "tebd_input_mode": "concat", "set_davg_zero": False, "resnet_dt": True, "seed": 20,
    },
    "se_e3_tebd_strip": {
        "type": "se_e3_tebd", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": SEL_MIXED, "neuron": [2, 4, 8],
        "tebd_dim": 4, "tebd_input_mode": "strip", "smooth": True, "set_davg_zero": False, "resnet_dt": True,
        "exclude_types": [[1, 2]], "seed": 21,
    },
}
# With atom_ener, deepmd-kit subtracts the fitting network's output for a zero descriptor:
# for the types given an energy (here O and C), or for all types with mixed types.
FITTINGS = {
    "se_e2_a_atom_ener": {**FITTING, "atom_ener": [1.0, None, -0.5]},
    "dpa1_atom_ener": {**FITTING, "atom_ener": [None, 0.3, None]},
    "se_e2_r_exclude": {**FITTING, "exclude_types": [1]},
    # With atom_ener, the vacuum contribution's input keeps the parameters. A case embedding
    # (of multi-task models) follows them.
    "se_e2_a_fparam": {**FITTING, "numb_fparam": 2, "numb_aparam": 3, "dim_case_embd": 2,
                       "atom_ener": [0.5, None, None]},
    # Evaluated without fparam, so with the default.
    "dpa1_default_fparam": {**FITTING, "numb_fparam": 2, "default_fparam": [0.3, -0.2]},
}
# The models whose evaluations get random frame and atomic parameters.
PARAMS = {"se_e2_a_fparam": (2, 3)}
MODEL_OPTIONS = {
    "se_e2_a_exclude": {"pair_exclude_types": [[2, 2]], "atom_exclude_types": [2]},
    "dpa1_exclude": {"pair_exclude_types": [[1, 2]]},
}
# Models that combine a learned model with a pair table (ZBL_TABLE, written by zbl_table):
# DP+ZBL, which switches to the table for close neighbors, and a linear combination with
# fixed weights. deepmd-kit only combines descriptors with mixed types.
ZBL_TABLE = "zbl_table.txt"
COMBINED = {
    "dpa1_zbl": {
        "type_map": TYPE_MAP, "use_srtab": ZBL_TABLE, "smin_alpha": 0.1, "sw_rmin": 1.0, "sw_rmax": 1.6,
        "descriptor": {**DPA1, "seed": 16}, "fitting_net": FITTING,
    },
    "dpa1_linear": {
        "type_map": TYPE_MAP, "type": "linear_ener", "weights": [0.7, 0.3],
        "models": [
            {"type_map": TYPE_MAP, "descriptor": {**DPA1, "seed": 17}, "fitting_net": FITTING},
            {"type": "pairtab", "tab_file": ZBL_TABLE, "rcut": RCUT, "sel": SEL_MIXED},
        ],
    },
}

# Message-passing descriptors: DPA-2 (a DPA-1 block without attention, optionally a
# three-body block, then repformer layers) and DPA-3 (repflow layers). Their sub-lists
# (repformer, three-body, angles) use the shorter cutoff. Smaller networks keep the
# files small. Appended after the others, so that the earlier models' random draws, and
# so their files and references, stay the same.
REPINIT = {
    "rcut": RCUT, "rcut_smth": RCUT_SMTH, "nsel": SEL_MIXED, "neuron": [4, 8, 16], "axis_neuron": 4,
    "tebd_dim": 8, "tebd_input_mode": "concat", "set_davg_zero": False, "activation_function": "tanh",
    "resnet_dt": True,
}
REPFORMER = {
    "rcut": RCUT_SHORT, "rcut_smth": RCUT_SMTH, "nsel": 28, "nlayers": 3, "g1_dim": 16, "g2_dim": 8,
    "axis_neuron": 4, "update_g1_has_conv": True, "update_g1_has_drrd": True, "update_g1_has_grrg": True,
    "update_g1_has_attn": True, "update_g2_has_g1g1": True, "update_g2_has_attn": True, "update_h2": True,
    "attn1_hidden": 8, "attn1_nhead": 2, "attn2_hidden": 8, "attn2_nhead": 2, "attn2_has_gate": True,
    "update_style": "res_avg", "set_davg_zero": False, "use_sqrt_nnei": True, "g1_out_conv": True,
    "g1_out_mlp": True,
}
REPFLOW = {
    "n_dim": 16, "e_dim": 8, "a_dim": 6, "nlayers": 3, "e_rcut": RCUT, "e_rcut_smth": RCUT_SMTH,
    "e_sel": SEL_MIXED, "a_rcut": RCUT_SHORT, "a_rcut_smth": RCUT_SMTH, "a_sel": 28, "axis_neuron": 4,
    "update_angle": True, "update_style": "res_residual", "update_residual": 0.3,
    "update_residual_init": "const", "smooth_edge_update": True,
}
FITTING_SMALL = {**FITTING, "neuron": [16, 16]}
MESSAGE_PASSING = {
    "dpa2": {"type": "dpa2", "repinit": REPINIT, "repformer": REPFORMER, "seed": 30},
    "dpa2_three_body": {
        "type": "dpa2",
        "repinit": {**REPINIT, "tebd_input_mode": "strip", "type_one_side": True, "use_three_body": True,
                    "three_body_neuron": [2, 4], "three_body_sel": 28, "three_body_rcut": RCUT_SHORT,
                    "three_body_rcut_smth": RCUT_SMTH},
        "repformer": {**REPFORMER, "update_style": "res_residual", "update_residual": 0.3,
                      "update_residual_init": "norm", "direct_dist": True, "g1_out_conv": False,
                      "g1_out_mlp": False, "use_sqrt_nnei": False, "attn2_has_gate": False},
        "add_tebd_to_repinit_out": True, "concat_output_tebd": False, "seed": 31,
    },
    "dpa2_rough": {
        "type": "dpa2",
        "repinit": {**REPINIT, "neuron": [2, 4], "tebd_input_mode": "strip"},
        "repformer": {**REPFORMER, "update_style": "res_incr", "update_g2_has_g1g1": False},
        "smooth": False, "exclude_types": [[0, 1]], "seed": 32,
    },
    "dpa3": {"type": "dpa3", "repflow": REPFLOW, "concat_output_tebd": True, "seed": 40},
    # As in deepmd-kit's DPA-3 examples: split compression, distance edges, exponential switch.
    "dpa3_compress": {
        "type": "dpa3",
        "repflow": {**REPFLOW, "e_rcut_smth": 3.5, "a_rcut_smth": 2.5, "a_compress_rate": 1, "a_compress_e_rate": 2,
                    "a_compress_use_split": True, "edge_init_use_dist": True, "use_exp_switch": True},
        "activation_function": "silut:3.0", "seed": 41,
    },
    # deepmd-kit 3.2's PyTorch backend gets the angle width wrong unless a_dim is a multiple
    # of 2 a_compress_rate.
    "dpa3_variant": {
        "type": "dpa3",
        "repflow": {**REPFLOW, "a_dim": 8, "a_compress_rate": 2, "a_compress_e_rate": 2, "n_multi_edge_message": 2,
                    "optim_update": False, "smooth_edge_update": False},
        "exclude_types": [[1, 2]], "seed": 42,
    },
    "dpa3_dynamic": {"type": "dpa3", "repflow": {**REPFLOW, "use_dynamic_sel": True, "sel_reduce_factor": 4.0},
                     "seed": 43},
    "dpa3_sequential": {"type": "dpa3",
                        "repflow": {**REPFLOW, "sequential_update": True, "update_residual_init": "norm"},
                        "seed": 44},
    "dpa3_no_angle": {"type": "dpa3", "repflow": {**REPFLOW, "update_angle": False}, "seed": 45},
    "dpa3_res_avg": {"type": "dpa3", "repflow": {**REPFLOW, "update_style": "res_avg"}, "seed": 46},
    "dpa3_res_incr": {
        "type": "dpa3", "repflow": {**REPFLOW, "update_angle": False, "update_style": "res_incr"}, "seed": 47,
    },
}
# deepmd-kit 3.2's PyTorch backend fails to compile DPA-3 without res_residual updates, so
# these have only the NumPy backend's energies.
NUMPY_ONLY = {"dpa3_res_avg", "dpa3_res_incr"}
MESSAGE_PASSING_COMBINED = {
    "dpa2_zbl": {
        "type_map": TYPE_MAP, "use_srtab": ZBL_TABLE, "smin_alpha": 0.1, "sw_rmin": 1.0, "sw_rmax": 1.6,
        "descriptor": {"type": "dpa2", "repinit": REPINIT, "repformer": {**REPFORMER, "nlayers": 2}, "seed": 33},
        "fitting_net": FITTING_SMALL,
    },
}
MESSAGE_PASSING_OPTIONS = {
    "dpa2_rough": {"pair_exclude_types": [[2, 2]]},
    "dpa3_variant": {"pair_exclude_types": [[0, 0]], "atom_exclude_types": [2]},
}
# DPA-3 with an embedding of the structure's total charge and spin multiplicity, evaluated
# with a random (charge, multiplicity) for each structure but triclinic, which takes the
# default.
CHARGE_SPIN = {
    "dpa3_charge_spin": {"type": "dpa3", "repflow": REPFLOW, "add_chg_spin_ebd": True, "default_chg_spin": [0, 1],
                         "concat_output_tebd": True, "seed": 48},
}


def zbl_table(path):
    """Write the ZBL screened nuclear repulsion of O, H and C (in eV) as a deepmd-kit pair
    table: distance, then one column per pair of types (O-O, O-H, O-C, H-H, H-C, C-C)."""
    z = [8, 1, 6]
    r = np.arange(0.01, RCUT + 1e-9, 0.01)
    columns = [r]
    for i in range(len(z)):
        for j in range(i, len(z)):
            x = r * (z[i] ** 0.23 + z[j] ** 0.23) / 0.46850
            screening = (0.18175 * np.exp(-3.19980 * x) + 0.50986 * np.exp(-0.94229 * x)
                         + 0.28022 * np.exp(-0.40290 * x) + 0.02817 * np.exp(-0.20162 * x))
            columns.append(14.399645 * z[i] * z[j] / r * screening)
    np.savetxt(path, np.column_stack(columns))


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
        ntypes, nnei, ncomp = variables["davg"].shape
        # DPA-2's and DPA-3's blocks give no sel; their neighbors have mixed types.
        sections = sel if isinstance(sel, list) else [nnei if sel is None else sel]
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
    for key in ("bias_atom_e", "out_bias", "fparam_avg", "aparam_avg", "case_embd"):
        if key in variables and variables[key] is not None:
            variables[key] = rng.normal(scale=0.5, size=variables[key].shape).astype(variables[key].dtype)
    for key in ("fparam_inv_std", "aparam_inv_std"):
        if key in variables and variables[key] is not None:
            variables[key] = rng.uniform(0.5, 2.0, size=variables[key].shape).astype(variables[key].dtype)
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


def evaluate(pot, cfg, params=None, charge_spin=None):
    cell = None if cfg["cell"] is None else cfg["cell"].reshape(1, 9)
    kw = {} if params is None else {"fparam": params[0].reshape(1, -1), "aparam": params[1].reshape(1, -1)}
    if charge_spin is not None:
        kw["charge_spin"] = np.array([charge_spin], dtype=float)
    return pot.eval(cfg["coord"].reshape(1, -1), cell, cfg["atype"], atomic=True, **kw)


def check_forces(pot, cfg, force, rng, params=None, h=1e-5, charge_spin=None):
    """Central differences on a few coordinates, to confirm the reference."""
    worst = 0.0
    for _ in range(3):
        i, k = rng.integers(len(cfg["coord"])), rng.integers(3)
        energies = []
        for sign in (1, -1):
            moved = dict(cfg, coord=cfg["coord"].copy())
            moved["coord"][i, k] += sign * h
            energies.append(evaluate(pot, moved, params, charge_spin)[0].item())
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

        zbl_table(Path(tmp) / ZBL_TABLE)
        configs_all = {
            name: {"type_map": TYPE_MAP, "descriptor": descriptor,
                   "fitting_net": FITTINGS.get(name, FITTING), **MODEL_OPTIONS.get(name, {})}
            for name, descriptor in MODELS.items()
        } | COMBINED | {
            name: {"type_map": TYPE_MAP, "descriptor": descriptor, "fitting_net": FITTING_SMALL,
                   **MESSAGE_PASSING_OPTIONS.get(name, {})}
            for name, descriptor in MESSAGE_PASSING.items()
        } | MESSAGE_PASSING_COMBINED | {
            name: {"type_map": TYPE_MAP, "descriptor": descriptor, "fitting_net": FITTING_SMALL}
            for name, descriptor in CHARGE_SPIN.items()
        }
        for model_name, config in configs_all.items():
            # The pair table is read from the temporary directory.
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                model = get_model(json.loads(json.dumps(config)))
            finally:
                os.chdir(cwd)
            serialized = model.serialize()
            # deepmd-kit 3.2 writes linear models as "linear", which its PyTorch backend
            # only reads as "linear_ener".
            if serialized["type"] == "linear":
                serialized["type"] = "linear_ener"
            set_statistics(rng, serialized)
            dp_path = HERE / "models" / f"{model_name}.dp"
            save_dp_model(str(dp_path), {
                "model": serialized, "backend": "dpmodel", "model_def_script": config,
            })
            # deepmd-kit 3.2's NumPy backend evaluates combined models differently from its
            # PyTorch backend (it leaves out each model's own output bias) or not at all.
            combined = model_name in COMBINED or model_name in MESSAGE_PASSING_COMBINED
            pot_dp = None if combined else DeepPot(str(dp_path))
            if model_name in NUMPY_ONLY:
                pot_pt = None
            else:
                pth_path = Path(tmp) / f"{model_name}.pth"
                deserialize_to_file(str(pth_path), load_dp_model(str(dp_path)))
                pot_pt = (FreshPot if "atom_ener" in config.get("fitting_net", {}) else DeepPot)(str(pth_path))

            group = out.create_group(f"models/{model_name}")
            group.attrs["file"] = f"models/{model_name}.dp"
            group.attrs["config"] = json.dumps(config)
            print(f"\n{model_name} ({dp_path.stat().st_size // 1024} KiB)")
            for path, shape in variable_paths(serialized):
                print(f"    {path} {shape}")
            for name, cfg in configs.items():
                params = None
                if model_name in PARAMS:
                    nfp, nap = PARAMS[model_name]
                    params = (rng.normal(size=nfp), rng.normal(size=(len(cfg["atype"]), nap)))
                charge_spin = None
                if model_name in CHARGE_SPIN and name != "triclinic":
                    charge_spin = [int(rng.integers(-2, 3)), int(rng.integers(1, 4))]
                if pot_pt is None:
                    e, _, _, ae, _ = evaluate(pot_dp, cfg, params)
                    result = group.create_group(name)
                    result["energy"] = result["energy_dpmodel"] = e.item()
                    result["atom_energy"] = ae.reshape(-1)
                    print(f"  {name:15s} E = {e.item(): .6f}  (NumPy backend only)")
                    continue
                e, f, v, ae, av = evaluate(pot_pt, cfg, params, charge_spin)
                e_dp = np.nan if pot_dp is None else evaluate(pot_dp, cfg, params, charge_spin)[0].item()
                fd_error = check_forces(pot_pt, cfg, f[0], rng, params, charge_spin=charge_spin)
                result = group.create_group(name)
                if params is not None:
                    result["fparam"], result["aparam"] = params
                if charge_spin is not None:
                    result["charge_spin"] = charge_spin
                result["energy"] = e.item()
                if pot_dp is not None:
                    result["energy_dpmodel"] = e_dp
                result["force"] = f[0]
                result["virial"] = v.reshape(3, 3)
                result["atom_energy"] = ae.reshape(-1)
                result["atom_virial"] = av.reshape(-1, 3, 3)
                print(f"  {name:15s} E = {e.item(): .6f}  |E_pt - E_dpmodel| = {abs(e.item() - e_dp):.1e}"
                      f"  |sum F| = {np.abs(f[0].sum(axis=0)).max():.1e}  FD error = {fd_error:.1e}")


if __name__ == "__main__":
    main()
