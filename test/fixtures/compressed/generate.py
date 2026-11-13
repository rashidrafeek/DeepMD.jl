"""Compressed models (deepmd-kit's `dp compress`) with deepmd-kit reference outputs.

Builds small random-weight models that deepmd-kit can compress (no residual time steps;
DPA-1, se_atten_v2 and DPA-2 in strip mode) and writes them uncompressed, with the closest
neighbor distance their tables start from, to ../models/<name>.dp. deepmd-kit's PyTorch
backend compresses each (`dp --pt compress`) and evaluates it on the structures of
../references.h5; the outputs go to ../compressed_reference.h5, with the uncompressed
model's energy for comparison. Where deepmd-kit's NumPy backend can compress the model
(se_e2_a, se_e2_r, DPA-1, se_atten_v2), its compressed file is kept too, as
../models/<name>_dp_compressed.dp.

Run with a Python that has deepmd-kit >= 3.2 and PyTorch with deepmd-kit's custom
operators (needed by compressed PyTorch models):
    python generate.py
"""

import datetime
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
from deepmd import __version__ as deepmd_version
from deepmd.dpmodel.model.model import get_model
from deepmd.dpmodel.utils.serialization import load_dp_model, save_dp_model
from deepmd.infer import DeepPot
from deepmd.pt.utils.serialization import deserialize_to_file

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent
sys.path.insert(0, str(FIXTURES))
from generate_fixtures import TYPE_MAP, evaluate, set_statistics  # noqa: E402

DP = Path(sys.executable).parent / "dp"
# Below most neighbor distances in the structures, so that both tables are used.
MIN_NBOR_DIST = 1.0
# Coarse tables, so that they differ clearly from the networks.
STEP = 0.25
EXTRAPOLATE = 5
RCUT, RCUT_SMTH, RCUT_SHORT = 4.0, 0.5, 3.0
FITTING = {"neuron": [16, 16], "resnet_dt": True, "seed": 11}

SE_E2_A = {"type": "se_e2_a", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": [16, 28, 10], "neuron": [4, 8],
           "axis_neuron": 4, "resnet_dt": False, "seed": 1}
DPA1 = {"type": "dpa1", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": 54, "neuron": [4, 8], "axis_neuron": 4,
        "tebd_dim": 8, "attn_layer": 0, "tebd_input_mode": "strip", "type_one_side": False,
        "smooth_type_embedding": True, "set_davg_zero": False, "resnet_dt": False, "seed": 3}
REPINIT = {"rcut": RCUT, "rcut_smth": RCUT_SMTH, "nsel": 54, "neuron": [4, 8], "axis_neuron": 4, "tebd_dim": 8,
           "tebd_input_mode": "strip", "set_davg_zero": False, "activation_function": "tanh",
           "resnet_dt": False}
REPFORMER = {"rcut": RCUT_SHORT, "rcut_smth": RCUT_SMTH, "nsel": 28, "nlayers": 2, "g1_dim": 16, "g2_dim": 8,
             "axis_neuron": 4, "update_g1_has_attn": True, "update_g2_has_attn": True, "attn1_hidden": 8,
             "attn2_hidden": 8, "set_davg_zero": False}
MODELS = {
    "se_e2_a_cmp": SE_E2_A,
    "se_e2_a_two_side_cmp": {**SE_E2_A, "type_one_side": False, "exclude_types": [[0, 1]], "seed": 2},
    "se_e2_r_cmp": {"type": "se_e2_r", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": [16, 28, 10],
                    "neuron": [4, 8], "resnet_dt": False, "seed": 4},
    "dpa1_cmp": DPA1,
    # With attention layers only the type embedding is compressed.
    "se_atten_v2_cmp": {"type": "se_atten_v2", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": 54, "neuron": [4, 8],
                        "axis_neuron": 4, "tebd_dim": 8, "attn": 8, "attn_layer": 1, "resnet_dt": False,
                        "seed": 5},
    "dpa2_cmp": {"type": "dpa2", "repinit": {**REPINIT, "use_three_body": True, "three_body_neuron": [2, 4],
                                              "three_body_sel": 28, "three_body_rcut": RCUT_SHORT,
                                              "three_body_rcut_smth": RCUT_SMTH},
                 "repformer": REPFORMER, "seed": 6},
    "dpa2_one_side_cmp": {"type": "dpa2", "repinit": {**REPINIT, "type_one_side": True, "activation_function": "gelu"},
                          "repformer": {**REPFORMER, "nlayers": 1}, "smooth": False, "seed": 7},
}
# Models deepmd-kit's NumPy backend can compress.
NUMPY_COMPRESSIBLE = {"se_e2_a_cmp", "se_e2_a_two_side_cmp", "se_e2_r_cmp", "dpa1_cmp", "se_atten_v2_cmp"}


def compress(backend, source, target):
    subprocess.run([str(DP), f"--{backend}", "compress", "-i", str(source), "-o", str(target), "-s", str(STEP),
                    "-e", str(EXTRAPOLATE)], check=True, capture_output=True)


def main():
    rng = np.random.default_rng(20261113)
    with h5py.File(FIXTURES / "references.h5") as f:
        configs = {name: {"coord": g["coord"][()], "atype": g["atype"][()],
                          "cell": g["cell"][()] if "cell" in g else None}
                   for name, g in f["configs"].items()}

    with h5py.File(FIXTURES / "compressed_reference.h5", "w") as out, tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out.attrs["deepmd_version"] = deepmd_version
        out.attrs["generated"] = str(datetime.datetime.now(tz=datetime.timezone.utc))
        out.attrs["structures"] = "the configurations of references.h5"
        out.attrs["min_nbor_dist"] = MIN_NBOR_DIST
        out.attrs["step"] = STEP
        out.attrs["extrapolate"] = EXTRAPOLATE
        for name, descriptor in MODELS.items():
            config = {"type_map": TYPE_MAP, "descriptor": descriptor, "fitting_net": FITTING}
            serialized = get_model(json.loads(json.dumps(config))).serialize()
            set_statistics(rng, serialized)
            dp_path = FIXTURES / "models" / f"{name}.dp"
            # Where deepmd-kit's PyTorch models keep the distance, which `dp --pt compress` reads.
            save_dp_model(str(dp_path), {"model": serialized, "backend": "dpmodel", "model_def_script": config,
                                         "@variables": {"min_nbor_dist": MIN_NBOR_DIST}})
            pth = tmp / f"{name}.pth"
            deserialize_to_file(str(pth), load_dp_model(str(dp_path)))
            compress("pt", pth, tmp / f"{name}_compressed.pth")
            pot = DeepPot(str(tmp / f"{name}_compressed.pth"))
            plain = DeepPot(str(pth))
            if name in NUMPY_COMPRESSIBLE:
                # The NumPy backend reads the distance from the top level.
                data = load_dp_model(str(dp_path))
                data["min_nbor_dist"] = MIN_NBOR_DIST
                save_dp_model(str(tmp / f"{name}.dp"), data)
                compress("dp", tmp / f"{name}.dp", FIXTURES / "models" / f"{name}_dp_compressed.dp")
            group = out.create_group(f"models/{name}")
            group.attrs["file"] = f"models/{name}.dp"
            group.attrs["config"] = json.dumps(config)
            print(f"\n{name} ({dp_path.stat().st_size // 1024} KiB)")
            for cname, cfg in configs.items():
                e, f, v, ae, av = evaluate(pot, cfg)
                e_plain = evaluate(plain, cfg)[0].item()
                result = group.create_group(cname)
                result["energy"] = e.item()
                result["energy_uncompressed"] = e_plain
                result["force"] = f[0]
                result["virial"] = v.reshape(3, 3)
                result["atom_energy"] = ae.reshape(-1)
                result["atom_virial"] = av.reshape(-1, 3, 3)
                print(f"  {cname:15s} E = {e.item(): .6f}  |E - E_uncompressed| = {abs(e.item() - e_plain):.1e}"
                      f"  |sum F| = {np.abs(f[0].sum(axis=0)).max():.1e}")


if __name__ == "__main__":
    main()
