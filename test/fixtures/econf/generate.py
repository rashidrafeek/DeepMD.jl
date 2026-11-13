"""Models whose type embeddings come from electronic configurations (`use_econf_tebd`),
with deepmd-kit reference outputs.

Builds small random-weight DPA-1, se_atten_v2, se_e3_tebd, DPA-2 and DPA-3 models with
`use_econf_tebd` and type map ["Cu", "O", "Gd"] (copper and gadolinium have irregular
configurations), writes them to ../models/<name>.dp, and adds deepmd-kit's PyTorch
outputs on the structures of ../references.h5 to ../econf_reference.h5.

Run with a Python that has deepmd-kit >= 3.2 and PyTorch:
    python generate.py
"""

import datetime
import json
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
from generate_fixtures import (  # noqa: E402
    FITTING_SMALL, REPFLOW, REPFORMER, REPINIT, evaluate, set_statistics,
)

TYPE_MAP = ["Cu", "O", "Gd"]
RCUT, RCUT_SMTH = 4.0, 0.5
ECONF = {"use_econf_tebd": True}
DPA1 = {"type": "dpa1", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": 54, "neuron": [4, 8], "axis_neuron": 4,
        "tebd_dim": 8, "attn": 8, "attn_layer": 1, "resnet_dt": True, "seed": 1, **ECONF}
MODELS = {
    "dpa1_econf": DPA1,
    "se_atten_v2_econf": {**DPA1, "type": "se_atten_v2", "type_one_side": True, "seed": 2},
    "se_e3_tebd_econf": {"type": "se_e3_tebd", "rcut": RCUT, "rcut_smth": RCUT_SMTH, "sel": 54, "neuron": [2, 4],
                         "tebd_dim": 4, "set_davg_zero": False, "seed": 3, **ECONF},
    "dpa2_econf": {"type": "dpa2", "repinit": {**REPINIT, "neuron": [4, 8]}, "repformer": {**REPFORMER, "nlayers": 1},
                   "seed": 4, **ECONF},
    "dpa3_econf": {"type": "dpa3", "repflow": {**REPFLOW, "nlayers": 2}, "seed": 5, **ECONF},
}


def main():
    rng = np.random.default_rng(20261114)
    with h5py.File(FIXTURES / "references.h5") as f:
        configs = {name: {"coord": g["coord"][()], "atype": g["atype"][()],
                          "cell": g["cell"][()] if "cell" in g else None}
                   for name, g in f["configs"].items()}

    with h5py.File(FIXTURES / "econf_reference.h5", "w") as out, tempfile.TemporaryDirectory() as tmp:
        out.attrs["deepmd_version"] = deepmd_version
        out.attrs["generated"] = str(datetime.datetime.now(tz=datetime.timezone.utc))
        out.attrs["structures"] = "the configurations of references.h5"
        out.attrs["type_map"] = json.dumps(TYPE_MAP)
        for name, descriptor in MODELS.items():
            config = {"type_map": TYPE_MAP, "descriptor": descriptor, "fitting_net": FITTING_SMALL}
            serialized = get_model(json.loads(json.dumps(config))).serialize()
            set_statistics(rng, serialized)
            dp_path = FIXTURES / "models" / f"{name}.dp"
            save_dp_model(str(dp_path), {"model": serialized, "backend": "dpmodel", "model_def_script": config})
            pth = Path(tmp) / f"{name}.pth"
            deserialize_to_file(str(pth), load_dp_model(str(dp_path)))
            pot, pot_dp = DeepPot(str(pth)), DeepPot(str(dp_path))
            group = out.create_group(f"models/{name}")
            group.attrs["file"] = f"models/{name}.dp"
            group.attrs["config"] = json.dumps(config)
            print(f"\n{name} ({dp_path.stat().st_size // 1024} KiB)")
            for cname, cfg in configs.items():
                e, f, v, ae, av = evaluate(pot, cfg)
                e_dp = evaluate(pot_dp, cfg)[0].item()
                result = group.create_group(cname)
                result["energy"] = e.item()
                result["energy_dpmodel"] = e_dp
                result["force"] = f[0]
                result["virial"] = v.reshape(3, 3)
                result["atom_energy"] = ae.reshape(-1)
                result["atom_virial"] = av.reshape(-1, 3, 3)
                print(f"  {cname:15s} E = {e.item(): .6f}  |E_pt - E_dpmodel| = {abs(e.item() - e_dp):.1e}")


if __name__ == "__main__":
    main()
