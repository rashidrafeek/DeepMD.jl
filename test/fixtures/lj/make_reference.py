"""Convert the trained Lennard-Jones model to `.dp` and write reference outputs.

After training (see README.md), run from the training directory:
    python make_reference.py model.pth
which writes `../models/lj_binary.dp` and `../lj_reference.h5` next to this script:
three validation frames with their Lennard-Jones labels and the PyTorch model's
predictions, so the tests need no Python.
"""

import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
from deepmd.infer import DeepPot

HERE = Path(__file__).parent


def main(model_pth):
    dp_path = HERE.parent / "models" / "lj_binary.dp"
    dp = Path(sys.executable).parent / "dp"
    subprocess.run([str(dp), "convert-backend", model_pth, str(dp_path)], check=True)
    valid = HERE / "data" / "valid"
    types = np.loadtxt(valid / "type.raw", dtype=int)
    s = valid / "set.000"
    coord, box = np.load(s / "coord.npy"), np.load(s / "box.npy")
    labels = {k: np.load(s / f"{k}.npy") for k in ("energy", "force", "virial")}
    pot = DeepPot(model_pth)
    with h5py.File(HERE.parent / "lj_reference.h5", "w") as f:
        f.attrs["type_map"] = ["Ar", "Kr"]
        f.attrs["description"] = "binary Lennard-Jones validation frames; see lj/README.md"
        for k in range(3):
            n = len(types)
            e, force, virial = pot.eval(coord[k][None], box[k][None], types)[:3]
            g = f.create_group(f"frame_{k}")
            g["coord"] = coord[k].reshape(n, 3)
            g["cell"] = box[k].reshape(3, 3)
            g["atype"] = types
            g["energy"] = e.item()
            g["force"] = force.reshape(n, 3)
            g["virial"] = virial.reshape(3, 3)
            g["label_energy"] = labels["energy"][k]
            g["label_force"] = labels["force"][k].reshape(n, 3)
            g["label_virial"] = labels["virial"][k].reshape(3, 3)
            err = np.abs(force.reshape(n, 3) - labels["force"][k].reshape(n, 3)).max()
            print(f"frame {k}: E_model - E_label = {e.item() - labels['energy'][k]:+.2e} eV, "
                  f"max |F_model - F_label| = {err:.2e} eV/Å")


if __name__ == "__main__":
    main(sys.argv[1])
