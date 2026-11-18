"""Independent PyTorch evaluation of a Julia-exported model.

Called by deployment.jl when DEEPMDMOLLY_TRAINING_PYTHON names a Python
environment with deepmd-kit, PyTorch and NumPy.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from deepmd.dpmodel.utils.serialization import load_dp_model
from deepmd.infer import DeepPot
from deepmd.pt.utils.serialization import deserialize_to_file
from deepmd.dpmodel.descriptor.base_descriptor import BaseDescriptor
from deepmd.dpmodel.utils.env_mat_stat import EnvMatStatSe

model_path, input_path, output_path = sys.argv[1:]
data = np.load(input_path)
tree = load_dp_model(model_path)
with tempfile.TemporaryDirectory() as tmp:
    pt_path = str(Path(tmp) / "model.pth")
    deserialize_to_file(pt_path, tree)
    pot = DeepPot(pt_path)
    box = data["box"] if "box" in data else None
    energy, force, virial = pot.eval(
        data["coord"], box, data["types"].astype(int)
    )[:3]
    stats = {}
    if "statistics" in data:
        descriptor = BaseDescriptor.deserialize(tree["model"]["descriptor"])
        stat = EnvMatStatSe(descriptor)
        sample = {"coord": data["coord"],
                  "atype": np.tile(data["types"].astype(int), (len(data["coord"]), 1))}
        if box is not None:
            sample["box"] = box
        stat.load_or_compute_stats([sample])
        mean, std = stat()
        stats = {"mean": mean, "std": std}
    np.savez(output_path, energy=energy, force=force, virial=virial, **stats)
