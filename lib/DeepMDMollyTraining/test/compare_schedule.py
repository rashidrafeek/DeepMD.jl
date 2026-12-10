"""deepmd-kit's learning rate and energy loss for fixed predictions and labels.

Called by schedules.jl when DEEPMDMOLLY_TRAINING_PYTHON names a Python
environment with deepmd-kit, PyTorch and NumPy. The "model" returns the
supplied predictions, so only the schedule and the loss reduction are tested.
"""
import sys

import numpy as np
import torch
from deepmd.dpmodel.utils.learning_rate import LearningRateExp
from deepmd.pt.loss.ener import EnergyStdLoss

input_path, output_path = sys.argv[1:]
data = np.load(input_path)
start_lr, stop_lr, decay_steps, num_steps = data["learning_rate"]
lr = LearningRateExp(start_lr=start_lr, stop_lr=stop_lr,
                     decay_steps=int(decay_steps), num_steps=int(num_steps))
names = ["start_pref_e", "limit_pref_e", "start_pref_f", "limit_pref_f",
         "start_pref_v", "limit_pref_v"]
prefactors = dict(zip(names, map(float, data["prefactors"])))
steps = data["steps"].astype(int)
rates = np.array([lr.value(int(s)) for s in steps])

loss_fn = EnergyStdLoss(starter_learning_rate=lr.start_lr, **prefactors)
t = lambda name: torch.tensor(data[name], dtype=torch.float64)
pred = {"energy": t("energy_pred"), "force": t("force_pred"), "virial": t("virial_pred")}
label = {"energy": t("energy_label"), "force": t("force_label"),
         "virial": t("virial_label"), "find_energy": 1.0, "find_force": 1.0,
         "find_virial": 1.0}
natoms = data["force_pred"].shape[1] // 3
atype = torch.zeros(1, natoms, dtype=torch.long)
losses = []
for rate in rates:
    _, loss, _ = loss_fn({"atype": atype}, lambda **_: dict(pred), label, natoms, rate)
    losses.append(loss.item())
np.savez(output_path, rates=rates, losses=np.array(losses))
