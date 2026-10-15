# Trained Lennard-Jones model

A small se_e2_a model trained with deepmd-kit on a binary Lennard-Jones liquid. Molly
simulations need a model with physical dynamics, which the random-weight fixtures don't
have. The outputs are `../models/lj_binary.dp` and `../lj_reference.h5`.

- `generate_data.py`: Ar/Kr Lennard-Jones (Lorentz-Berthelot mixing, switched off between
  5 and 6 Å). It samples 64 atoms by Langevin dynamics at 60-180 K and three densities,
  and writes 600 labeled frames in `deepmd/npy` format under `data/`. That directory is
  not committed.
- `input.json`: deepmd-kit training input. se_e2_a with rcut 6 Å, sel `[24, 24]`,
  embedding 8-16-32 without time steps, fitting 32-32-32; 20000 steps.
- `make_reference.py`: converts the frozen model to `.dp` and evaluates three validation
  frames with the PyTorch model.

To regenerate, using the `dpmolly` environment (deepmd-kit 3.2 with PyTorch):

```bash
PY=~/micromamba/envs/dpmolly/bin
$PY/python generate_data.py
$PY/dp --pt train input.json          # about 12 minutes on 4 CPU threads
$PY/dp --pt freeze -o model.pth
PATH=$PY:$PATH $PY/python make_reference.py model.pth
```

The model fits its validation data to 2e-4 eV per atom in energy and 4e-3 eV/Å in
force (RMSE). On the reference frames, its total energies are within 1.5e-2 eV of the
Lennard-Jones labels.

`lj_reference.h5` has groups `frame_0` to `frame_2`. Each holds `coord`, `cell`, `atype`
(0-based into `["Ar", "Kr"]`), the PyTorch model's `energy`, `force` and `virial`, and
the Lennard-Jones `label_*` values. As with `references.h5`, HDF5.jl reads the arrays
with reversed axes.
