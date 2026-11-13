# Reference fixtures

Synthetic models with random weights plus reference outputs from deepmd-kit.
Running the tests needs no Python. No upstream model data is included.

- `models/<name>.dp`: models in deepmd-kit's backend-neutral format. Each is an
  HDF5 file with a `json` attribute describing the model tree; arrays live in
  the `variable_NNNN` datasets that the tree references.
- `references.h5`: structures under `configs/<structure>` and outputs under
  `models/<model>/<structure>`.
- `models/lj_binary.dp` and `lj_reference.h5`: a small model trained on a binary
  Lennard-Jones liquid, for Molly simulations. See `lj/README.md`.
- `models/se_e2_a_tf*.pb`, `models/se_atten_tf*.pb` and `tf_reference.h5`: TensorFlow
  frozen models, se_e2_a plain and compressed, and se_atten, with deepmd-kit's `.dp`
  conversions of two of them (`models/se_e2_a_tf.dp`, `models/se_e2_a_tf_one_side.dp`).
  See [TensorFlow models](#tensorflow-models).
- `models/*_cmp.dp` and `compressed_reference.h5`: models that deepmd-kit can compress
  (`se_e2_a`, `se_e2_r`, DPA-1 and `se_atten_v2` without residual time steps, DPA-2 in
  strip mode), with the outputs of deepmd-kit's PyTorch backend compressing them (`dp --pt
  compress`, step 0.25 from 1 Å) on the structures of `references.h5`, and the files its
  NumPy backend writes when it compresses them (`models/*_cmp_dp_compressed.dp`; it cannot
  compress DPA-2). `compressed/generate.py` regenerates them, with a Python whose
  deepmd-kit has its PyTorch custom operators.
- `models/*_econf.dp` and `econf_reference.h5`: DPA-1, `se_atten_v2`, `se_e3_tebd`, DPA-2
  and DPA-3 models with type embeddings from electronic configurations
  (`use_econf_tebd`, type map `["Cu", "O", "Gd"]`), with deepmd-kit's PyTorch outputs on
  the structures of `references.h5`; `econf/generate.py` regenerates them.
- `generate_fixtures.py`: regenerates `models/<name>.dp` (except `lj_binary` and the
  TensorFlow conversions) and `references.h5`. It needs a Python with deepmd-kit >= 3.2
  and PyTorch:

  ```bash
  python generate_fixtures.py
  ```

## Models

All models use type map `["O", "H", "C"]`, rcut 4 Å, rcut_smth 0.5 Å, Float64,
residual time-step layers, and a 32-32-32 energy fitting net (16-16 for DPA-2 and DPA-3).

| Model | Descriptor |
|---|---|
| `se_e2_a` | se_e2_a, sel `[16, 28, 10]`, embedding 8-16-32, axis_neuron 4 |
| `se_e2_a_two_side` | same with `type_one_side = false`: one embedding net per type pair |
| `se_e2_r` | radial-only se_e2_r |
| `se_e3` | three-body se_e3 (se_t) |
| `dpa1` | DPA-1 (se_atten), sel 54, 2 attention layers, `tebd_input_mode = "concat"` |
| `se_atten_v2` | se_atten_v2 (strip type embedding, smooth) |
| `hybrid` | se_e2_a (4 Å) + se_e2_r (3 Å, sel `[8, 14, 6]`) |
| `se_e2_a_atom_ener` | `se_e2_a` with fitting `atom_ener = [1.0, None, -0.5]` |
| `dpa1_atom_ener` | `dpa1` with fitting `atom_ener = [None, 0.3, None]` |
| `se_e2_a_exclude` | `se_e2_a_two_side` with `exclude_types = [[0, 1]]`; the model has `pair_exclude_types = [[2, 2]]` and `atom_exclude_types = [2]` |
| `se_e2_r_exclude` | `se_e2_r` with `exclude_types = [[1, 1]]`; the fitting has `exclude_types = [1]` |
| `se_e3_exclude` | `se_e3` with `exclude_types = [[0, 2]]` |
| `dpa1_exclude` | `dpa1` with `exclude_types = [[0, 1]]`; the model has `pair_exclude_types = [[1, 2]]` |
| `se_e2_a_fparam` | `se_e2_a` whose fitting takes 2 frame and 3 atomic parameters and a 2-wide case embedding, with `atom_ener = [0.5, None, None]` |
| `dpa1_default_fparam` | `dpa1` whose fitting takes 2 frame parameters, by default `[0.3, -0.2]` |
| `se_e3_tebd` | se_e3_tebd, sel 54, embedding 2-4-8, type embedding 4, `tebd_input_mode = "concat"` |
| `se_e3_tebd_strip` | same in strip mode, smooth, with `exclude_types = [[1, 2]]` |
| `dpa1_zbl` | DP+ZBL: a DPA-1 model and the ZBL table, switched between σ = 1.0 and 1.6 Å |
| `dpa1_linear` | a linear combination of a DPA-1 model (weight 0.7) and the ZBL table (0.3) |
| `dpa2` | DPA-2: repinit (sel 54, embedding 4-8-16, concat) and 3 repformer layers (3 Å, sel 28, g1 16, g2 8) with every update, `res_avg` |
| `dpa2_three_body` | same with the three-body block (3 Å, sel 28), strip mode, `type_one_side`, `add_tebd_to_repinit_out`, `direct_dist`, `res_residual`, the convolution and self MLP inside the MLP, no attention gate, no `concat_output_tebd` |
| `dpa2_rough` | `smooth = false`, strip mode, `res_incr`, no g1 ⊗ g1 update, `exclude_types = [[0, 1]]`; the model has `pair_exclude_types = [[2, 2]]` |
| `dpa2_zbl` | DP+ZBL with a DPA-2 model (2 repformer layers) |
| `dpa3` | DPA-3: 3 repflow layers (nodes 16, edges 8 within 4 Å and sel 54, angles 6 within 3 Å and sel 28), `res_residual`, `concat_output_tebd` |
| `dpa3_compress` | as in deepmd-kit's DPA-3 examples: angle inputs compressed by splitting (rate 1, edge rate 2), edges from distances, exponential switch, `silut:3.0` |
| `dpa3_variant` | angle inputs compressed by linear maps (rate 2), 2 edge messages per node, without `optim_update` or `smooth_edge_update`, `exclude_types = [[1, 2]]`; the model has `pair_exclude_types = [[0, 0]]` and `atom_exclude_types = [2]` |
| `dpa3_dynamic` | `use_dynamic_sel` with `sel_reduce_factor = 4` |
| `dpa3_sequential` | `sequential_update` |
| `dpa3_no_angle` | `update_angle = false` |
| `dpa3_res_avg`, `dpa3_res_incr` | `res_avg` updates; `res_incr` without angle updates. Energies only (see below) |
| `dpa3_charge_spin` | the embedding of a structure's total charge and spin multiplicity (`add_chg_spin_ebd`, default `[0, 1]`), evaluated with a random charge in [-2, 2] and multiplicity in [1, 3] for each structure but `triclinic`, which takes the default; the references store each structure's `charge_spin` |

With `atom_ener`, deepmd-kit subtracts the fitting network's output for a zero descriptor:
for O and C in `se_e2_a_atom_ener`, and, as the fitting has mixed types, for all types in
`dpa1_atom_ener`. In `se_e2_a_fparam` that input keeps the parameters. The references of
`se_e2_a_fparam` hold the random parameters each structure was evaluated with (`fparam`;
`aparam`, natoms × 3); `dpa1_default_fparam` was evaluated with its default.

The ZBL table is the screened nuclear repulsion of O, H and C (Ziegler, Biersack and
Littmark's universal screening), tabulated from 0.01 to 4 Å by the generator. The
combined models' energies come from the PyTorch backend only: in deepmd-kit 3.2 the NumPy
backend leaves out each model's own output bias, or fails, and the PyTorch backend reads
linear models only under the type name `linear_ener`, which the generator writes. deepmd-kit 3.2's PyTorch models with `atom_ener` fail on every
evaluation after the first, so the generator loads them again for each one.

deepmd-kit 3.2's PyTorch backend fails to compile DPA-3 models whose update style is not
`res_residual`, so `dpa3_res_avg` and `dpa3_res_incr` have only the NumPy backend's
energies and per-atom energies; the tests check their forces against Zygote and finite
differences. It also gets the width of the compressed angle inputs wrong unless `a_dim`
is a multiple of twice `a_compress_rate` (hence `a_dim = 8` in `dpa3_variant`). For
`dpa2_rough` on `dense_overflow`, the NumPy backend's energy differs from the PyTorch
backend's by 3.5e-4 eV; DeepMDMolly agrees with the PyTorch backend.

The descriptor statistics (`davg`, `dstd`) and output biases (`bias_atom_e`,
`out_bias`) are random and nonzero so they affect the results. They keep the
structure deepmd-kit produces, which preserves rotational invariance:
`davg = [r, 0, 0, 0]` and `dstd = [r, a, a, a]`. Values vary by neighbor-type
section as well as center type, which trained models do not, to test the slot
indexing.

## Structures

| Structure | What it tests |
|---|---|
| `small_cubic` | 5 Å cell, smaller than 2 × rcut: several images of an atom are neighbors |
| `triclinic` | skewed cell; three atoms lie outside the cell |
| `large_cubic` | 11 Å cell, 106 atoms |
| `single_type` | only H present |
| `dense_overflow` | more neighbors than `sel`, so deepmd's distance sort and truncation decide the result |
| `isolated` | no neighbors at all: every neighbor slot is padding |
| `cluster` | nonperiodic (no `cell` dataset) |

## Outputs

Each `models/<model>/<structure>` group has `energy`, `force` (natoms × 3),
`virial` (3 × 3), `atom_energy`, `atom_virial` (natoms × 3 × 3) from the
PyTorch backend. `energy_dpmodel` is the same energy from the NumPy backend,
which returns NaN for forces and virials. The two energies agree to 1.4e-14 eV (except
for `dpa2_rough`, see above), and the generator checks forces against central differences
(worst error 1.3e-9 eV/Å, except for the DP+ZBL models, up to 4e-8 eV/Å with their
energies of hundreds of eV, and `dpa2`, up to 2e-6 eV/Å: there the difference quotient's
error shrinks as the square of the step, as it should, but the random-weight model's third
derivatives are large).

Units are Å, eV, eV/Å; the virial is in eV and is not divided by volume.
Arrays are stored row-major, so Julia's HDF5.jl reads them with reversed axes:
`coord` is 3 × natoms and 3 × 3 tensors come back transposed.

## TensorFlow models

`tf/generate.py` trains these models with deepmd-kit's TensorFlow backend for 300 steps on
the Lennard-Jones data (`lj/data`, from `lj/generate_data.py`) and freezes them; some are
also compressed (`dp compress -s 0.05`). All have type map `["Ar", "Kr"]`, rcut 6 Å,
rcut_smth 1 Å, embedding 4-8 (se_e3: 2-4), axis_neuron 4 and fitting 16-16 with time
steps.

| Model | Descriptor |
|---|---|
| `se_e2_a_tf` | se_e2_a, sel `[24, 24]` |
| `se_e2_a_tf_one_side` | same with `type_one_side = true` |
| `*_compressed` | the same models with tabulated embedding networks |
| `se_atten_tf` | se_atten, sel 24, 2 attention layers of width 8 with `attn_dotr`, type embedding 2-4 with biases, `set_davg_zero = false` |
| `se_atten_tf_one_side` | same with `type_one_side = true`, without `attn_dotr` and without type embedding biases |
| `se_e2_a_tf_adjusted_sel` | `se_e2_a_tf` with `set_davg_zero = true`, trained for 20 more steps from the frozen model with sel `[36, 28]` |
| `se_atten_tf_adjusted_sel` | `se_atten_tf` with `set_davg_zero = true`, trained for 20 more steps from the frozen model with sel 40 |
| `se_e2_r_tf` | se_e2_r, sel `[24, 24]`, one network per pair of types (TensorFlow's default) |
| `se_e2_r_tf_one_side` | same with `type_one_side = true` |
| `se_e3_tf` | se_e3, sel `[24, 24]` |
| `hybrid_tf` | `se_e2_a_tf`'s descriptor and se_e2_r (4 Å, sel `[12, 12]`, `type_one_side = true`) |
| `se_e2_a_tf_exclude` | `se_e2_a_tf` with `exclude_types = [[0, 1]]`, whose Ar-Kr networks the graph leaves out |
| `se_e2_r_tf_exclude` | `se_e2_r_tf_one_side` with `exclude_types = [[1, 1]]` |
| `se_e2_a_tf_fparam` | `se_e2_a_tf_one_side` with 1 frame and 2 atomic parameters (random, in the training data and in each structure's references) |
| `se_e2_a_tf_zbl` | `se_e2_a_tf` with a ZBL table (`use_srtab`), switched between σ = 3.0 and 3.6 Å |

`models/se_e2_a_tf.dp` and `models/se_e2_a_tf_one_side.dp` are deepmd-kit's own
conversions of those graphs (`dp convert-backend`). The trees `read_pb` gives, as
`write_dp` writes them, must match them, so that deepmd-kit can read the files.

The `*_adjusted_sel` models are trained on with `dp train --init-frz-model`, which keeps
the original sel in the graph (`descrpt_attr/original_sel`); deepmd-kit still divides
their descriptors by its 48 or 24 slots.

With sel 24, the se_atten models leave neighbor slots empty in `lj_frame` and `cluster`
and drop the farthest neighbors in `small_triclinic`. Without `set_davg_zero`, the empty
slots contribute to the descriptor, which tests TensorFlow's zero type embedding for them.

`tf_reference.h5` has structures under `configs/<structure>` and deepmd-kit's TensorFlow
outputs under `models/<model>/<structure>`, laid out as in `references.h5`:

| Structure | What it tests |
|---|---|
| `lj_frame` | 64 atoms of the Lennard-Jones liquid |
| `small_triclinic` | 12 random atoms in a skewed 7 Å cell; a pair 0.69 Å apart takes the compressed models beyond their tables |
| `cluster` | nonperiodic, 10 atoms |
| `close_pair` | `lj_frame` with one pair at 2.2 Å, within the tables' extrapolation range |
| `crowded` | `lj_frame` compressed to a 10 Å cell, with 10 of the 64 atoms Kr. Atoms have 51 to 61 neighbors, more than the se_e2_a models' 48 slots, and 37 to 44 of the nearest 48 are Ar. TensorFlow fills the 24 Kr slots with the nearest Kr atoms, where deepmd-kit's other backends take only the Kr among the nearest 48; this changes the slots of 51 atoms |

```bash
python tf/generate.py   # about 2 minutes per model
```

It trains only models that are missing and adds only missing references, so the committed
models stay as they are; `--retrain` makes everything again.
