# Model files

DeepMD evaluates models trained with
[deepmd-kit](https://github.com/deepmodeling/deepmd-kit). This page explains which files it
reads, which models it supports, and how to look inside a model file.

## What a model contains

A DeePMD energy model has:

- a **type map**, the names of the atom types (usually chemical elements) in the order
  the model numbers them;
- a **descriptor**, which turns each atom's neighbors within the cutoff radius `rcut` into
  a vector of numbers. Most descriptors keep a fixed number of neighbor slots, `sel`
  (per neighbor type, or in total), and ignore neighbors beyond them;
- a **fitting network**, which maps each atom's descriptor to its energy;
- the statistics and biases fixed during training.

## File formats

| File | Made by | Loads in DeepMD |
|:-----|:--------|:---------------------|
| `.dp` | `dp convert-backend` (deepmd-kit ≥ 3), and `dp --dp compress` | directly, compressed or not |
| `.pb` | `dp freeze`, and `dp compress` (TensorFlow backend) | directly, compressed or not |
| `.pth` | `dp --pt freeze` (PyTorch backend) | after converting to `.dp` |

All of them load the same way:

```julia
pot = DeepPotential("model.dp")    # or "model.pb"
```

### `.dp`: deepmd-kit's backend-neutral format

deepmd-kit 3 can convert a model between its backends; the `.dp` file is the format of
its NumPy backend, an HDF5 file holding the model's description and weights. Convert a
PyTorch model with:

```bash
dp convert-backend model.pth model.dp
```

This needs a Python with deepmd-kit 3 installed, but only once; DeepMD then uses the
`.dp` file on its own.

### `.pb`: TensorFlow frozen models

Models trained with deepmd-kit's TensorFlow backend (the only backend before deepmd-kit
3) are frozen into `.pb` files. DeepMD reads these directly, without TensorFlow.
The file must contain its training input, as files frozen by deepmd-kit 2.2 and later do;
older ones fail with an error saying so.

*Compressed* models, made by `dp compress`, replace the embedding networks by tables of
polynomials, which are faster to evaluate. DeepMD evaluates the tables as deepmd-kit
does. Load compressed models from the `.pb` file: `dp convert-backend` drops the tables
and leaves a `.dp` file without embedding networks.

## Supported models

DeepMD supports deepmd-kit's **energy models** (`ener`). Models that predict other
properties (dipoles, polarizabilities, densities of states), models of magnetic spins
(deepmd-kit's `spin` models) and DPA-4 are not supported yet. A model with an unsupported
feature fails to load with an error that names it.

| Descriptor | Description | `.dp` | `.pb` | Compression |
|:-----------|:------------|:-----:|:-----:|:-----------:|
| `se_e2_a` | two-body embedding of radial and angular information (DeepPot-SE) | ✓ | ✓ | `.dp`, `.pb`, [`compress`](@ref) |
| `se_e2_r` | two-body embedding of radial information only | ✓ | ✓ | `.dp`, `.pb`, [`compress`](@ref) |
| `se_e3` | three-body embedding of angles | ✓ | ✓ | `.pb` |
| `se_e3_tebd` | `se_e3` with type embedding | ✓ | — | — |
| `dpa1`, `se_atten`, `se_atten_v2` | DPA-1: attention over neighbors, with type embedding | ✓ | `se_atten` (see below) | `.dp`, [`compress`](@ref) (strip mode) |
| `dpa2` | DPA-2: a DPA-1 block, an optional three-body block, and repformer layers that pass messages between neighbors | ✓ | — | [`compress`](@ref) (repinit, strip mode) |
| `dpa3` | DPA-3: repflow layers that update atom, pair and angle features | ✓ | — | — |
| `hybrid` | a combination of the above | ✓ | of `se_e2_a`, `se_e2_r` and `se_e3` | per sub-descriptor |

Compressed `.dp` files from deepmd-kit (`dp --dp compress`) load directly for `se_e2_a`,
`se_e2_r`, DPA-1 and `se_atten_v2`; compressed `.pb` files from `dp compress` load
directly for `se_e2_a`, `se_e2_r` and `se_e3`. deepmd-kit cannot write compressed DPA-2
models as `.dp` files (its PyTorch backend keeps the tables inside `.pth`), so compress
those with DeepMD's [`compress`](@ref) instead; see [Compressing models](@ref).
`se_e3_tebd` and DPA-3 cannot be compressed. From TensorFlow,
`se_atten` is supported in its default `concat` mode, without `smooth_type_embedding`,
`attn_mask` or `exclude_types`. DPA-3 models may use dynamic neighbor selection
(`use_dynamic_sel`), sequential updates, the exponential switch function, and an
embedding of the structure's total charge and spin multiplicity (`add_chg_spin_ebd`; see
[Total charge and spin](@ref)). The type embeddings of DPA-1, `se_e3_tebd`, DPA-2 and
DPA-3 may be computed from each element's electron configuration (`use_econf_tebd`); the
type map must then name elements.

DPA-2 and DPA-3 are *message-passing* models: each layer passes features between
neighboring atoms, so an atom's energy depends on atoms beyond the cutoff. DeepMD
evaluates them on the whole structure at once, layer by layer, while the other models
compute each atom's energy from its own neighbors alone. They are used the same way,
in Molly simulations too; only their per-atom virials cost more (see
[Per-atom energies and virials](@ref)).

Also supported:

- energy fittings with per-type atomic energies (`atom_ener`), frame parameters
  (`fparam`, with `default_fparam`) and atomic parameters (`aparam`), and the case
  embedding of multi-task models; see [Frame and atomic parameters](@ref);
- type exclusions: a descriptor's `exclude_types`, a model's `pair_exclude_types` and
  `atom_exclude_types`, and a fitting's `exclude_types`;
- DP+ZBL models (`use_srtab` in TensorFlow), which blend the network with a tabulated
  short-range repulsion; linear combinations of models (`linear_ener`); and tabulated
  pair potentials (`pairtab`).

## Pretrained models

deepmd-kit's developers publish large *pretrained* models, trained on many datasets at
once and covering the whole periodic table, such as DPA-3.1-3M, DPA-3.2-5M, DPA-3.3-1M and
DPA-2.4-7M on [Hugging Face](https://huggingface.co/deepmodelingcommunity). They are a
starting point when no model has been trained for your system.

They are *multi-task* models: one descriptor shared by several fitting networks, called
*branches*, one for each training dataset (`Omat24`, for example, was trained on the
OMat24 dataset of inorganic materials). They come as PyTorch checkpoints (`.pt`). To use
one, freeze the branch for your system and convert it to `.dp`, with deepmd-kit:

```bash
dp --pt show DPA-3.1-3M.pt model-branch                               # list the branches
dp --pt freeze -c DPA-3.1-3M.pt -o omat24.pth --model-branch Omat24
dp convert-backend omat24.pth omat24.dp
```

The `.dp` file loads like any other model, with all 118 elements in its type map:

```julia
pot = DeepPotential("omat24.dp")
```

These models are stored in single precision, and deepmd-kit evaluates them in single
precision. DeepMD evaluates them in double precision unless given `precision=Float32`
(see [Precision](@ref)), so expect differences from deepmd-kit at the level of
single-precision rounding.

Some of them take the structure's total charge and spin multiplicity: DPA-3.3-1M as
`charge_spin=(charge, multiplicity)`, and DPA-3.2-5M as frame parameters,
`fparam=[charge, multiplicity]`. Both default to a neutral singlet, `(0, 1)`; see
[Total charge and spin](@ref).

See [Performance](@ref) for CPU and GPU timings and memory requirements of these models.

## Precision

Models are evaluated in double precision (`Float64`) by default, whatever precision they
were trained in. To evaluate in single precision instead:

```julia
pot = DeepPotential("model.dp"; precision=Float32)
```

Displacements are still computed from double-precision coordinates and cell vectors, so
single precision loses no accuracy far from the origin. On pretrained DPA-2 and DPA-3
models, `precision=Float32` is about 1.6 to 1.9 times faster and uses less memory than
`Float64`; see [Performance](@ref).

## Looking inside a model file

For an already-loaded [`DeepPotential`](@ref), `DeepMD.type_map(pot)` and
`DeepMD.cutoff(pot)` return the type map and cutoff radius directly.

[`read_dp`](@ref) and [`read_pb`](@ref) return a model's description as a nested
dictionary, the same for both formats. This is useful to check a model's type map,
cutoff and descriptor before using it:

```@example models
using DeepMD

tree = read_dp(pkgdir(DeepMD, "test", "fixtures", "models", "lj_binary.dp"))
model = tree["model"]
model["type_map"]
```

```@example models
descriptor = model["descriptor"]
descriptor["type"], descriptor["rcut"], descriptor["sel"]
```

For a TensorFlow model, here a compressed one:

```@example models
tree = read_pb(pkgdir(DeepMD, "test", "fixtures", "models", "se_e2_a_tf_compressed.pb"))
tree["model"]["descriptor"]["type"]
```

The training input of a TensorFlow model is under `tree["model_def_script"]`.

## Compressing models

deepmd-kit's model compression replaces each embedding network that takes one number (the
neighbor's scaled inverse distance) by tables of polynomials, which are faster to
evaluate. [`compress`](@ref) does this to a model description, as deepmd-kit does, for
`se_e2_a`, `se_e2_r`, DPA-1 and `se_atten_v2` in strip mode, and DPA-2 (its repinit
block, in strip mode):

```julia
tree = compress(read_dp("model.dp"); min_nbor_dist=0.9)
pot = DeepPotential(tree)
write_dp("compressed.dp", tree)    # deepmd-kit's NumPy backend can read it too
```

The tables cover neighbors from `min_nbor_dist`, the closest distance between two atoms in
the training data, out to the cutoff; closer neighbors use coarser tables, and beyond those
the outputs continue linearly. deepmd-kit records the distance in models it trained
(PyTorch models converted with `dp convert-backend` keep it), and `compress` uses that
when `min_nbor_dist` is not given; otherwise compute it from the training data.
Compressed models agree with deepmd-kit's compressed models and differ from the original
by the tables' error, typically 1e-7 eV per atom or less. Unlike deepmd-kit,
[`compress`](@ref) also tabulates networks with `resnet_dt` and any supported activation
function. DPA-1 and `se_atten_v2` models
with attention layers are not changed (deepmd-kit only precomputes their type
embeddings).

## Converting a `.pb` model to `.dp`

[`write_dp`](@ref) writes a model description back to a `.dp` file:

```julia
write_dp("model.dp", read_pb("model.pb"))
```

For an uncompressed `se_e2_a` model, deepmd-kit can use the result too. Other models'
descriptions can describe the TensorFlow version of the model, which differs slightly
from deepmd-kit's other backends; only DeepMD reads them correctly. See
[Differences from deepmd-kit](@ref) for the details.
