# DeepMD.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://rashidrafeek.github.io/DeepMD.jl/dev/)
[![CI](https://github.com/rashidrafeek/DeepMD.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rashidrafeek/DeepMD.jl/actions/workflows/CI.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A native Julia implementation of [deepmd-kit](https://github.com/deepmodeling/deepmd-kit)
(DeePMD) machine-learning interatomic potentials. It loads `.dp` files and TensorFlow
frozen models (`.pb`, plain or compressed) and computes energies, forces and virials
through [AtomsCalculators](https://github.com/JuliaMolSim/AtomsCalculators.jl),
[Molly.jl](https://github.com/JuliaMolSim/Molly.jl) or a low-level array interface, with
no Python, PyTorch or TensorFlow required at run time. For models or features not yet
supported here, see [DeepMDPython.jl](https://github.com/rashidrafeek/DeepMDPython.jl).

## Features

- **Wide model support:** `se_e2_a`, `se_e2_r`, `se_e3`, `se_e3_tebd`, DPA-1 (`dpa1`,
  `se_atten`, `se_atten_v2`), message-passing DPA-2 (`dpa2`) and DPA-3 (`dpa3`),
  `hybrid` descriptors, DP+ZBL (`use_srtab`), `linear_ener`, `pairtab`, electronic-configuration
  type embeddings (`use_econf_tebd`), `fparam`/`aparam`, charge and spin embeddings, type
  exclusions, and pretrained multi-task models (DPA-3.1-3M, DPA-3.2-5M, DPA-3.3-1M,
  DPA-2.4-7M). DPA-4 is not supported yet.
- **Direct loading and compression:** reads `.dp` and `.pb` files directly (plain or
  compressed) and compresses models natively via `compress`, including DPA-2.
- **Accuracy:** matches deepmd-kit to about `1e-14` in `Float64` (see
  [Differences from deepmd-kit](https://rashidrafeek.github.io/DeepMD.jl/dev/guides/deepmd_kit/)
  for edge cases and conventions).
- **Performance:** hand-written analytical derivatives, multithreaded chunked CPU
  evaluation and GPU support (e.g. `CUDA.jl`'s `CuArray`) without a CUDA dependency.
- **Ecosystem integration:** implements `AtomsCalculators` for any `AtomsBase` system and
  provides a `Molly.jl` extension with unit conversion, neighbor-list caching and virials
  for barostats.
- **Training:** companion [`DeepMDTraining`](lib/DeepMDTraining/README.md) package for
  CPU fine-tuning and scratch training of dense `se_e2_a` models.

## Installation

DeepMD.jl requires Julia 1.10 or later and is not yet registered in the General registry.
Install it from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/rashidrafeek/DeepMD.jl")
```

The Molly interface loads automatically when both `Molly` and `DeepMD` are loaded.

## Quick start

### AtomsCalculators

```julia
using DeepMD, AtomsBase, AtomsCalculators, Unitful

pot = DeepPotential("model.dp")
box = ([10.0, 0, 0]u"Å", [0, 10.0, 0]u"Å", [0, 0, 10.0]u"Å")
sys = periodic_system([Atom(:O, [0.0, 0, 0]u"Å"), Atom(:H, [0.96, 0, 0]u"Å")], box)
(; energy, forces, virial) = AtomsCalculators.energy_forces_virial(sys, pot)
```

Species are matched to the model's type map by atom name, symbol or element (or through
`species=Dict(...)`). Systems must be fully periodic or fully nonperiodic.

### Molly.jl

```julia
using Molly, DeepMD

pot = DeepPotential("model.dp")
sys = System(; atoms, coords, boundary, velocities,
             atoms_data=[AtomData(element="O"), ...],
             general_inters=(pot,))
simulate!(sys, VelocityVerlet(dt=0.001u"ps"), 10_000)
```

DeepMD finds its own periodic neighbors (caching pairs within `rcut + skin`, `skin=1.0` Å
by default), supplies the virial for barostats, reuses the step's energy when Molly asks
for it after computing forces, and converts units to the system's (nm and kJ/mol by
default).

### Array interface and GPUs

For plain arrays in Å and eV (coordinates `3 × natoms`, cell vectors as columns, 1-based
type indices), use `evaluate`:

```julia
r = evaluate(coords, cell, types, pot; atomic=true)
```

To run on a GPU, pass a device array constructor such as `CuArray`:

```julia
using CUDA, DeepMD

pot = DeepPotential("model.dp"; precision=Float32, device=CuArray)
r = evaluate(coords, cell, types, pot)
```

See [Evaluating with arrays](https://rashidrafeek.github.io/DeepMD.jl/dev/guides/evaluate/)
for `fparam`, `aparam`, `charge_spin`, `load_model` and virial conventions, and
[GPUs](https://rashidrafeek.github.io/DeepMD.jl/dev/guides/performance/#GPUs) for device
details and CUDA 12 notes.

## Preparing models

- **`.dp` files** load directly (plain or compressed). Convert PyTorch `.pth` models once
  with deepmd-kit:

  ```bash
  dp convert-backend model.pth model.dp
  ```

- **TensorFlow `.pb` files** (frozen by deepmd-kit ≥ 2.2, plain or compressed) load
  directly without TensorFlow.
- **Pretrained multi-task models** (such as DPA-3.1-3M, DPA-3.2-5M, DPA-3.3-1M and
  DPA-2.4-7M on [Hugging Face](https://huggingface.co/deepmodelingcommunity)): freeze a
  branch and convert it to `.dp`:

  ```bash
  dp --pt freeze -c DPA-3.1-3M.pt -o omat24.pth --model-branch Omat24
  dp convert-backend omat24.pth omat24.dp
  ```

  These models are stored in single precision; pass `precision=Float32` to match
  deepmd-kit's speed and precision. DPA-3.3-1M and DPA-3.2-5M take charge and spin
  multiplicity via `charge_spin` and `fparam`, respectively (defaulting to `(0, 1)`).

To compress a model natively (including DPA-2, which deepmd-kit cannot export compressed
to `.dp`):

```julia
tree = compress(read_dp("model.dp"); min_nbor_dist=0.9)
write_dp("compressed.dp", tree)
pot = DeepPotential(tree)
```

See [Model files](https://rashidrafeek.github.io/DeepMD.jl/dev/guides/models/) for the
full descriptor compatibility table and format details.

## Training

CPU training of dense `se_e2_a` energy models is available in the companion
[`DeepMDTraining`](lib/DeepMDTraining/README.md) package. It supports fine-tuning,
scratch initialization, DeePMD NPY datasets, deepmd-kit's learning-rate and loss-prefactor
schedules, resumable HDF5 checkpoints and `.dp` export. See the
[Training models](https://rashidrafeek.github.io/DeepMD.jl/dev/guides/training/) guide for
usage and benchmarks.

## Performance

Forces and virials use hand-written derivatives (about 3× the cost of an energy
evaluation) and run in parallel across Julia threads (`julia -t`). On deepmd-kit's
`se_e2_a` water benchmark (6 threads), DeepMD is faster than deepmd-kit's
Python/TensorFlow interface from about 1500 atoms with the plain model and at every size
with the compressed model. On pretrained DPA-2 and DPA-3 models in `Float32`, a GTX 1070
Ti runs 6–11× faster than a 6-core laptop CPU. See the
[Performance guide](https://rashidrafeek.github.io/DeepMD.jl/dev/guides/performance/) and
[dev/benchmarks/water/README.md](dev/benchmarks/water/README.md) for full tables and
scripts.

## Documentation

The full [DeepMD.jl documentation](https://rashidrafeek.github.io/DeepMD.jl/dev/) covers:

- **Tutorials:** getting started and running molecular dynamics with Molly
- **Guides:** model files, evaluating with arrays, training models, performance,
  differences from deepmd-kit and troubleshooting
- **Reference:** public API, internals and running the test suites

## Citing

If you use DeepMD.jl in published work, please cite deepmd-kit and the papers for the
model descriptor you use, as requested by [deepmd-kit's credits](https://deepmd.rtfd.io/credits/).
The full reference list is on the [Citing](https://rashidrafeek.github.io/DeepMD.jl/dev/citing/)
page.

## License

MIT. See [LICENSE](LICENSE).
