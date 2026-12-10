# DeepMDMolly

A native Julia implementation of [deepmd-kit](https://github.com/deepmodeling/deepmd-kit)
(DeePMD) energy models. It loads models saved in deepmd-kit's `.dp` format or as
TensorFlow frozen models (`.pb`, compressed or not) and evaluates them through the
[AtomsCalculators](https://github.com/JuliaMolSim/AtomsCalculators.jl) interface or as a
[Molly](https://github.com/JuliaMolSim/Molly.jl) interaction. No Python
is needed at run time. For the Python-backed wrapper, see
[DeepMD.jl](https://github.com/rashidrafeek/DeepMD.jl).

**Status:** inference with deepmd-kit's energy models:

- descriptors `se_e2_a` (with `type_one_side` either way, compressed or not), `se_e2_r`
  and `se_e3` (also compressed, from TensorFlow), `se_e3_tebd`, DPA-1 (`dpa1`, also
  called `se_atten`) and `se_atten_v2`, also compressed, and `hybrid` combinations of
  them. From TensorFlow graphs, `se_atten` in its default `concat` mode without
  `smooth_type_embedding`;
- the message-passing descriptors DPA-2 (`dpa2`, with or without its three-body block)
  and DPA-3 (`dpa3`, including dynamic neighbor selection, sequential updates, the
  exponential switch and the embedding of a structure's charge and spin multiplicity),
  from `.dp` files; DPA-2 also compressed. Not yet: DPA-4;
- type embeddings from electronic configurations (`use_econf_tebd`);
- model compression as deepmd-kit's `dp compress` (`compress`), also for DPA-2, which
  deepmd-kit can only compress into PyTorch `.pth` files;
- energy fitting, with `atom_ener`, frame and atomic parameters (`fparam`, `aparam`,
  with `default_fparam`) and the case embedding of multi-task models;
- type exclusions: a descriptor's `exclude_types`, a model's `pair_exclude_types` and
  `atom_exclude_types`, and a fitting's `exclude_types`;
- DP+ZBL (`use_srtab`), deepmd-kit's linear combinations of models (`linear_ener`) and
  tabulated pair potentials (`pairtab`).

Results match deepmd-kit to about 1e-14 in Float64. The exception is TensorFlow
`se_atten` models with neighbors within about 0.02 Å of the cutoff: there deepmd-kit's
switch function keeps only about half its digits, and its C++ code rounds it differently,
so forces differ by up to 1e-10 eV/Å. Other descriptors and options fail to load with an
error naming them.

In DPA-1's default `concat` mode, deepmd-kit's PyTorch and NumPy backends give the empty
neighbor slots the type embedding of the structure's first atom, so the energy depends
slightly on which atom comes first. Its TensorFlow backend gives them a zero type
embedding instead. DeepMDMolly does the same as the backend the model comes from.
DPA-2's first block, a DPA-1 block, does the same.

In DPA-2 and DPA-3, each layer passes atom features to the neighbors, so an atom's energy
depends on atoms beyond the cutoff. These models are evaluated on the whole structure at
once, layer by layer. deepmd-kit's per-atom virials for them give each atom a share that
depends on the positions of the atoms whose energies it affects, with positions wrapped
into the cell; DeepMDMolly follows that convention, which costs three more backward
passes when per-atom virials are requested.

## Installation

DeepMDMolly is not registered yet. It needs Julia 1.10 or later. Install it from its
repository:

```julia
using Pkg
Pkg.add(url="https://github.com/rashidrafeek/DeepMDMolly.jl")
```

The Molly interface loads with `using Molly`.

CPU training of dense `se_e2_a` models is available through the companion
[DeepMDMollyTraining package](lib/DeepMDMollyTraining/README.md). It supports
fine-tuning, scratch initialization, DeePMD NPY datasets, deepmd-kit's
learning-rate and loss-prefactor schedules, resumable optimization and export to
`.dp` for use with this evaluator and deepmd-kit.

## Models

- **`.dp`**: deepmd-kit's backend-neutral format. Convert a PyTorch model with

  ```bash
  dp convert-backend model.pth model.dp
  ```

  Compressed `.dp` files (`dp --dp compress`) load directly. `compress` compresses a
  model itself, DPA-2 included:

  ```julia
  tree = compress(read_dp("model.dp"); min_nbor_dist=0.9)   # closest distance in the training data
  pot = DeepPotential(tree)
  write_dp("compressed.dp", tree)
  ```

  In DP+ZBL and other linear models, each model's energy includes its own output bias,
  as in deepmd-kit's PyTorch backend; deepmd-kit 3.2's NumPy backend leaves those out.

- **`.pb`**: TensorFlow frozen models, read directly (no TensorFlow needed), including
  models compressed with `dp compress`. Their embedding networks are tables, which
  DeepMDMolly evaluates as deepmd-kit does. The graph must embed its training script,
  as graphs frozen by deepmd-kit 2.2 and 3.x do. `read_pb` returns the model tree;
  `write_dp(path, read_pb("model.pb"))` saves an uncompressed se_e2_a model as a `.dp`
  file that deepmd-kit can use too. (deepmd-kit's own `dp convert-backend` drops a
  compressed model's tables, leaving a `.dp` without embedding networks.) A TensorFlow
  `se_atten` model's tree describes TensorFlow's version of the descriptor, which only
  DeepMDMolly reads. Models whose `sel` was changed after training (`dp train
  --init-frz-model` with another `sel`) are read too; as in deepmd-kit, their descriptor
  is still divided by the original number of neighbor slots, which deepmd-kit's other
  backends cannot represent.

  A few TensorFlow models evaluate differently in deepmd-kit's other backends, so their
  trees are DeepMDMolly's own: `se_e2_r` with one network per pair of types (deepmd-kit's
  PyTorch backend only has one per neighbor type) and DP+ZBL, whose pair table takes the
  descriptor's neighbor list. TensorFlow's DP+ZBL splits each pair's virial from the table
  between its two atoms; DeepMDMolly gives it to the neighbor, as for the network, so
  per-atom virials differ while their sum agrees. With `exclude_types`, TensorFlow empties
  the whole section of an excluded neighbor type, empty slots included, where the other
  backends only remove real neighbors; this matters when `davg` is not zero.

  deepmd-kit's backends select neighbors differently when an atom has more neighbors of
  one type than `sel` allows. TensorFlow then still fills the other types' slots with
  their nearest neighbors; the other backends fill them only from the atom's nearest
  `sum(sel)` neighbors of any type. DeepMDMolly follows the backend of the file. For such
  atoms, a `.dp` file made from a `.pb` (with `write_dp` or `dp convert-backend`) gives
  different results from the `.pb`, in deepmd-kit as in DeepMDMolly.

### Pretrained models

deepmd-kit's pretrained models, such as DPA-3.1-3M, DPA-3.2-5M, DPA-3.3-1M and DPA-2.4-7M
on [Hugging Face](https://huggingface.co/deepmodelingcommunity), are multi-task models
with one fitting network (branch) per training dataset. Freeze the branch for your
system with deepmd-kit (`dp --pt show DPA-3.1-3M.pt model-branch` lists them) and
convert it:

```bash
dp --pt freeze -c DPA-3.1-3M.pt -o omat24.pth --model-branch Omat24
dp convert-backend omat24.pth omat24.dp
```

The `.dp` file loads like any other model, with all 118 elements in its type map.
These models are stored in single precision, which deepmd-kit evaluates them in;
`DeepPotential` evaluates them in Float64 unless given `precision=Float32`. DPA-3.2-5M
takes a structure's total charge and spin multiplicity as frame parameters,
`fparam=[charge, multiplicity]`, and DPA-3.3-1M as `charge_spin=(charge, multiplicity)`;
both default to a neutral singlet, `(0, 1)`.

`precision=Float32` makes them 1.6 to 1.9 times faster, with less memory. Memory limits
the system size: the DPA-3 models keep every layer's features for the forces, about
0.2 MB per atom and layer in single precision. On a laptop (6 threads, 4.5 GB), the largest
SrTiO₃ supercells that fit took, per force evaluation in single precision, 49 s for 2560
atoms with DPA-3.3-1M, 32 s for 1080 atoms with DPA-3.1-3M, 21 s for 625 atoms with
DPA-3.2-5M and 49 s for 3645 atoms with DPA-2.4-7M (2.1 GB). deepmd-kit 3.2's PyTorch
backend, on the same machine, ran out of memory at 320, 135, 40 and 625 atoms.

## Usage

### AtomsCalculators

```julia
using DeepMDMolly, AtomsBase, AtomsCalculators, Unitful

pot = DeepPotential("model.dp")
box = ([10.0, 0, 0]u"Å", [0, 10.0, 0]u"Å", [0, 0, 10.0]u"Å")
sys = periodic_system([Atom(:O, [0.0, 0, 0]u"Å"), Atom(:H, [0.96, 0, 0]u"Å")], box)
(; energy, forces, virial) = AtomsCalculators.energy_forces_virial(sys, pot)
```

Species are matched to the model's type map by their symbols. Systems must be fully
periodic or fully nonperiodic.

### Molly

```julia
using Molly, DeepMDMolly

pot = DeepPotential("model.dp")
sys = System(; atoms, coords, boundary, velocities,
             atoms_data=[AtomData(element="O"), ...],   # elements from the type map
             general_inters=(pot,))
simulate!(sys, VelocityVerlet(dt=0.001u"ps"), 10_000)
```

- `atoms_data` must give each atom an element in the model's type map.
- The potential finds its own neighbors, including all periodic images within the cutoff,
  so Molly needs no neighbor finder for it. Candidate neighbors within `rcut + skin` are
  reused until an atom moves more than `skin / 2` or the box changes
  (`DeepPotential(path; skin=1.0)`, in Å).
- The virial is provided, so the Berendsen, C-rescale and Monte Carlo barostats work.
- Within a step, the energy computed with the forces is reused when Molly asks for the
  energy of the same coordinates (for loggers and barostats). Calls outside a simulation
  always evaluate the model.
- Units are converted to the system's (nm and kJ/mol by default). Unitless systems are
  taken to be in nm and kJ/mol, as elsewhere in Molly.

### Lower level

```julia
r = evaluate(coords, cell, types, pot; atomic=true)
```

This mirrors deepmd-kit's `DeepPot.eval`, in Å and eV. `coords` is 3 × natoms, `cell` has
the lattice vectors as columns (or is `nothing`), and `types` are 1-based indices into the
type map. It returns the energy, forces, virial, and with `atomic = true` per-atom
energies and virials.

Models with frame or atomic parameters take them as `fparam` (a vector) and `aparam` (one
column per atom): `evaluate(coords, cell, types, pot; fparam, aparam)`. The AtomsCalculators
functions take the same keywords, and `DeepPotential(path; fparam, aparam)` sets them for
calls without them, such as Molly's. Without `fparam`, a model's `default_fparam` is used.

Virials follow Molly and AtomsCalculators, `W = Σ r ⊗ f`. deepmd-kit stores the
transpose: the total virial is symmetric, but per-atom virials are not.

`load_model(path)` returns the model as a Lux layer with its parameters and state,
`(model, ps, st)`. `DeepPotential(model, ps, st)` evaluates them; changes to `ps` or `st`
take effect on the next evaluation.

### GPUs

```julia
using CUDA, DeepMDMolly

pot = DeepPotential("model.dp"; precision=Float32, device=CuArray)
r = evaluate(coords, cell, types, pot)
```

`device` is a function that moves a CPU array to the device and keeps its element type,
such as `CuArray`. The parameters move once, when the potential is made. Each evaluation
finds the neighbors on the CPU, runs the model and its derivative on the device, and sums
the forces and virial on the CPU, so results come back as CPU arrays and the potential
works in Molly and AtomsCalculators as on the CPU. Use `precision=Float32` on consumer
GPUs, which are slow in double precision; Float64 works too.

Every model type runs on the device with its hand-written derivative, on large chunks of
atoms, so memory use stays close to what the features need. Compressed (tabulated)
embedding networks and DP+ZBL's pair table are evaluated on the CPU.

On a GTX 1070 Ti (8 GB, Float32), a force evaluation of an SrTiO₃ supercell took:

| Model | 625 atoms | 1080 atoms | 2560 atoms | Largest that fit |
|---|---|---|---|---|
| DPA-3.3-1M | 0.84 s | 1.6 s | 4.6 s | 3645 atoms, 7.1 s |
| DPA-3.1-3M | 2.5 s | 4.6 s | 13.9 s | 2560 atoms |
| DPA-3.2-5M | 3.6 s | 7.5 s | | 1715 atoms, 13.7 s |
| DPA-2.4-7M | 0.67 s | 1.1 s | 3.3 s | 3645 atoms, 4.4 s (largest tried) |

That is 6 to 11 times faster than the laptop CPU figures above. Pascal and older GPUs need
CUDA 12: CUDA 13 dropped them, so after `using CUDA`, run
`CUDA.set_runtime_version!(v"12.9")` once in the environment and restart Julia.

## Derivatives and performance

Forces and virials come from hand-written derivatives of the model. The default
`backend=nothing` uses them, and a force evaluation costs about 3× an energy
evaluation. Atoms are processed in chunks that run in parallel on Julia's threads (start
Julia with `-t`). With more than one thread, BLAS runs on a single thread during an
evaluation, and its thread count is restored afterwards.

For a 2862-atom system with a small se_e2_a model (sel 54, embedding 8-16-32), forces take
about 280 ms on 1 thread and 120 ms on 6 (`dev/benchmarks/scaling.jl`). DPA-1's attention
costs more: the small `dpa1` test model (sel 54, two attention layers) takes about 3.1 s
and 1.4 s on the same system (`scaling.jl dpa1`).

On deepmd-kit's se_e2_a water example with 12288 atoms, a force evaluation takes 3.9 s on
6 threads, against 7.1 s with deepmd-kit's Python interface (TensorFlow); for the
compressed model, 0.93 s against 3.0 s. DeepMDMolly is faster from 1536 atoms on, and for
the compressed model at every size; for 192 atoms with the plain model it is 1.5 to 1.9
times slower. See [dev/benchmarks/water](dev/benchmarks/water/README.md) for the full
comparison; `run.py` there repeats it from scratch and records the results.

A DifferentiationInterface backend can be used instead, e.g. `backend=AutoZygote()` after
`using Zygote`. Two known issues:
- On Julia 1.13, Zygote fails on this package's code once Molly is loaded (the trigger is
  Distributions, a Molly dependency). Keep the default backend with Molly.
- Enzyme needs runtime activity:
  `AutoEnzyme(; mode=Enzyme.set_runtime_activity(Enzyme.Reverse))`.

## Tests

From a clone of the repository:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

`test/fixtures` holds models with random weights, a small trained model and small
TensorFlow models (plain and compressed), with reference outputs from deepmd-kit, so the
tests need no Python. One test reruns the fixture comparison on 4 threads in a
subprocess. The tests take about 17 minutes on a laptop, mostly compiling. With the
environment variable `DEEPMDMOLLY_EXTENDED_TESTS=true`, checks that mostly repeat others
run too (Zygote on more message-passing models, every model through an AD backend, every
model on 4 threads), for about 2 minutes more. Enzyme takes minutes to install and
compile, so it is not a test dependency; its tests run separately, in a temporary
environment that the script makes:

```bash
julia test/enzyme.jl
```

On a machine with an NVIDIA GPU, `julia --project=test/gpu test/gpu/runtests.jl` runs
every fixture model on the GPU, in double precision against deepmd-kit's references and in
single precision. CI has no GPU, so these tests run only by hand.

Regenerating the fixtures needs deepmd-kit; see
[test/fixtures/README.md](test/fixtures/README.md).

## Citing

The models come from deepmd-kit. If you use them, please cite the papers that
[deepmd-kit's credits](https://deepmd.rtfd.io/credits/) ask for:

- deepmd-kit:
  - H. Wang, L. Zhang, J. Han and W. E, "DeePMD-kit: A deep learning package for many-body
    potential energy representation and molecular dynamics", *Comput. Phys. Commun.*
    **228**, 178–184 (2018), [doi:10.1016/j.cpc.2018.03.016](https://doi.org/10.1016/j.cpc.2018.03.016).
  - J. Zeng et al., "DeePMD-kit v2: A software package for deep potential models",
    *J. Chem. Phys.* **159**, 054801 (2023), [doi:10.1063/5.0155600](https://doi.org/10.1063/5.0155600).
  - J. Zeng et al., "DeePMD-kit v3: A multiple-backend framework for machine learning
    potentials", *J. Chem. Theory Comput.* **21**, 4375–4385 (2025),
    [doi:10.1021/acs.jctc.5c00340](https://doi.org/10.1021/acs.jctc.5c00340).
- `se_e2_a` and DPA-1 (DeepPot-SE): L. Zhang, J. Han, H. Wang, W. A. Saidi, R. Car and
  W. E, "End-to-end symmetry preserving inter-atomic potential energy model for finite and
  extended systems", *Advances in Neural Information Processing Systems 31*, 4436–4446
  (2018), [doi:10.5555/3327345.3327356](https://dl.acm.org/doi/10.5555/3327345.3327356).
- DPA-1 (`dpa1`, `se_atten`, `se_atten_v2`): D. Zhang, H. Bi, F.-Z. Dai, W. Jiang, X. Liu,
  L. Zhang and H. Wang, "Pretraining of attention-based deep learning potential model for
  molecular simulation", *npj Comput. Mater.* **10**, 94 (2024),
  [doi:10.1038/s41524-024-01278-7](https://doi.org/10.1038/s41524-024-01278-7).
- DPA-2 (`dpa2`): D. Zhang et al., "DPA-2: a large atomic model as a multi-task learner",
  *npj Comput. Mater.* **10**, 293 (2024),
  [doi:10.1038/s41524-024-01493-2](https://doi.org/10.1038/s41524-024-01493-2).
- DPA-3 (`dpa3`): D. Zhang et al., "A Graph Neural Network for the Era of Large Atomistic
  Models", *npj Comput. Mater.* (2026),
  [doi:10.1038/s41524-026-02146-2](https://doi.org/10.1038/s41524-026-02146-2).

## License

MIT. See [LICENSE](LICENSE).
