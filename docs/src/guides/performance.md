# Performance

## Threads

DeepMD splits the atoms into chunks and evaluates them in parallel on Julia's
threads (for the message-passing models DPA-2 and DPA-3, one layer at a time). Julia uses
one thread unless started with more:

```bash
julia -t 6        # 6 threads
julia -t auto     # one thread per hardware thread of the CPU
```

or by setting the environment variable `JULIA_NUM_THREADS`. `Threads.nthreads()` shows
the number in use. A thread per physical core is a good start; on CPUs with two hardware
threads per core, `auto` gives twice that, which usually doesn't make it faster.

With more than one thread, BLAS (the linear algebra library) runs on a single thread
during an evaluation, as the parallelism comes from the chunks; its thread count is
restored when the last running evaluation finishes. The setting is global, so other code
running at the same time also sees BLAS on one thread.

A [`DeepPotential`](@ref) can be called from several tasks at once. Only the update of its
neighbor candidates (below) runs one call at a time, and the candidates are those of the
last structure, so calls on different structures search again each time. To evaluate
several structures at once, give each its own potential.

On the CPU, each worker task reuses temporary arrays through a `DeepMD.Workspace` to
reduce garbage collection, and `se_e2_a` evaluates identical padded neighbor slots once
per distinct input instead of repeating the embedding network on every empty slot.

## Neighbor lists

Every evaluation needs each atom's neighbors within the cutoff. To find them faster, the
potential keeps the pairs of atoms within `rcut + skin` and reuses them until an atom
has moved more than `skin / 2` or the cell has changed. In molecular dynamics, this
saves a search at most steps. The default skin is 1 Å:

```julia
pot = DeepPotential("model.dp"; skin=2.0)   # rebuild less often, but check more pairs
pot = DeepPotential("model.dp"; skin=0)     # search on every call
```

A barostat that changes the box at every step makes the potential search on every step.
`DeepMD.neighbor_rebuilds(pot)` counts the searches so far.

## GPUs

A potential runs on a GPU when given `device`, a function that moves a CPU array to the
GPU, such as `CuArray` from [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl):

```julia
using CUDA
pot = DeepPotential("model.dp"; device=CuArray, precision=Float32)
```

The parameters move to the GPU once, when the potential is created. On each evaluation the
neighbor list is built on the CPU and moved over, the model and its derivatives run on the
GPU, and the forces and virial are summed on the CPU. Tabulated (compressed) networks,
pair tables and ZBL weights run on the CPU. Consumer GPUs are much slower in double
precision, so use `precision=Float32` there; displacements are still computed from
double-precision positions, so single precision costs no accuracy far from the origin.
DeepMD has no CUDA dependency of its own; only CUDA.jl has been tested.

On a GTX 1070 Ti (8 GB, `Float32`), a force evaluation of an SrTiO₃ supercell took:

| Model | 625 atoms | 1080 atoms | 2560 atoms | Largest that fit |
|:------|----------:|-----------:|-----------:|:-----------------|
| DPA-3.3-1M | 0.84 s | 1.6 s | 4.6 s | 3645 atoms, 7.1 s |
| DPA-3.1-3M | 2.5 s | 4.6 s | 13.9 s | 2560 atoms |
| DPA-3.2-5M | 3.6 s | 7.5 s | — | 1715 atoms, 13.7 s |
| DPA-2.4-7M | 0.67 s | 1.1 s | 3.3 s | 3645 atoms, 4.4 s (largest tried) |

That is 6 to 11 times faster than the laptop CPU figures under
[Message-passing models](@ref).

!!! note "Pascal and older GPUs"
    CUDA 13 dropped Pascal and older GPUs. After `using CUDA`, run
    `CUDA.set_runtime_version!(v"12.9")` once in the environment and restart Julia.

## Compressed models

A model compressed with deepmd-kit's `dp compress` replaces the embedding networks by
tables, and is faster to evaluate than the original, with nearly the same results. Load
compressed `.pb` and `.dp` files directly, or compress a model with [`compress`](@ref);
see [Compressing models](@ref). For models with the sizes of deepmd-kit's water examples
(random weights, 6 threads), compression made a DPA-1 model without attention layers
(`se_atten_v2`, embedding 25-50-100, sel 120) 4.3 times faster for 192 atoms and 1.7
times for 1536, and a DPA-2 model, whose repformer layers take most of the time, 15 %
faster.

## Timings

On deepmd-kit's `se_e2_a` water example, one evaluation of energy, forces and virial
(including the neighbor search) takes, on a 6-core laptop CPU:

| Model | Atoms | DeepMD, 6 threads | deepmd-kit (Python, TensorFlow), best setting |
|:------|------:|-----------------------:|---------------------------------------------:|
| plain | 192 | 112 ms | 77 ms |
| plain | 1536 | 576 ms | 821 ms |
| plain | 12288 | 3.9 s | 7.1 s |
| compressed | 192 | 14 ms | 36 ms |
| compressed | 1536 | 137 ms | 266 ms |
| compressed | 12288 | 0.93 s | 3.0 s |

DeepMD is faster from about 1500 atoms with the plain model, and at every size with
the compressed one. The
[benchmark's README](https://github.com/rashidrafeek/DeepMD.jl/blob/main/dev/benchmarks/water/README.md)
has the full comparison and a script that repeats it.

DPA-1's attention layers cost more: the small `dpa1` test model (54 neighbor slots, two
attention layers) takes about 1.4 s on 6 threads for 2862 atoms, where a small `se_e2_a`
model takes 120 ms.

For CPU training benchmarks of dense `se_e2_a` models (Ar/Kr and 192-atom liquid water,
where `DeepMDTraining` is 1.19× faster per update than deepmd-kit 3.0.1's PyTorch
backend on one Broadwell core), see [Training models](@ref),
[TRAINING\_BENCHMARK.md](https://github.com/rashidrafeek/DeepMD.jl/blob/main/dev/TRAINING_BENCHMARK.md)
and
[WATER\_TRAINING\_BENCHMARK.md](https://github.com/rashidrafeek/DeepMD.jl/blob/main/dev/WATER_TRAINING_BENCHMARK.md).

## Message-passing models

DPA-2 and DPA-3 run several layers over every pair of neighbors (and, in DPA-3, every
angle), so they cost much more per atom than the other descriptors. They are evaluated
on the whole structure at once, and their derivatives keep each layer's inputs for all
atoms, so force evaluations also need more memory for large systems. Energy-only calls
(`forces=false`, `potential_energy`) keep only the current layer: for DPA-3.3-1M on a
1080-atom cell, one needs about 0.9 GB beyond the loaded model, where keeping every layer
would take 1.7 GB. In a test with a half-width
version of deepmd-kit's DPA-3 water example on 192 atoms, a force evaluation took 1.1 s
on 6 threads, about 1.6 times faster than deepmd-kit 3.2's PyTorch backend.

- DPA-3 drops the neighbor and angle slots that no atom uses, so a model with a generous
  `sel`, or with dynamic neighbor selection (`use_dynamic_sel`), costs about as much as
  one whose `sel` fits the structure closely.
- Per-atom virials (`atomic = true`) take three more passes through the derivatives; ask
  for them only when needed.

For deepmd-kit's pretrained models, `precision=Float32` makes evaluations 1.6 to 1.9
times faster with less memory. Memory limits the largest system: the DPA-3 models keep
every layer's features for the forces, about 0.2 MB per atom and layer in single
precision. On a laptop (6 threads, 4.5 GB), the largest SrTiO₃ supercells that fit took,
per force evaluation in `Float32`:

- **DPA-3.3-1M:** 49 s for 2560 atoms (deepmd-kit 3.2 PyTorch ran out of memory at 320);
- **DPA-3.1-3M:** 32 s for 1080 atoms (deepmd-kit ran out of memory at 135);
- **DPA-3.2-5M:** 21 s for 625 atoms (deepmd-kit ran out of memory at 40);
- **DPA-2.4-7M:** 49 s for 3645 atoms, 2.1 GB (deepmd-kit ran out of memory at 625).

## Derivatives

Forces and virials are derivatives of the energy. DeepMD computes them with
hand-written derivatives of each part of the model (the default, `backend=nothing`),
which is fast and needs no automatic differentiation (AD) package.

Any [DifferentiationInterface](https://github.com/JuliaDiff/DifferentiationInterface.jl)
backend can be used instead, which is mostly useful for testing:

```julia
using Zygote             # loads DeepMD's Zygote extension
using ADTypes: AutoZygote
pot = DeepPotential("model.dp"; backend=AutoZygote())
```

Known issues:

- On Julia 1.13, Zygote fails on DeepMD's code once Molly is loaded. Keep the
  default backend with Molly.
- Enzyme needs runtime activity:
  `backend=AutoEnzyme(; mode=Enzyme.set_runtime_activity(Enzyme.Reverse))`.

## The first call

Julia compiles code the first time it runs, so the first evaluation of a model takes
longer than the following ones. DeepMD precompiles its common paths when it is
installed, which keeps this delay short.

Most of the precompilation time (about two minutes) and cache size goes to DPA-2 and
DPA-3. If you don't use them, skip their part and restart Julia:

```julia
using Preferences, DeepMD
set_preferences!(DeepMD, "precompile_message_passing" => false)
```

Precompilation then takes about 50 s, and a DPA-2 or DPA-3 model's first call compiles
it instead (about 30 s for a pretrained DPA-3). Measure timings on later calls, for example with
[BenchmarkTools](https://github.com/JuliaCI/BenchmarkTools.jl).
