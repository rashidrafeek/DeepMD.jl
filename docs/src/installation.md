# Installation

## Install Julia

DeepMD needs Julia 1.10 or later. The easiest way to install and update Julia is
[juliaup](https://github.com/JuliaLang/juliaup):

```bash
curl -fsSL https://install.julialang.org | sh    # Linux and macOS
```

On Windows, install juliaup from the Microsoft Store (`winget install julia -s msstore`).
See the [Julia downloads page](https://julialang.org/downloads/) for other options.
Start Julia by typing `julia` in a terminal.

## Install DeepMD

DeepMD is not yet registered in Julia's General registry, so install it from its
GitHub repository. In the Julia REPL:

```julia
using Pkg
Pkg.add(url="https://github.com/rashidrafeek/DeepMD.jl")
```

You will usually want a few more packages next to it:

```julia
Pkg.add(["AtomsBase", "AtomsCalculators", "Unitful"])   # structures, calculators, units
Pkg.add("Molly")                                         # molecular dynamics
```

- [AtomsBase](https://github.com/JuliaMolSim/AtomsBase.jl) describes atomic structures,
  and [AtomsCalculators](https://github.com/JuliaMolSim/AtomsCalculators.jl) is the
  interface for computing their energies and forces.
- [Unitful](https://github.com/JuliaPhysics/Unitful.jl) attaches physical units to
  numbers, as in `1.5u"Å"`.
- [Molly](https://github.com/JuliaMolSim/Molly.jl) runs molecular dynamics. DeepMD's
  Molly support loads automatically when you load both packages (`using Molly,
  DeepMD`).

!!! tip "Use a project environment"
    Rather than installing everything into your global environment, keep each project's
    packages in its own environment. Start Julia in your project's folder with
    `julia --project=.`; packages you add then go into that folder's `Project.toml`, and
    the exact versions into its `Manifest.toml`. This makes your work reproducible and
    keeps different projects from conflicting.

## Check the installation

DeepMD comes with small test models. This loads one, a model of a liquid
argon-krypton mixture, and evaluates it on two atoms:

```julia
using DeepMD

pot = DeepPotential(pkgdir(DeepMD, "test", "fixtures", "models", "lj_binary.dp"))
coords = [0.0 3.8; 0.0 0.0; 0.0 0.0]       # positions in Å, one column per atom
evaluate(coords, nothing, [1, 2], pot)      # an Ar and a Kr atom, no periodic cell
```

The first call can take a few seconds while Julia compiles the code; later calls are fast.
To run the package's full test suite, which takes about 17 minutes on a laptop, mostly
compiling:

```julia
Pkg.test("DeepMD")
```

For extended tests, Enzyme tests, GPU tests and the companion training tests, see
[Development and testing](@ref).

## GPU support

DeepMD has no CUDA dependency of its own. To run models on an NVIDIA GPU, install
[CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) in your environment and pass
`device=CuArray, precision=Float32` to [`DeepPotential`](@ref):

```julia
Pkg.add("CUDA")
```

See [GPUs](@ref) for details and CUDA 12 instructions for Pascal and older GPUs.

## Use several threads

DeepMD evaluates models in parallel on Julia's threads. Julia starts with one thread
unless told otherwise, so start it with `-t`:

```bash
julia -t 6        # 6 threads; one per physical core is a good choice
julia -t auto     # one thread per hardware thread of the CPU
```

Check with `Threads.nthreads()`. See [Performance](@ref) for more.

## Get a model

DeepMD evaluates models trained with
[deepmd-kit](https://github.com/deepmodeling/deepmd-kit) (for CPU training of dense
`se_e2_a` models in Julia, see [Training models](@ref)). You can
train your own with deepmd-kit, or use one trained by others (for example from
[AIS Square](https://www.aissquare.com/)) if its descriptor is supported. deepmd-kit's
pretrained models, such as DPA-3.1-3M, cover the whole periodic table; see
[Pretrained models](@ref) for how to convert them.

- **TensorFlow models** (`.pb`, made by `dp freeze` and optionally `dp compress`) load
  directly.
- **PyTorch models** (`.pth`) must first be converted to deepmd-kit's `.dp` format, once,
  with deepmd-kit 3 installed:

  ```bash
  dp convert-backend model.pth model.dp
  ```

See [Model files](@ref) for the supported models and the details of each format.
