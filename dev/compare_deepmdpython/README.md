# DeepMD against DeepMDPython.jl

`compare.jl` runs a Molly trajectory of the trained Lennard-Jones fixture model
(`test/fixtures/models/lj_binary.dp`) with DeepMD and evaluates every logged frame with
both DeepMD and [DeepMDPython.jl](https://github.com/rashidrafeek/DeepMDPython.jl), which calls
deepmd-kit through Python. It prints the largest differences in energy, forces and virial.

It needs Julia 1.11 or later, since the environment takes DeepMD from this checkout
and DeepMDPython.jl from GitHub through `[sources]`, and a Python environment with deepmd-kit 3
and PyTorch. From this directory, install the Julia packages:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Convert the fixture model for PyTorch, with deepmd-kit's `dp`:

```bash
dp convert-backend ../../test/fixtures/models/lj_binary.dp model.pth
```

Then run the comparison with that Python (set `JULIA_PYTHONCALL_EXE` to its interpreter):

```bash
JULIA_CONDAPKG_BACKEND=Null JULIA_PYTHONCALL_EXE=$(which python) julia --project=. compare.jl model.pth
```
