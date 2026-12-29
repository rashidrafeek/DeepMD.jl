# Troubleshooting

Common errors and questions, and what to do about them.

## "species X is not in the model's type map"

Each atom's species must be one of the model's types. Print the potential to see its type
map:

```julia
julia> pot
DeepPotential(DescrptSeA, type_map=["Ar", "Kr"], rcut=6.0)
```

AtomsBase atoms are matched by their atom name (such as `:OW`), then their symbol (`:D`
for deuterium), then their element, so water models with types `OW`/`HW` and deuterated
structures work when the names or elements are in the type map. Molly atoms are matched
by the `element` in each atom's `AtomData`. For other names, give the potential a mapping
to type-map entries:

```julia
pot = DeepPotential("model.dp"; species=Dict(:D => "H", :Ow => "O"))
```

In Molly, an empty `atoms_data` gives the error "DeepPotential needs atoms_data with
elements matching the type map".

## "DeePMD supports only fully periodic or fully nonperiodic systems"

DeepMD handles structures that are periodic in all three directions (bulk) or in
none (molecules, clusters). For a surface slab, make the cell periodic in all three
directions and leave a vacuum gap, larger than the model's cutoff, between the slab and
its images.

## "atoms i and j coincide"

Two atoms are at the same position, directly or through a periodic image: the same atom
listed twice, or a cell edge that puts an atom on top of another's image. The energy has no
value there, so the structure is rejected. The numbers are the atoms' positions in the
input.

## "descriptor ... is not supported yet" and similar

The model uses a descriptor or option that DeepMD doesn't implement, such as DPA-4.
The error names it. See
[Supported models](@ref) for what is supported, and
[DeepMDPython.jl](https://github.com/rashidrafeek/DeepMDPython.jl), which calls deepmd-kit itself, as
an alternative.

## "... has no training script"

The TensorFlow model was frozen by an old deepmd-kit that didn't store the training input
in the file. Freeze it again with deepmd-kit 2.2 or later.

## My model is a `.pth` file

Loading a `.pth` file gives an error with the command to convert it. PyTorch models must
be converted to `.dp` once, with deepmd-kit:

```bash
dp convert-backend model.pth model.dp
```

See [Model files](@ref).

## My model is a pretrained `.pt` file

Pretrained models such as DPA-3.1-3M come as PyTorch checkpoints with several fitting
networks (branches). Freeze the branch you need and convert it to `.dp`; see
[Pretrained models](@ref).

## "the potential is now the last argument"

`evaluate` takes the potential last, `evaluate(coords, cell, types, pot)`, as do
`evaluate(sys, pot)` and the AtomsCalculators functions. Earlier versions took it first.

## The model needs `fparam`, `aparam` or `charge_spin`

Models trained with frame or atomic parameters need their values, and DPA-3 models with a
charge and spin embedding but no default need the structure's total charge and spin
multiplicity. Pass them to each call, or to `DeepPotential` (needed for Molly); see
[Frame and atomic parameters](@ref) and [Total charge and spin](@ref).

## `Atom` is ambiguous

Molly and AtomsBase both export `Atom`. When both are loaded with `using`, write
`Molly.Atom(...)` or `AtomsBase.Atom(...)`, or load one of them with `import` instead.

## The first evaluation is slow

Julia compiles code the first time it runs. Later evaluations of the same kind of model
are much faster. See [Performance](@ref).

## The simulation is unstable or the energy drifts

- Check the time step: 0.5–1 fs is usual for systems with hydrogen, up to 2 fs for heavier
  atoms.
- A machine-learned potential is only reliable for structures like those it was trained
  on. Atoms much closer together than in the training data, or very different densities
  and temperatures, can give unphysical forces.
- Compare a few energies and forces with deepmd-kit to make sure the model is read
  correctly; see [Differences from deepmd-kit](@ref).

## Zygote errors with Molly loaded

On Julia 1.13, Zygote fails on DeepMD's code once Molly is loaded. This only affects
`backend=AutoZygote()`; the default backend (`backend=nothing`) works. See
[Derivatives](@ref).

## CUDA errors on Pascal and older GPUs

CUDA 13 dropped support for Pascal and older NVIDIA GPUs. After `using CUDA`, run
`CUDA.set_runtime_version!(v"12.9")` once in the environment and restart Julia.

## Out of memory with DPA-2 or DPA-3

Message-passing models store intermediate layer features for force evaluations. To cut
memory usage, pass `precision=Float32`, use `forces=false` (or `potential_energy`) when
forces are not needed, and avoid `atomic=true` unless you need per-atom virials. See
[Message-passing models](@ref) for system-size limits.

## Precompilation takes a long time

Most of DeepMD's precompilation time and cache size goes to DPA-2 and DPA-3. If you do
not use them, disable their precompilation with
`Preferences.set_preferences!(DeepMD, "precompile_message_passing" => false)` and restart
Julia. See [The first call](@ref).

## Reporting a problem

If you find a bug or a model that gives different results from deepmd-kit, please open an
issue on [GitHub](https://github.com/rashidrafeek/DeepMD.jl/issues), with the error
message and, if you can share them, the model and structure.
