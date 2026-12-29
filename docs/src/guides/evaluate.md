# Evaluating with arrays

The [AtomsCalculators interface](@ref "Getting started") works with AtomsBase systems and
quantities with units. [`evaluate`](@ref) is a lower-level alternative, the counterpart
of `DeepPot.eval` in deepmd-kit's Python interface: it takes plain arrays, works in
deepmd-kit's units (Å and eV), and can return per-atom energies and virials.

## Positions, cell and types

`evaluate(coords, cell, types, pot)` takes:

- `coords`: the positions in Å, a 3 × natoms matrix with one column per atom;
- `cell`: the periodic cell in Å, a 3 × 3 matrix whose columns are the three cell
  vectors, or `nothing` for a nonperiodic structure;
- `types`: each atom's type, as a 1-based index into the model's type map.

Three atoms, without a periodic cell:

```@example arrays
using DeepMD

pot = DeepPotential(pkgdir(DeepMD, "test", "fixtures", "models", "lj_binary.dp"))

coords = [0.0  3.8  1.9
          0.0  0.0  3.3
          0.0  0.0  0.0]
types = [1, 2, 1]          # Ar, Kr, Ar in the type map ["Ar", "Kr"]
r = evaluate(coords, nothing, types, pot)
```

The result is a named tuple with the `energy` (eV), the `forces` (eV/Å, a 3 × natoms
matrix like `coords`) and the `virial` (eV, a 3 × 3 matrix):

```@example arrays
r.forces
```

To find the types from element names, look them up in the type map:

```@example arrays
tm = DeepMD.type_map(pot)
types = [findfirst(==(el), tm) for el in ["Ar", "Kr", "Ar"]]
```

The same atoms in a periodic cubic cell with sides of 10 Å:

```@example arrays
cell = [10.0  0.0  0.0
         0.0 10.0  0.0
         0.0  0.0 10.0]
evaluate(coords, cell, types, pot).energy
```

## Per-atom energies and virials

With `atomic = true`, the result also has each atom's energy, `atom_energy`, and its
virial, `atom_virial` (3 × 3 × natoms). They add up to the totals:

```@example arrays
r = evaluate(coords, nothing, types, pot; atomic=true)
r.atom_energy
```

```@example arrays
sum(r.atom_energy) ≈ r.energy, dropdims(sum(r.atom_virial; dims=3); dims=3) ≈ r.virial
```

For the message-passing models DPA-2 and DPA-3, an atom's energy depends on pairs of
other atoms too, and the per-atom virials follow deepmd-kit's convention for dividing the
virial among atoms (see [Differences from deepmd-kit](@ref)). This takes three more
passes through the model's derivatives, so ask for `atomic = true` only when you need the
per-atom values.

`evaluate` also accepts an AtomsBase system directly with the same keywords, which is
useful when you want per-atom energies/virials or `forces = false` without converting
to plain arrays:

```julia
r = evaluate(sys, pot; atomic=true)
```

## Energy only

Computing forces costs about three times as much as the energy alone. When only the energy
is needed, pass `forces = false`:

```@example arrays
evaluate(coords, nothing, types, pot; forces=false)
```

This also shows that the forces are the negative gradient of the energy. Moving the
first atom a little along ``x`` in both directions:

```@example arrays
δ = 1e-5
x₊ = copy(coords); x₊[1, 1] += δ
x₋ = copy(coords); x₋[1, 1] -= δ
E₊ = evaluate(x₊, nothing, types, pot; forces=false).energy
E₋ = evaluate(x₋, nothing, types, pot; forces=false).energy

-(E₊ - E₋) / 2δ, r.forces[1, 1]
```

## From deepmd-kit's conventions

deepmd-kit's Python interface stores arrays with one row per atom and numbers types from
0. To use its data with `evaluate`, with `coord` (natoms × 3), `box` (3 × 3, the cell
vectors as rows) and `atype` (0-based) for one frame:

```julia
coords = permutedims(coord)    # 3 × natoms
cell = permutedims(box)        # cell vectors as columns
types = atype .+ 1             # 1-based
```

and transpose the outputs back if needed: `permutedims(r.forces)` is natoms × 3.

The virials are defined as in Molly and AtomsCalculators, ``W = \sum \mathbf{r} \otimes
\mathbf{f}``; deepmd-kit returns the transpose of each. The total virial is symmetric, so
this only matters for per-atom virials.

## Frame and atomic parameters

Some models take inputs besides the positions: *frame parameters* (`fparam`), the same
for every atom (an electronic temperature, for example), and *atomic parameters*
(`aparam`), one set per atom. Their numbers are fixed when the model is trained
(`numb_fparam` and `numb_aparam`). Pass them as keywords:

```julia
r = evaluate(coords, cell, types, pot;
             fparam=[0.5],              # one value per frame parameter
             aparam=rand(2, natoms))    # numb_aparam × natoms
```

`aparam` may be a vector when the model takes one atomic parameter per atom. Models with
a `default_fparam` use it when `fparam` is not given; otherwise a model with parameters
fails without them.

The AtomsCalculators functions take the same keywords:

```julia
AtomsCalculators.potential_energy(sys, pot; fparam=[0.5])
```

Molly calls the potential without them, so give the values when you create the potential;
they are used whenever a call doesn't give its own:

```julia
pot = DeepPotential("model.dp"; fparam=[0.5], aparam=my_aparam)
```

## Total charge and spin

Some DPA-3 models, such as the pretrained DPA-3.3-1M, also take the structure's total
charge and its spin multiplicity (``2S + 1``: 1 for a singlet, 2 for a doublet), two
integers. Pass them as `charge_spin`:

```julia
r = evaluate(coords, cell, types, pot; charge_spin=(1, 2))   # a cation, a doublet
```

Without it, the model's default is used, usually a neutral singlet, `(0, 1)`. Like
`fparam` and `aparam`, `charge_spin` is also a keyword of the AtomsCalculators functions
and of `DeepPotential`, which Molly needs:

```julia
pot = DeepPotential("model.dp"; charge_spin=(1, 2))
```

For an AtomsBase system, the system properties `:charge` (in elementary charges) and
`:multiplicity` give the charge and multiplicity when a call doesn't pass `charge_spin`:

```julia
using UnitfulAtomic   # for u"e_au"
sys = isolated_system(atoms; charge=1.0u"e_au", multiplicity=2)
AtomsCalculators.potential_energy(sys, pot)    # as charge_spin=(1, 2)
```

A model without this embedding fails when given `charge_spin`, and ignores the system's
properties. DPA-3.2-5M takes the same
two numbers as frame parameters instead, `fparam=[charge, multiplicity]`.

## Models as Lux layers

Inside a [`DeepPotential`](@ref) is a model in the form of a
[Lux](https://github.com/LuxDL/Lux.jl) layer: the model's structure, its parameters `ps`
(the network weights) and its state `st` (statistics and biases), all ordinary Julia
values. [`load_model`](@ref) returns the three:

```@example arrays
model, ps, st = load_model(pkgdir(DeepMD, "test", "fixtures", "models", "lj_binary.dp"))
keys(ps), keys(st)
```

`DeepPotential(model, ps, st)` evaluates them, and changes to `ps` or `st` take effect at
the next evaluation. For example, `st.out_bias` holds an energy added to every atom of
each type; shifting it shifts the total energy:

```@example arrays
pot = DeepPotential(model, ps, st)
E₀ = evaluate(coords, nothing, types, pot; forces=false).energy

st.out_bias .+= 0.1      # 0.1 eV more for each atom
evaluate(coords, nothing, types, pot; forces=false).energy - E₀
```

The model types are described under [Internals](@ref).
