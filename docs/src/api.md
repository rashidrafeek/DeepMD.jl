# Public API

```@meta
CurrentModule = DeepMDMolly
```

These are the names DeepMDMolly exports, and the methods it adds to the AtomsCalculators
and Molly interfaces.

```@docs
DeepMDMolly
```

## Loading models

```@docs
DeepPotential
load_model
```

## Evaluating

```@docs
evaluate
```

`evaluate(sys, pot; kwargs...)` also takes an AtomsBase system in place of the arrays,
with the same keywords and results.

## Public names

These are public but not exported, as their names are common in other packages: call
them as `DeepMDMolly.type_map(pot)` and so on.

```@docs
type_map
cutoff
neighbor_rebuilds
```

## AtomsCalculators interface

A [`DeepPotential`](@ref) is a calculator in the sense of
[AtomsCalculators](https://github.com/JuliaMolSim/AtomsCalculators.jl), for any AtomsBase
system that is fully periodic or fully nonperiodic and whose atoms are in the model's
type map (by atom name, symbol or element, or through the potential's `species` mapping).
Positions may be in any length unit. The results have units:

| Function | Result |
|:---------|:-------|
| `AtomsCalculators.potential_energy(sys, pot)` | the energy, in eV |
| `AtomsCalculators.forces(sys, pot)` | a vector with each atom's force, a 3-component `SVector` in eV/Å |
| `AtomsCalculators.forces!(f, sys, pot)` | adds the forces to `f` |
| `AtomsCalculators.virial(sys, pot)` | the virial ``W = \sum \mathbf{r} \otimes \mathbf{f}``, a 3 × 3 `SMatrix` in eV |
| `AtomsCalculators.energy_forces(sys, pot)` | `(; energy, forces)`, from one evaluation |
| `AtomsCalculators.energy_forces_virial(sys, pot)` | `(; energy, forces, virial)`, from one evaluation |
| `AtomsCalculators.calculate(AtomsCalculators.Energy(), sys, pot, ps, st)` | the low-level interface, also with `Forces()` and `Virial()`, evaluating with the parameters `ps` and state `st` (the potential's when `nothing`) |

All of them take the keywords `fparam`, `aparam` and `charge_spin` for models with frame
or atomic parameters or a total charge and spin (see [`evaluate`](@ref)); without them,
the potential's own values are used (for `charge_spin`, first the system's `:charge` and
`:multiplicity` properties). `AtomsCalculators.get_parameters(pot)` and `get_state(pot)`
return the model's parameters and state; `set_parameters!` and `set_state!` return a new
potential with others.
`AtomsCalculators.energy_unit(pot)` is eV and `AtomsCalculators.length_unit(pot)` is Å.

## Molly

With Molly loaded, a `DeepPotential` can be given to a Molly `System` in
`general_inters`. Each atom's element is taken from the system's `atoms_data`. Energies,
forces and virials are converted to the system's units; unitless systems are taken to be
in nm and kJ/mol, as elsewhere in Molly. `AtomsCalculators.potential_energy(sys, pot)`
reuses, within a Molly step, the energy computed with that step's forces.

```@autodocs
Modules = [Base.get_extension(DeepMDMolly, :DeepMDMollyMollyExt)]
```

## Reading and writing model files

```@docs
read_dp
write_dp
read_pb
compress
```

## Index

```@index
Pages = ["api.md"]
```
