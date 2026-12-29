# Getting started

This tutorial loads a DeePMD model, builds an atomic structure, and computes its energy,
forces and virial. It assumes you have [installed](@ref Installation) DeepMD,
AtomsBase, AtomsCalculators and Unitful. Every code block runs as written; copy them into
a Julia REPL one after another.

## Load a model

A model is loaded once with [`DeepPotential`](@ref), from a `.dp` or `.pb` file. Here we
use a small model that comes with DeepMD's tests: an `se_e2_a` model trained on a
liquid mixture of argon and krypton atoms. To use your own model, replace `model_file`
with the path to its file.

```@example tutorial
using DeepMD

model_file = pkgdir(DeepMD, "test", "fixtures", "models", "lj_binary.dp")
pot = DeepPotential(model_file)
```

The printed summary tells us three things about the model:

- its descriptor, `DescrptSeA` (deepmd-kit's `se_e2_a`);
- its *type map*, the list of species it knows: `["Ar", "Kr"]`. A model can only be used
  on structures made of these species;
- its cutoff radius `rcut`, in Å: each atom's energy depends on the neighbors within
  this distance.

Programmatically, `DeepMD.type_map(pot)` returns the type map and `DeepMD.cutoff(pot)`
returns the cutoff radius in Å.

## Build a structure

[AtomsBase](https://github.com/JuliaMolSim/AtomsBase.jl) describes structures as lists of
atoms, each with a species and a position, plus a simulation cell. We place 64 atoms, half
argon and half krypton, near the points of a 4 × 4 × 4 grid in a cubic box with sides of
15.4 Å, and shift each atom by a small random amount:

```@example tutorial
using AtomsBase, Unitful
using Random: Xoshiro

rng = Xoshiro(42)     # random numbers with a fixed seed, so the result is reproducible
L = 15.4u"Å"          # side of the box
a = L / 4             # grid spacing

atoms = Atom[]
for i in 0:3, j in 0:3, k in 0:3
    species = iseven(i + j + k) ? :Ar : :Kr
    position = ([i, j, k] .+ 0.5) .* a .+ 0.1u"Å" .* randn(rng, 3)
    push!(atoms, Atom(species, position))
end

box = (L .* [1, 0, 0], L .* [0, 1, 0], L .* [0, 0, 1])   # the three cell vectors
sys = periodic_system(atoms, box)
```

`periodic_system` makes the cell periodic in all three directions: the box is repeated
infinitely, so atoms near one face interact with the images of atoms near the opposite
face. This is how bulk liquids and solids are simulated.

Positions carry units (`u"Å"`). Any length unit works; DeepMD converts as needed.

## Energy, forces and virial

DeepMD implements the
[AtomsCalculators](https://github.com/JuliaMolSim/AtomsCalculators.jl) interface, so the
potential is used through its functions. The potential energy of the structure:

```@example tutorial
using AtomsCalculators

E = AtomsCalculators.potential_energy(sys, pot)
```

Energies are in electronvolts (eV), the unit deepmd-kit models are trained in. Per atom,
in meV:

```@example tutorial
uconvert(u"meV", E / length(sys))
```

The forces, one 3-component vector per atom, in eV/Å:

```@example tutorial
F = AtomsCalculators.forces(sys, pot)
F[1]    # the force on the first atom
```

The virial, a 3 × 3 matrix in eV. It is ``W = \sum_i \mathbf{r}_i \otimes \mathbf{f}_i``,
summed over the atoms (with the periodic images accounted for), and gives the pressure
and stress of the system:

```@example tutorial
W = AtomsCalculators.virial(sys, pot)
```

Each of these calls evaluates the model. To get several quantities at once, compute them
together:

```@example tutorial
res = AtomsCalculators.energy_forces_virial(sys, pot)
res.energy
```

## Species must be in the type map

The model only knows argon and krypton. Asking it about other species is an error:

```@example tutorial
water = isolated_system([Atom(:O, [0.0, 0.0, 0.0]u"Å"),
                         Atom(:H, [0.96, 0.0, 0.0]u"Å")])
try
    AtomsCalculators.potential_energy(water, pot)
catch err
    showerror(stdout, err)
end
```

`isolated_system` makes a nonperiodic structure, such as a molecule or cluster in vacuum.
DeepMD handles fully periodic and fully nonperiodic structures; a structure periodic
in only some directions (a slab) must be made periodic in all three, with enough vacuum
between the images.

If your structure uses different atom names or isotopes (such as `:D` for deuterium or
`:Ow` for water oxygen), pass a `species` mapping when loading the model, e.g.
`DeepPotential(model_file; species=Dict(:D => "H", :Ow => "O"))`. See
[Troubleshooting](@ref) for details.

## Structures from files

Real structures usually come from files. The
[AtomsIO](https://github.com/mfherbst/AtomsIO.jl) package reads many formats (XYZ and
extended XYZ, CIF, POSCAR, LAMMPS data, ...) as AtomsBase systems, which you can pass to
the potential directly:

```julia
using AtomsIO

sys = load_system("structure.extxyz")
AtomsCalculators.potential_energy(sys, pot)
```

## Next steps

- [Molecular dynamics with Molly](@ref): move the atoms with these forces.
- [Evaluating with arrays](@ref): per-atom energies and virials, and plain arrays in Å
  and eV.
- [Model files](@ref): use your own model.
- [Performance](@ref): run on multiple threads or a GPU.
- [Training models](@ref): fine-tune or train dense `se_e2_a` models on the CPU.
