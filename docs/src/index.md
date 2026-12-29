# DeepMD.jl

DeepMD runs [DeePMD](https://github.com/deepmodeling/deepmd-kit) machine-learning
interatomic potentials in pure Julia. Give it a model trained with deepmd-kit, and it
computes energies, forces and virials of atomic structures, or drives molecular dynamics
simulations in [Molly.jl](https://github.com/JuliaMolSim/Molly.jl). Python, PyTorch and
TensorFlow are not needed to run it.

## What is a DeePMD model?

An interatomic potential gives the energy of a set of atoms as a function of their
positions; the forces on the atoms are the negative gradient of that energy. Quantum
mechanical methods such as density functional theory (DFT) are accurate but expensive.
A *Deep Potential* is a neural network trained on DFT energies and forces that reproduces
them at a fraction of the cost.

A DeePMD model writes the total energy as a sum of atomic energies. Each atom's energy
depends on its neighbors within a cutoff radius (typically 6 Å): a *descriptor* turns
the neighbors' positions and species into a fixed-size vector that does not change when
the structure is translated, rotated, or when atoms of the same species are swapped, and
a *fitting network* maps that vector to the atom's energy. In the newer *message-passing*
models, DPA-2 and DPA-3, the atoms also exchange information with their neighbors over
several layers, so an atom's energy depends on atoms further away too.

[deepmd-kit](https://github.com/deepmodeling/deepmd-kit) trains these models, and
DeepMD focuses on evaluating them from Julia. For training dense `se_e2_a` models
directly on the CPU (fine-tuning or from scratch), see [Training models](@ref).

## Features

- Reads deepmd-kit's backend-neutral `.dp` files and TensorFlow frozen models (`.pb`),
  including compressed ones. PyTorch models (`.pth`) can be converted to `.dp` with
  deepmd-kit. Compresses models itself, DPA-2 included. See [Model files](@ref).
- Supports the descriptors `se_e2_a`, `se_e2_r`, `se_e3`, `se_e3_tebd`, DPA-1 (`dpa1`,
  `se_atten`, `se_atten_v2`), the message-passing DPA-2 (`dpa2`) and DPA-3 (`dpa3`), and
  `hybrid` combinations; energy fittings with frame and atomic parameters; type
  exclusions; DP+ZBL and other linear combinations of models.
- Runs deepmd-kit's pretrained models, such as DPA-3.1-3M, which cover the whole
  periodic table (see [Pretrained models](@ref)).
- Matches deepmd-kit to about 1e-14 in double precision.
- Implements the [AtomsCalculators](https://github.com/JuliaMolSim/AtomsCalculators.jl)
  interface, so it works with any [AtomsBase](https://github.com/JuliaMolSim/AtomsBase.jl)
  system.
- Works as an interaction in [Molly](https://github.com/JuliaMolSim/Molly.jl), with the
  virial for constant-pressure simulations.
- Runs on GPUs, given an array type such as CUDA.jl's `CuArray` (see [GPUs](@ref)).
- Fast, with hand-written derivatives and multithreading: in a benchmark on deepmd-kit's
  water example, it is faster than deepmd-kit's Python interface from about 1500 atoms
  (see [Performance](@ref)).
- Supports CPU fine-tuning and scratch training of dense `se_e2_a` models through the
  companion `DeepMDTraining` package (see [Training models](@ref)).

## A first example

```julia
using DeepMD, AtomsBase, AtomsCalculators, Unitful

pot = DeepPotential("water.dp")   # a model trained on water, type map ["O", "H"]

# A water molecule in a 10 Å periodic box
box = ([10.0, 0, 0]u"Å", [0, 10.0, 0]u"Å", [0, 0, 10.0]u"Å")
atoms = [Atom(:O, [0.0, 0.0, 0.0]u"Å"),
         Atom(:H, [0.96, 0.0, 0.0]u"Å"),
         Atom(:H, [-0.24, 0.93, 0.0]u"Å")]
sys = periodic_system(atoms, box)

AtomsCalculators.potential_energy(sys, pot)   # energy in eV
AtomsCalculators.forces(sys, pot)             # forces in eV/Å, one vector per atom
```

The [Getting started](@ref) tutorial goes through this step by step, with a model that
comes with the package, so you can run every line yourself.

## Where to go next

- [Installation](@ref): install Julia, DeepMD and optional GPU support, and get a model.
- [Getting started](@ref): evaluate a model on a structure.
- [Molecular dynamics with Molly](@ref): run a simulation.
- [Model files](@ref): which models are supported, compression and pretrained models.
- [Evaluating with arrays](@ref): a lower-level interface with per-atom energies and
  virials, mirroring deepmd-kit's `DeepPot.eval`.
- [Training models](@ref): fine-tune or train dense `se_e2_a` models on the CPU with
  `DeepMDTraining`.
- [Performance](@ref): threads, neighbor lists, GPUs, timings and memory usage.
- [Differences from deepmd-kit](@ref): accuracy, conventions and backend nuances.
- [Troubleshooting](@ref): common errors and fixes.
- [Public API](@ref): every exported function and type.
- [Internals](@ref): architecture, internal docstrings and running the test suites.

## Related packages

- [deepmd-kit](https://github.com/deepmodeling/deepmd-kit): trains the models, and runs
  them in LAMMPS, ASE and other codes.
- [DeepMDPython.jl](https://github.com/rashidrafeek/DeepMDPython.jl): calls deepmd-kit's Python
  interface from Julia, for models or features DeepMD does not support.
- [Molly.jl](https://github.com/JuliaMolSim/Molly.jl): molecular simulation in Julia.
- [AtomsBase.jl](https://github.com/JuliaMolSim/AtomsBase.jl) and
  [AtomsCalculators.jl](https://github.com/JuliaMolSim/AtomsCalculators.jl): the common
  interfaces for atomic structures and calculators in Julia.

If you use DeepMD in published work, please cite deepmd-kit and the papers of the
model you use; see [Citing](@ref).
