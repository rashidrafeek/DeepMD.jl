# Internals

```@meta
CurrentModule = DeepMD
```

This page documents DeepMD's internal types and functions, for contributors and
for anyone who wants to work with the models directly. None of it is exported, and it may
change between versions without notice. Use the names with the module prefix, as in
`DeepMD.EnergyModel`.

## How a model is evaluated

An evaluation by [`evaluate`](@ref) goes through these steps:

1. **Candidate neighbors.** [`find_candidates`](@ref) finds every pair of atoms closer
   than `rcut + skin`, over all periodic images, with a cell list. The potential keeps the
   result while the atoms move less than `skin / 2`.
2. **Atom order.** [`AtomOrder`](@ref) sorts the atoms by type, so each type occupies a
   contiguous range, as in deepmd-kit.
3. **Padded neighbor slots.** [`pad_neighbors`](@ref) selects each atom's neighbors for
   every [`NeighborSpec`](@ref) the model needs, as deepmd-kit does, and returns
   [`PaddedNeighbors`](@ref): the displacements `D[:, k, i] = x[j] + shift - x[i]` from
   atom `i` to the neighbor `j` in its slot `k` (3 × nnei × natoms, zero for empty
   slots), with each slot's neighbor index and a mask.
4. **Atomic energies.** The model, a Lux layer, maps `D` to each atom's energy: the
   descriptor, then the fitting network, plus the output bias. Every model is a function
   of `D` alone (with the fixed types, masks and neighbor indices), so periodic cells
   smaller than twice the cutoff need no ghost atoms.
5. **Gradient.** [`chunked_energies`](@ref) evaluates the atoms in chunks
   ([`atom_chunks`](@ref)) on all threads, each with [`model_pullback`](@ref), which chains
   the hand-written derivatives of the descriptor and fitting to give `G = ∂E/∂D`. Models
   with [`message_passing`](@ref) (DPA-2, DPA-3) pass features between neighbors, so an
   atom's energy depends on other atoms' slots: they take the whole structure, and their
   descriptors split each layer into chunks of atoms instead.
6. **Forces and virial.** [`forces_virial`](@ref) adds `G[:, k, i]` to the force on atom
   `i` and subtracts it from its neighbor `j`; the virial is `W = -Σ D ⊗ G`. For
   per-atom virials of message-passing models, it also takes the gradients of the
   position-weighted energies, which deepmd-kit's convention needs.

## Models

```@autodocs
Modules = [DeepMD]
Public = false
Pages = ["model.jl", "linear.jl"]
```

## Descriptors

```@autodocs
Modules = [DeepMD]
Public = false
Pages = [joinpath("descriptors", f) for f in readdir(pkgdir(DeepMD, "src", "descriptors"))]
```

## Fitting

```@autodocs
Modules = [DeepMD]
Public = false
Pages = ["fitting/energy.jl"]
```

## Neural network layers

```@autodocs
Modules = [DeepMD]
Public = false
Pages = ["nn/layers.jl", "nn/tabulated.jl", "nn/activations.jl"]
```

## Environment matrix and exclusions

```@autodocs
Modules = [DeepMD]
Public = false
Pages = ["envmat.jl"]
```

## Neighbor lists

```@autodocs
Modules = [DeepMD]
Public = false
Pages = ["neighbors.jl"]
```

## Forces and virials

```@autodocs
Modules = [DeepMD]
Public = false
Pages = ["forces.jl"]
```

## Workspaces

```@autodocs
Modules = [DeepMD]
Public = false
Pages = ["workspace.jl"]
```

## File readers

```@autodocs
Modules = [DeepMD]
Public = false
Pages = ["io/dpfile.jl", "io/tfgraph.jl"]
```
