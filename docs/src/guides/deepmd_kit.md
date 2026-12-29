# Differences from deepmd-kit

DeepMD aims to give the same results as deepmd-kit. This page lists its conventions
and the few cases where results depend on details of deepmd-kit's backends. You don't
need it to use the package; it is for checking results against deepmd-kit or other codes.

## Accuracy

In double precision, energies, forces and virials agree with deepmd-kit's to about
1e-14. DeepMD's tests compare them with reference values from deepmd-kit
for every supported kind of model.

The exception is TensorFlow `se_atten` models with neighbors within about 0.02 Å of the
cutoff. deepmd-kit's switch function keeps only about half its digits there, and its C++
code rounds it differently, so forces differ by up to 1e-10 eV/Å.

Models stored in single precision, such as deepmd-kit's pretrained models, are evaluated
by deepmd-kit in single precision and by DeepMD in double precision unless given
`precision=Float32`; see [Pretrained models](@ref).

## Conventions

- **Units:** [`evaluate`](@ref) takes and returns Å and eV, like deepmd-kit. The
  AtomsCalculators functions return quantities with units (eV, eV/Å), and Molly gets
  them in the system's units.
- **Arrays:** positions and forces have one column per atom (3 × natoms), and a cell's
  vectors are its columns. deepmd-kit uses rows for both.
- **Types** are numbered from 1 in the order of the type map; deepmd-kit numbers them
  from 0.
- **Virials** are ``W = \sum \mathbf{r} \otimes \mathbf{f}``, as in Molly and
  AtomsCalculators, and are not divided by the volume. deepmd-kit returns the transpose
  of each virial. The total virial is symmetric, so only per-atom virials differ.

## Per-atom virials of message-passing models

The total virial is defined by the model, but how it is divided among the atoms is a
convention. For most models, deepmd-kit gives each neighbor pair's part of the virial to
the neighbor. In the message-passing models DPA-2 and DPA-3, an atom's energy ``e_i``
also depends on pairs of other atoms, and deepmd-kit gives the atom at ``\mathbf{r}_b``
the share

```math
W_b = -\sum_i (\mathbf{r}_b - \mathbf{r}_i) \otimes \frac{\partial e_i}{\partial \mathbf{r}_b},
```

with the positions wrapped into the cell. DeepMD follows this convention, and the
per-atom virials still add up to the total. Computing them takes three more passes
through the model's derivatives, so `evaluate(...; atomic=true)` costs several times as
much as an evaluation without per-atom values.

## Results that depend on deepmd-kit's backend

deepmd-kit's backends (TensorFlow, PyTorch, JAX, NumPy) evaluate a few kinds of models
slightly differently. DeepMD follows the backend that the model file comes from:
TensorFlow for `.pb` files, PyTorch (and NumPy) for `.dp` files.

**Atoms with more neighbors of one type than `sel` allows.** Descriptors that keep
separate neighbor slots for each type (such as `se_e2_a`) give each type `sel[t]` slots.
When an atom has more neighbors of one type within the cutoff, TensorFlow fills each
type's slots with its nearest neighbors of that type. The other backends first keep the
atom's nearest `sum(sel)` neighbors of any type, and then sort those by type, so a type
can get fewer neighbors although more are within the cutoff. For such atoms, a `.dp`
file made from a `.pb` file gives different results from the `.pb` file, in deepmd-kit
as in DeepMD. Models whose `sel` covers the most neighbors an atom has in practice
(which `dp neighbor-stat` reports) are not affected.

**Empty neighbor slots in DPA-1.** In DPA-1's default `concat` mode, deepmd-kit's PyTorch
and NumPy backends give the empty neighbor slots the type embedding of the structure's
first atom, so the energy depends slightly on which atom comes first. TensorFlow gives
them a zero type embedding. DPA-2's first block, a DPA-1 block, does the same as DPA-1.

**Type exclusions.** With a descriptor's `exclude_types`, TensorFlow empties the whole
section of slots of an excluded neighbor type, empty slots included, where the other
backends only remove the real neighbors. This matters when the descriptor's average
statistics (`davg`) are not zero.

**DP+ZBL.** In TensorFlow DP+ZBL models, the pair table takes the descriptor's neighbor
list, selected per type. TensorFlow also splits each pair's virial from the table between
the two atoms; DeepMD gives it to the neighbor, as for the network, so per-atom
virials differ while their sum agrees.

**`se_e2_r` with one network per pair of types.** TensorFlow's `se_e2_r` has one
embedding network per pair of types by default; deepmd-kit's PyTorch backend has only
one per neighbor type, so it cannot represent such models.

**Models whose `sel` was changed after training** (with `dp train --init-frz-model` and a
new `sel`) are read from TensorFlow files too. As in deepmd-kit, their descriptor is
still divided by the original number of neighbor slots, which deepmd-kit's other backends
cannot represent.

**Linear models in `.dp` files.** In DP+ZBL and other linear combinations of models, each
model's energy includes its own output bias, as in deepmd-kit's PyTorch backend;
deepmd-kit 3.2's NumPy backend leaves those biases out.

## `.dp` files made from TensorFlow models

[`read_pb`](@ref) turns a TensorFlow model into the same kind of description that
[`read_dp`](@ref) reads from a `.dp` file, and [`write_dp`](@ref) saves it. For an
uncompressed `se_e2_a` model, deepmd-kit can use that file too. The descriptions of
compressed models, of `se_atten`, of `se_e2_r` with one network per pair of types, of
DP+ZBL models and of models whose `sel` was changed record TensorFlow's behavior in a
form only DeepMD reads. Passing a tree from [`read_pb`](@ref) directly to
[`DeepPotential`](@ref) or [`load_model`](@ref) applies `.dp` (non-TensorFlow) neighbor
and exclusion rules unless its node carries TensorFlow metadata (such as `se_atten` and
DP+ZBL); pass the `.pb` file path directly to preserve exact TensorFlow behavior.
