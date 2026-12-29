# Training models

CPU training of standard, uncompressed `se_e2_a` energy models is provided by the
companion [`DeepMDTraining`](https://github.com/rashidrafeek/DeepMD.jl/tree/main/lib/DeepMDTraining)
package in `lib/DeepMDTraining`. It reuses DeepMD's energy model and geometry conventions
and supports both `Float64` and `Float32` parameters.

Models with auxiliary inputs (`fparam`, `aparam`, `case_embd`), compressed (tabulated)
embedding networks, and non-`se_e2_a` descriptors are not supported by `DeepMDTraining`
yet. GPU training is also not implemented.

## Setup

From a clone of the repository, activate `lib/DeepMDTraining`, link the checkout, and
install its dependencies:

```julia
using Pkg
Pkg.activate("lib/DeepMDTraining")
Pkg.develop(path=".")
Pkg.instantiate()
Pkg.test()
```

Or run from inside `lib/DeepMDTraining` with `Pkg.develop(path="../..")`.

## Fine-tuning a model

Load an existing dense `se_e2_a` `.dp` model with `warmstart`, wrap labeled structures in
`TrainingFrame`, and run `fit`:

```julia
using DeepMDTraining, DeepMD, Optimisers, Random

initial = warmstart("model.dp"; precision=Float64)
frame = TrainingFrame(coords, cell, types; energy, forces, virial)
run = fit(initial, [frame]; steps=100, optimizer=Adam(1e-4),
          loss=EFLoss(energy=1, forces=1, virial=0.1), rng=Xoshiro(42))

validation = metrics(run, [frame])
pot = DeepPotential(run.model, run.ps, run.st)
```

Conventions match [`evaluate`](@ref): coordinates and forces are `3 × N` in input order,
cell vectors are columns (or `nothing` for nonperiodic frames), types are 1-based, the
total virial is ``W = \sum \mathbf{r} \otimes \mathbf{f}``, and units are Å and eV. Any
of `energy`, `forces` or `virial` may be omitted on a frame.

`fit` returns an owned `TrainingRun`. Continuing from a run (`fit(run, data; steps=...)`)
preserves the optimizer moments, loss, learning-rate schedule, batch size, RNG state,
epoch permutation and position within the epoch. The `steps` argument always counts
additional updates. `fit` hashes the dataset contents and order to reject accidental data
changes on continuation.

## Training from scratch

Define the model architecture with `SeE2ASpec` and initialize weights and statistics from
a training split with `initialize`:

```julia
spec = SeE2ASpec(type_map=["Ar", "Kr"], rcut=6.0, rcut_smth=1.0,
                 sel=[24, 24], embedding=[8, 16, 32], axis_neuron=8,
                 fitting=[32, 32, 32], precision=Float64)
initial = initialize(spec, train; rng=Xoshiro(42))
run = fit(initial, train; steps=100, optimizer=Adam(1e-4))
```

`SeE2ASpec` also accepts:

- `type_one_side` (default `true`): share embedding networks per neighbor species.
- `resnet_dt` (default `true`) and `fitting_resnet_dt` (default: same as `resnet_dt`):
  residual time steps in the embedding and fitting networks.
- `activation` (default `"tanh"`): any hidden-layer activation name supported by DeepMD,
  such as `"gelu"` or `"silu"`.
- `std_floor` (default `0.01`): minimum standard deviation for descriptor normalization.
- `precision` (`Float64` or `Float32`).

`initialize` computes radial means/standard deviations and pooled angular standard
deviations from the training data (including padded zero slots), using mean `0` and
standard deviation `0.1` for absent center species. Species energy offsets solve the
composition/total-energy equations with a minimum-norm pseudoinverse (or use explicit
`energy_offsets=[...]`), storing them in `st.out_bias` with the fitting bias starting at
zero. Warnings report rank deficiency (common with fixed stoichiometry) and inadequate
`sel`; diagnostics are recorded in `run.tree["training_initialization"]`.

`initialize` also stores the closest training neighbor distance in
`run.tree["min_nbor_dist"]`, so exported models can be compressed directly with
`compress(read_dp("fitted.dp"))`.

## DeePMD datasets

`DeepMDDataset` reads one or more fixed-composition deepmd-kit NPY system directories
(`type.raw`, `type_map.raw`, optional `nopbc`, and `set.*/{coord,box,energy,force,virial}.npy`):

```julia
train = DeepMDDataset("data/train"; type_map=initial.model.type_map, cache_sets=1)
valid = DeepMDDataset("data/valid"; type_map=initial.model.type_map)
run = fit(initial, train; steps=100, validation=valid, optimizer=Adam(1e-5))
```

Pass a vector of directory paths to combine multiple systems. Supply `type_map` in model
order to remap species across systems; it is required if any system lacks `type_map.raw`.
Mixed-type systems (`set.*/real_atom_types.npy`) are rejected.

Use `view(train, indices)` to create a validation split while preserving dataset checks;
indexing with `train[indices]` copies frames out. `cache_sets` bounds the number of
`set.*` directories cached in memory. Each `fit` call rechecks metadata, clears the cache
and hashes the data; standalone `metrics`, `loss_and_gradient` and `initialize` reuse the
cache unless you call `refresh!(dataset)` or pass `refresh=true`.

## Losses and schedules

```julia
steps = 20_000
schedule = ExponentialDecay(start=2e-3, stop=1e-5, steps=steps, decay_steps=500)
loss = EFLoss(energy=0.02 => 2, forces=1000 => 1, virial=0.02 => 1, intensive=false)
run = fit(initial, train; steps, loss, learning_rate=schedule, rng=Xoshiro(1))
```

- `EFLoss` averages squared energy error, squared force-component error and squared
  virial-component error, each over its own labeled frames within a minibatch.
  `intensive=true` (default) divides squared energy and virial errors by ``N^2``
  (per-atom errors); `intensive=false` divides by ``N``, matching deepmd-kit's default.
- `ExponentialDecay` reproduces deepmd-kit's `exp` schedule (without warmup): staircase
  decay every `decay_steps` updates (or continuous with `smooth=true`) from `start` to
  `stop` at `steps`. `stop` must not exceed `start`.
- A weight given as `start => limit` interpolates with the learning rate as
  ``\text{limit} + (\text{start} - \text{limit}) \cdot \text{lr} / \text{start\_lr}``.
  Without a schedule, weights stay at their start values. A batch whose labeled terms all
  currently have zero weight is skipped (counting as an update for the step count,
  schedule and sampling, without changing parameters or optimizer state).

## Callbacks, checkpoints and export

Pass `callback = run -> ...` to `fit` for periodic logging, validation or checkpointing
after each update without restarting `fit` and rescanning the dataset. Callbacks must not
mutate `run`.

```julia
save_checkpoint("run.h5", run)
continued = fit(resume("run.h5"), train; steps=100, validation=valid)
save_model("fitted.dp", continued)
```

- **Checkpoints** (`save_checkpoint` / `resume`) write atomically to HDF5 with a format
  version, SHA-256 checksum and Julia Serialization payload containing the architecture,
  weights, normalization, loss, schedule, optimizer state and moments, RNG, epoch
  permutation, cursor, batch size and dataset hash. Resuming requires matching Julia,
  `DeepMD`, `DeepMDTraining` and `Optimisers` versions; keep the `Manifest.toml` for
  reproducibility and load checkpoints only from trusted sources.
- **Model export** (`save_model`) writes atomically to a backend-neutral `.dp` file that
  loads directly with `DeepPotential("fitted.dp")`. `warmstart` exports preserve the
  imported model's schema metadata. Scratch-initialized exports use the deepmd-kit 3.2
  `.dp` schema (`Layer @version 2`, `Fitting @version 4`), so loading them into
  deepmd-kit requires deepmd-kit ≥ 3.2.

## Benchmarks

`DeepMDTraining` evaluates parameter gradients through DeepMD's hand-written derivatives
at dual-number displacements (see
[TRAINING\_GRADIENTS.md](https://github.com/rashidrafeek/DeepMD.jl/blob/main/dev/TRAINING_GRADIENTS.md)).
Accuracy and CPU timing have been benchmarked against deepmd-kit on two datasets:

- **64-atom Ar/Kr (20,000 updates):** matches deepmd-kit's energy, force and virial
  RMSEs across seeds on both the archived and whole-trajectory splits; see
  [TRAINING\_BENCHMARK.md](https://github.com/rashidrafeek/DeepMD.jl/blob/main/dev/TRAINING_BENCHMARK.md).
- **192-atom liquid water (deepmd-kit's `examples/water/se_e2_a`):** matches
  deepmd-kit 3.0.1's validation RMSEs over 50,000 updates (energy ~`6.6e-4` eV/atom,
  force ~`6.7e-2` eV/Å). On a single pinned Broadwell core in a paired 1,500-update run,
  `DeepMDTraining` is **1.19× faster per update** (`0.392 s` vs `0.465 s`), finishing
  faster including compilation (`698 s` vs `733 s`), with higher peak RSS (`2.18 GiB` vs
  `1.03 GiB`). See
  [WATER\_TRAINING\_BENCHMARK.md](https://github.com/rashidrafeek/DeepMD.jl/blob/main/dev/WATER_TRAINING_BENCHMARK.md).

For full API details, see the
[`DeepMDTraining` README](https://github.com/rashidrafeek/DeepMD.jl/blob/main/lib/DeepMDTraining/README.md).
