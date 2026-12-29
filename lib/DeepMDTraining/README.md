# DeepMDTraining

CPU Float64 and Float32 training of standard, uncompressed se_e2_a energy potentials.
The companion package uses DeepMD's energy model and geometry conventions.
See also the [Training models guide](https://rashidrafeek.github.io/DeepMD.jl/dev/guides/training/)
in the main documentation.

From this directory, link the checkout and install dependencies.

```julia
using Pkg
Pkg.activate(".")
Pkg.develop(path="../..")
Pkg.instantiate()
Pkg.test()
```

```julia
using DeepMDTraining, DeepMD, Optimisers, Random

initial = warmstart("model.dp")
frame = TrainingFrame(coords, cell, types; energy, forces, virial)
run = fit(initial, [frame]; steps=100, optimizer=Adam(1e-4),
          loss=EFLoss(energy=1, forces=1, virial=0.1), rng=Xoshiro(42))
pot = DeepPotential(run.model, run.ps, run.st)
validation = metrics(run, [frame])
```

Coordinates and forces are 3 × N in input order, cell vectors are columns,
types are 1-based, and the total virial uses r ⊗ f. Units are Å and eV.
Each label can be omitted. Losses average squared per-atom energy error,
squared force component error and squared per-atom virial component error.
`EFLoss(...; intensive=false)` divides the squared energy and virial errors by
N instead of N², as deepmd-kit does by default.
Each component has its own labeled-frame denominator within a minibatch.
Validation reports the square roots of these reductions and frame counts.
An active loss needs labels in the training dataset. Each epoch shuffles
the frames that have at least one label with a positive weight.

`fit` returns an owned run. Continuing a run preserves Adam moments, loss,
learning-rate schedule, batch size, RNG, permutation and position within the
current epoch. The
`steps` argument always counts additional updates. Dataset contents and order
are hashed to detect changes on continuation.
Supplying `Random.default_rng()` snapshots the task's state into an owned
`Xoshiro` sampler. Older checkpoints written with a task-local RNG have
no saved sampler state and cannot resume exactly.

The derivative method and independent finite-difference checks are described
in [the gradient report](../../dev/TRAINING_GRADIENTS.md). Accuracy and CPU
performance comparisons against deepmd-kit are recorded in
[the Ar/Kr benchmark](../../dev/TRAINING_BENCHMARK.md) and
[the water benchmark](../../dev/WATER_TRAINING_BENCHMARK.md). The production
implementation restores zero arrays for unused parameter subtrees and rejects
nonfinite gradients before an optimizer update.

## Datasets, deployment and restart

```julia
train = DeepMDDataset("data/train"; type_map=initial.model.type_map, cache_sets=1)
valid = DeepMDDataset("data/valid"; type_map=initial.model.type_map)
run = fit(initial, train; steps=100, validation=valid, optimizer=Adam(1e-5))
save_model("fitted.dp", run)
save_checkpoint("run.h5", run)
continued = fit(resume("run.h5"), train; steps=100, validation=valid)
```

`DeepMDDataset` also accepts a vector of system paths. It supports fixed types
within each system, `type.raw`, `type_map.raw`, `nopbc` and flattened per-frame
`set.*/coord.npy`, `box.npy`, `energy.npy`, `force.npy`, `virial.npy`.
deepmd-kit's mixed-type systems (`set.*/real_atom_types.npy`) are rejected.
A `view(train, indices)` selects frames, for example a validation split, and
keeps the dataset's checks; frames copied out with `train[indices]` do not.
Supply the model's type map to remap each system's species names. When
`type_map.raw` is absent in any system, `type_map` must be supplied explicitly
and declares the order of its local IDs.
The dataset checks dimensions when loading a set and holds at most
`cache_sets` sets. Each returned frame owns its arrays. Cached sets assume
stable files while training. Each `fit` call rechecks species metadata,
periodicity and set directories, clears the cache, and hashes the current
frame contents and order (and refreshes `validation` when evaluating it at the
end of `fit`). Standalone `metrics`, `loss_and_gradient` and `initialize` reuse
cached sets by default (avoiding repeated disk reads inside `fit` callbacks);
call `refresh!(dataset)` or pass `metrics(run, valid; refresh=true)` to recheck
metadata and reload sets after files change on disk. Reopen a dataset if its
metadata changed.

Exports preserve imported metadata and replace network weights, optional
bias/time-step arrays, descriptor statistics and both output bias fields.
They can be loaded directly by `DeepPotential("fitted.dp")`.
Scratch-initialized exports write the `deepmd-kit` 3.2 `.dp` schema
(`Layer @version 2`, `Fitting @version 4`), so loading them back into
`deepmd-kit` requires `deepmd-kit >= 3.2`; `warmstart` exports preserve
the imported model's schema metadata.

Checkpoints use HDF5 with a format version, package/Julia versions, checksum
and a Julia Serialization payload. They contain the architecture, weights,
normalization, loss weights, learning-rate schedule, optimizer rule and moments, RNG,
epoch permutation, position, batch size and dataset hash. Resume requires
the recorded Julia and package versions. Keep the project's Manifest for
reproducibility and load checkpoints from trusted sources. Model exports
use the backend-neutral DeePMD format for deployment. Both writers use a
temporary file in the destination directory and an atomic rename.

Validation is evaluated at the end of each `fit` call and has no effect on
the training gradient or normalization. Pass `callback=run -> ...` to `fit` for
periodic logging, validation or checkpointing after each update without restarting
`fit` and rescanning the dataset; callbacks must not mutate `run`.

## Learning-rate and loss schedules

```julia
steps = 20_000
schedule = ExponentialDecay(start=2e-3, stop=1e-5, steps=steps, decay_steps=500)
loss = EFLoss(energy=0.02 => 2, forces=1000 => 1, virial=0.02 => 1, intensive=false)
run = fit(initial, train; steps, loss, learning_rate=schedule, rng=Xoshiro(1))
```

This reproduces deepmd-kit's `exp` learning rate and energy-loss prefactors.
`ExponentialDecay` decays in a staircase every `decay_steps` updates (or
continuously with `smooth=true`) from `start` to `stop` at `steps`. As in
deepmd-kit, a `decay_steps` that is not below `steps` is replaced by a shorter
interval. Before each update, `fit` sets the optimizer's rate from the number of
completed updates. A weight given as `start => limit` becomes
`limit + (start - limit) * lr / start_lr`. Without `learning_rate`, the
optimizer's rate is constant and pair weights use their start values.
`stop` must not exceed `start`, which keeps the weights between their ends.
A term that starts at zero needs labels only when a schedule raises it. Until
then, a batch that holds only its labels is skipped: it counts as an update for
the step count, schedule and sampling, but leaves the parameters and the
optimizer state unchanged.
`learning_rate` may also be a number. The default optimizer is Adam at the
schedule's start rate; an explicit optimizer keeps its other settings.
Checkpoints store the schedule, so a resumed run continues it.
The schedule and loss reduction are checked against deepmd-kit's
`LearningRateExp` and `EnergyStdLoss` when the Python comparison is enabled.
Warmup and the other deepmd-kit schedules are not implemented.

## Scratch initialization

```julia
spec = SeE2ASpec(type_map=["Ar", "Kr"], rcut=6.0, rcut_smth=1.0,
                sel=[24, 24], embedding=[8, 16, 32], axis_neuron=8,
                fitting=[32, 32, 32], precision=Float64)
initial = initialize(spec, train; rng=Xoshiro(42))
run = fit(initial, train; steps=100, optimizer=Adam(1e-4))
```

Network initialization reuses DeepMD's layer initializer. Statistics
include padded zero slots and pool across neighbor slots by center species.
Radial means and standard deviations are computed from those values.
Angular means are zero and xyz share a pooled standard deviation.
Standard deviations have a default floor of 0.01. An absent center species
uses mean zero and standard deviation 0.1, matching deepmd-kit's default.

Species energy offsets solve the composition/total-energy equations with
a minimum-norm pseudoinverse. A warning reports rank deficiency, which
commonly occurs with fixed stoichiometry. Supply `energy_offsets=[...]`
to use explicit references. The offsets are stored in `st.out_bias` and
the fitting bias starts at zero. Actual neighbor counts are measured
before slot truncation. A warning reports inadequate `sel`. Diagnostics
are saved in `run.tree["training_initialization"]`.

`resnet_dt` sets residual time steps in the embedding networks and
`fitting_resnet_dt` (default: the same) in the fitting networks, like
deepmd-kit's `descriptor.resnet_dt` and `fitting_net.resnet_dt`.
`activation` chooses the hidden-layer activation (default `"tanh"`, any name
supported by DeepMD such as `"gelu"` or `"silu"`).
`initialize` also records the closest training neighbor distance in `run.tree["min_nbor_dist"]`
so exported models can be compressed directly with `compress(read_dp("fitted.dp"))`.

Use `warmstart(path; precision=Float32)` or `SeE2ASpec(...; precision=Float32)`
for single-precision parameters. Checkpoints require matching Julia, core,
trainer and Optimisers versions. Retain the environment manifest for
reproducible continuation.

## Verification and sources

The companion tests cover mixed gradients, synthetic fitting, partial labels,
absent species, ragged batches, dataset conventions and cache bounds, changed
data detection, checkpoint corruption, exact interrupted/resumed updates,
fresh-process inference, seeded scratch initialization, rank deficiency,
truncation, Float32 parameter preservation, learning-rate and loss-weight
schedules, deepmd-kit's loss normalization and restart across a decay step.

Set `DEEPMD_TRAINING_PYTHON` to a Python executable with deepmd-kit and
PyTorch to additionally test exported E/F/W, scratch normalization, the
learning-rate schedule and the loss value against that independent implementation. For example, in a shell:

```sh
DEEPMD_TRAINING_PYTHON=/path/to/python julia --project=. test/runtests.jl
```

The implementation follows Optimisers' explicit state/parameter update API
and DeePMD's fixed-composition NPY format. Checkpoint compatibility follows
Julia Serialization's version and type-definition constraints.
[Optimisers API](https://fluxml.ai/Optimisers.jl/stable/api/) ·
[DeePMD datasets](https://docs.deepmodeling.com/projects/deepmd/en/stable/data/data-conv.html) ·
[Julia Serialization](https://docs.julialang.org/en/v1/stdlib/Serialization/) ·
[DeePMD statistics implementation](https://github.com/deepmodeling/deepmd-kit/blob/v3.2.0/deepmd/dpmodel/utils/env_mat_stat.py)
