# Native training for DeepMDMolly

## Package decision

Build `DeepMDMollyTraining.jl` in `lib/DeepMDMollyTraining/`, with its own project, tests and dependency on DeepMDMolly. Start with fine-tuning a standard, uncompressed `se_e2_a` energy model on CPU. Follow with initialization from a Julia model specification. Keep model mathematics, model serialization and inference in the parent. This lets the two packages evolve in the same pull request while users of Molly or AtomsCalculators can install the evaluator alone.

| Organization | Cost and benefit | When to choose it |
|---|---|---|
| Submodule in the parent | Easiest access to internals. A module alone gives no independent dependency resolution or compatibility bounds. | A small fitting-head-only experiment. |
| Parent package extension | Can load backend methods conditionally. Data types, model specifications, checkpointing and a multi-dependency training API still need a clear owner. | An accelerator integration with a small dispatch surface. |
| Companion package in this repository | Adds one project, a core compatibility bound and a CI job. Shared fixtures and coordinated changes make drift detectable. | Recommended for a supported trainer. |
| Independent repository | Separate ownership and release cadence, with cross-repository coordination for changes to geometry and export. | Revisit when the model/trainer interface has stabilized or other models use the trainer. |

The current `src/` contains 7,297 physical Julia lines, including precompilation and I/O. A planning allowance for the single-descriptor CPU release is roughly 100–300 additional core lines for a preparation interface and model-tree mapping, and 700–1,500 companion lines for data, differentiation, fitting, checkpoints and scratch setup, excluding tests and documentation. Re-estimate after the mixed-gradient and export prototypes. Duplicating a descriptor or maintaining a second set of hand-written parameter and force derivatives would dominate maintenance even if the first implementation were small.

## What the current code supplies

- `src/model.jl` exposes `load_model` and represents a potential as `(model, ps, st)`. The LuxCore call `model((D, ctx), ps, st)` returns atomic energies and state. `ps` contains the embedding and fitting networks. Descriptor statistics, fitting energy biases and output shifts live in `st`. Update only the selected leaves of `ps` and retain imported state for fine-tuning.
- `src/calculator.jl` prepares model-order atoms, padded displacements and context. `evaluate` adds caching, optimized CPU/device paths, host transfers and output reordering. Expose a narrow, qualified core API returning an owned prepared frame usable across parameter updates. Keep differentiation below the calculator. Keep one source of truth for masks, type ordering, exclusions and periodic neighbors.
- `src/nn/layers.jl`, `src/descriptors/se_e2_a.jl` and `src/fitting/energy.jl` already have parameter-aware derivatives. `test/pullbacks.jl` compares first-order parameter gradients with a generic path, including absent species. The inference `model_pullback` exposes the displacement cotangent. The Zygote extension closes over parameters when computing forces. Neither contract promises a derivative of forces with respect to parameters.
- `src/io/dpfile.jl` writes a serialized dictionary. Loading a model and updating its Julia parameter arrays does not update the source tree. Implement and test the reverse variable mapping for supported models, including optional biases, residual time steps, precision, axis orientation, statistics and both energy shifts. Preserve unmodified metadata from the imported tree. An export test must actually change weights.

## Differentiation and backend choice

A CPU Float64 check on the shipped `lj_binary.dp` model used the 64-atom `frame_0` in `lj_reference.h5` with Julia 1.13.1. For the scalar observable `F[1,1] + 0.1 W[1,2]`, the ForwardDiff/Zygote mixed derivative was 0.059907234121 for a fitting weight and −0.322521189994 for an embedding weight. Independent central differences of `evaluate` at weight perturbations of ±1e-5 gave 0.059907234119 and −0.322521189998. Each weight was the entry with the largest absolute mixed derivative in its respective first-layer matrix. This exercises the actual neighbor ordering, public force convention, dense network implementation and both parameter blocks.

On the same frame, a second check used all analytic energy, force and virial labels with the reductions specified below and unit weights. Along one Gaussian direction across the full parameter tree (Xoshiro seed 42), the loss derivative was −6.112535e-6 by AD and −6.112554e-6 by centered finite differences (step 1e-6). One Optimisers.jl Adam update with learning rate 1e-6 reduced the loss from 1.456356e-5 to 1.449158e-5. Zygote returned `nothing` for unused leaves such as disabled time steps. Matching the gradient tree to parameter shapes and supplying zero tangents for those leaves made the update work. This was one CPU Float64 step on one frame. Convergence, throughput, restart and export remain implementation milestones.

For one fixed frame let `G = ∂E/∂D`. The existing force assembly adds each slot's gradient to the center and subtracts it from the neighbor. The internal virial is `W = −Σ D ⊗ G`. An energy-only loss uses one first-order parameter gradient. Force and virial losses need mixed derivatives of energy with respect to a displacement and a weight.

1. Compute predictions and the loss cotangents `c = ∂L/∂E`, `a = ∂L/∂F` and `B = ∂L/∂W`. Put force cotangents in model order. For a real slot from atom i to j, form `u = aᵢ − aⱼ − BᵀDᵢⱼ`. Give padded slots a zero direction.
2. At fixed geometry, the parameter gradient is `c ∇ps E + ∂ε ∇ps E(ps, D + εu)|₀`. Hold the loss cotangents and u fixed in this calculation. A single ForwardDiff dual direction through a Zygote parameter pullback can return both terms. Cost scales with one directional derivative per frame, without materializing a force-by-parameter Jacobian. An energy-only batch can skip this entire mixed-derivative path.
3. Check the calculation on a real model before implementing the optimizer loop. Watch for concrete Float dispatch, mutation inside custom rules, zero tangents for absent types, and conversion of dual parameter cotangents back to ordinary floats. A numerically plausible zero is a failure when finite differences are nonzero.
4. Benchmark Reactant + Enzyme as an optional compiled backend. Prepare topology on the host, then gather displacements from coordinates with fixed neighbor indices, periodic image offsets and masks inside the differentiated kernel. Deform both positions and cell for strain. Today's `PaddedNeighbors` stores D, indices and masks, so supply image offsets or reconstruct displacements from a stored reference plus coordinate/strain increments. Avoid a dense atom-by-slot scatter matrix. Bucket by atom count, species ranges, slot counts and batch shape, and measure compilation count on real systems.

The repository's CPU Float64 experiment used a 5,921-parameter toy model on 128 atoms. Its directional mixed derivative matched finite differences to about 1.4e-9 relative error. Warm CPU times were about 43–45 ms for ForwardDiff/Zygote and 10.7 ms for compiled coordinate/strain differentiation. Direct nested Enzyme and Zygote-over-Zygote failed in that environment. These results prioritize experiments. Record first-call time, warm steps/s, peak memory and recompilations on the actual implementation, separately for Float64, Float32 and each device. [Repository experiment](ad_spike/RESULTS.md)

## Julia dependencies

| Package | Proposed role |
|---|---|
| LuxCore | Keep the existing explicit parameter/state model. Full Lux training utilities become attractive if several backends share a standard training step. The mixed derivative and frame conventions still need package-specific code. |
| Zygote + ForwardDiff | First CPU candidates for parameter reverse mode and a single geometry tangent. Keep backend selection independent of the inference calculator's backend. |
| Optimisers.jl | Use Adam through `setup` and `update` on the parameter tree. Verify traversal of vectors of per-species nets, empty leaves and unused gradients. Expose the optimizer rule to callers. [Optimisers.jl](https://fluxml.ai/Optimisers.jl/stable/) |
| NPZ.jl | Read standard DeePMD `set.*/*.npy` arrays one set at a time. Remap system-local type names and test flattened axis ordering against the fixture generator. [NPZ.jl](https://github.com/fhs/NPZ.jl) · [DeePMD dataset conventions](https://docs.deepmodeling.com/projects/deepmd/en/v2.2.8/data/data-conv.html) |
| MLUtils.jl | Accept ordinary frame iterators first. Add DataLoader or custom collation when shuffling, parallel loading or homogeneous minibatches justify it. [MLUtils data loaders](https://juliaml.github.io/MLUtils.jl/dev/guide/dataloader/) |
| Reactant + Enzyme | Put compiled training behind a companion extension after it passes CPU parity, memory and compile-cost tests. Maintain an independent trainer Julia compatibility range. The core declares Julia 1.10 compatibility and the repository spike used 1.13.1. [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) · [Enzyme higher derivatives](https://enzyme.mit.edu/julia/stable/generated/autodiff/) · [Julia package extensions](https://pkgdocs.julialang.org/v1/creating-packages/) |

## Proposed user interface

The following illustrates the proposed companion API.

```julia
using DeepMDMolly, DeepMDMollyTraining, Optimisers, Random

train = DeepMDDataset("data/train")
valid = DeepMDDataset("data/valid")
initial = warmstart("lj_binary.dp")
loss = EFLoss(energy=1.0, forces=1.0, virial=0.0)
run = fit(initial, train; validation=valid, loss, optimizer=Adam(1e-3),
          steps=2_000, batchsize=1, rng=Xoshiro(42))

pot = DeepPotential(run.model, run.ps, run.st)
save_model("fitted.dp", run)
save_checkpoint("run.h5", run)
continued = fit(resume("run.h5"), train; validation=valid, steps=500)
```

`warmstart` owns the source schema, parameters and fixed normalization. For scratch training, substitute `initialize(spec, train; rng)` with a typed `SeE2ASpec` specifying type map, cutoff/smoothing, per-type slot counts, embedding widths, axis width and fitting widths. Both initializers feed the same training loop. Provide a one-batch `loss_and_gradient(initial, batch, loss)` for custom loops and diagnostics. Return component metrics, steps and optimizer state. Resuming above means 500 additional updates.

Accept an iterable of `TrainingFrame(coords, cell, types; energy, forces, virial)` as an alternative to an on-disk dataset. Follow `evaluate` by using Å and eV, 3 × N coordinates and forces in input order, cell vectors in columns or `nothing`, 1-based type IDs, and a 3 × 3 total virial in eV. At the disk boundary handle zero-based types, cell layout, `nopbc` and the DeePMD virial transpose exactly once. Test with a nonsymmetric sentinel tensor because ordinary symmetric virials can hide a transpose error. Require an explicit type map if the dataset lacks species names.

For each labeled frame, square the per-atom energy error, average squared force errors over 3N components, and average squared per-atom virial errors over nine components. Average each term over the frames carrying its label, then apply its weight. Track separate label counts, skip missing components and reject a run with no usable labels for a requested term. Report unweighted validation RMSE with units and the reduction. These defaults are configurable. Reproducing a DeePMD training recipe requires explicit loss normalization, sampling and learning-rate/prefactor schedules.

## Implementation sequence and acceptance criteria

Step 1 is implemented in `test/training_gradients.jl` and runs in the normal
test suite. All 344 assertions passed locally on Julia 1.13.1, including the
absent-species case. Derivation, research references and coverage details are in
[the gradient validation report](TRAINING_GRADIENTS.md).

Steps 2–4 are implemented in [DeepMDMollyTraining](../lib/DeepMDMollyTraining/README.md).
The companion owns CPU fine-tuning, indexed NPY datasets, versioned checkpoints,
trained-model export and seeded scratch initialization. Local validation passed
86 assertions through Pkg.test, including exact interrupted/resumed optimization
and independent deepmd-kit 3.2/PyTorch E/F/W and normalization comparisons.
Six additional converted-Float32 export checks passed, including metadata and
independent E/F/W checks. The metadata regressions are also included in the
companion test suite. Float64 and Float32 parameter paths are covered.
Optimizer configuration, state and loss weights are preserved on resume.
Checkpoints use an HDF5 container with a
version-checked Julia serialization payload, requiring the same Julia and package
versions. Julia 1.10 coverage is configured in CI.

The full core package suite also passed all 6,237 assertions on Julia 1.13.1
(23 minutes 52 seconds including compilation and multithreaded subprocesses).
The companion passed through Pkg.test with the independent Python checks enabled.
Local verification used CPU execution. The first core dependency-resolution attempt
encountered a TLS certificate error, and the successful run resolved from installed
packages in offline mode.

Step 5 is complete. The companion reproduces deepmd-kit's `exp` learning rate,
its interpolated loss prefactors and its 1/N energy/virial normalization, and
tests check them against deepmd-kit's `LearningRateExp` and `EnergyStdLoss`.
With the archived recipe (20,000 updates), Julia and deepmd-kit 3.2 train from
scratch on the same Ar/Kr data and are scored by the same metrics on every
1,000-update checkpoint. Over seeds 1–3 on the archived split, the final
validation RMSEs are 2.31e-4 vs 2.32e-4 eV/atom (energy), 3.48e-3 vs 3.59e-3
eV/Å (force) and 8.97e-4 vs 9.48e-4 eV/atom (virial), Julia first. The learning
curves agree within the spread between seeds, and the whole-trajectory holdout
gives the same picture. At completion of Step 5, deepmd-kit was about 1.4 times
faster per update on one CPU thread (36 against 25 updates/s) and used about
0.56 against 1.48 GiB, with Julia spending about 80 s compiling first.
Subsequent CPU optimizations—dual-number BLAS products, reusable workspaces,
direct `model_pullback` / `model_parameter_pullback` chaining and collapsed
padded neighbor slots—raised matched single-core Ar/Kr throughput on an idle
Xeon from 19.7 to 51.4 updates/s (against deepmd-kit 3.0.1's 30.9 updates/s,
with further laptop gains to ~104–105 updates/s after water-frame and padding
optimizations), cut first-update compilation to ~29 s, and reduced per-call
training allocations from 29.9 to 5.5 MiB; peak RSS (~1.33 vs 0.60 GiB) remains
higher. The companion also exposes `activation` on `SeE2ASpec`, records
`min_nbor_dist` for `compress`, accepts a per-step `callback` in `fit`, and
provides `refresh!` for cached datasets. The dedicated training CI job runs the
companion suite on Julia 1.10 and the latest release. The constant-rate
baseline that preceded the schedules is kept in the same report.
[Ar/Kr training benchmark](TRAINING_BENCHMARK.md)

The 192-atom liquid water benchmark (`examples/water/se_e2_a`, 320 train / 80
validation frames, 50,000 updates, seeds 1–2) is also complete: DeepMDMolly
reaches `6.59e-4 ± 0.38e-4` eV/atom energy and `6.68e-2 ± 0.28e-2` eV/Å force
RMSE against deepmd-kit 3.0.1's `6.47e-4 ± 0.25e-4` eV/atom and
`6.83e-2 ± 0.02e-2` eV/Å (exported `.dp` models match deepmd-kit to `1e-15`).
In a clean paired 1,500-update run on one Xeon E5-2640 v4 core at `bf88782`,
DeepMDMolly runs at `0.3921 s/update` (`2.55 updates/s`, `24.0 s` first update,
`2.18 GiB` peak RSS, `698 s` total wall time) against deepmd-kit 3.0.1's
`0.4652 s/update` (`2.15 updates/s`, `1.03 GiB` peak RSS, `733 s` total wall time).
[Water training benchmark](WATER_TRAINING_BENCHMARK.md)

| Step | Deliverable and check before proceeding |
|---|---|
| 1. Establish gradient coverage | On `lj_binary.dp`, validate E-only, F-only, W-only and combined loss derivatives with central differences along multiple parameter directions in both embedding and fitting blocks. Use Float64, several perturbation sizes, a skew cell, shuffled atoms and absent types. Compare E/F/W with `evaluate`. If the mixed derivative fails, ship energy-only scope independently and isolate the failing primitive before committing to a force backend. |
| 2. Fine-tune one model | Add the companion project, frame preparation, Adam and a minimal loop. Start with one frame per step and average per-frame gradients for ragged minibatches. Train and validate separately. Overfit a small synthetic set, verify finite nonzero updates in both blocks, and check that absent species stay fixed on the first Adam step. |
| 3. Data, restart and deployment | Load the fixed-composition-per-system NPY format, check dimensions, periodicity and type maps, bound the cache by frame/set count. Save versioned architecture, parameters, state, optimizer moments, step, RNG, sampler position, loss/schedule and data identity to a checkpoint by atomic replacement. Check interrupted vs uninterrupted CPU updates. Reload a trained `.dp` in a clean inference environment and compare E/F/W with the in-memory trained model and independently with deepmd-kit. |
| 4. Scratch training | Implement the minimal spec, seed and precision conversions, training-split descriptor statistics (respect symmetry, padding and a documented std floor), and species energy offsets fitted to total energy and composition. Report rank deficiency for fixed stoichiometry and use a documented minimum-norm solution or supplied references. Store the offset in one designated state field to prevent double counting. Compare stats and initialized energies against a small DeePMD example and report neighbor-slot truncation. |
| 5. Physical and performance validation | Regenerate the 600-frame Ar/Kr data using `test/fixtures/lj/generate_data.py`. Only three reference frames and the fitted model are committed. Fit against analytic labels, publish validation energy/force/virial RMSE and wall time on the same split as the reference recipe. For generalization claims also hold out entire trajectories. The existing deepmd-kit fit gives context at about 2e-4 eV/atom and 4e-3 eV/Å. Add a dedicated training CI job and run the existing inference suite and representative inference benchmarks after core changes. |
| 6. Expand by measured demand | Add the compiled backend if its warm speed and memory repay compilation on the target dataset. Measure end-to-end time for a full run. Then qualify `se_e2_r` and other descriptors individually. DPA-2/3 require whole-structure message passing. Compressed nets store tables with empty parameter trees, so train dense weights before compression. TensorFlow import semantics, auxiliary labels/inputs, hybrid/ZBL and distributed training each need explicit coverage. |

The first release decision is whether a full force-loss update on a real uncompressed model is accurate, maintainable and affordable. The scratch builder, additional descriptors and accelerator support can each proceed on their own evidence after that.
