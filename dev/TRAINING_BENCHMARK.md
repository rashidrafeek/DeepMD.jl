# Ar/Kr scratch training on CPU

The benchmark trains Float64 `se_e2_a` models from scratch on analytic,
switched Lennard-Jones labels for 64-atom Ar/Kr frames. The data generator uses
seed 2024. The reference split regenerates the archived 540 training and 60
validation frames byte for byte. The trajectory split uses the same 600 frames
and withholds both complete 50-frame trajectories at 100 K / 1.04 box scale
and 180 K / 0.97 box scale. Its disjoint training and validation sets contain
500 and 100 frames, respectively.

Both implementations train with the archived deepmd-kit recipe, and all
checkpoints are scored by the same Julia `metrics` on the full validation set.
Julia matches deepmd-kit's accuracy and learning curve. In the original
timings below, deepmd-kit was about 1.4 times faster per update on one CPU thread
and used about a third of the memory. After the dual-number products and reused
arrays described under [Profile and dual-number products](#profile-and-dual-number-products),
Julia is about 1.7 times faster per update than deepmd-kit on one core of an idle
machine ([Idle-machine rerun](#idle-machine-rerun)). It still uses about twice
the memory and takes about 30 s before its first update. A later change, found on
192-atom water frames, makes Julia's updates about 1.35 times faster again on this
benchmark ([Water-sized frames](#water-sized-frames)), and evaluating the embedding
networks once for all padded neighbor slots about 1.4 times faster after that
([Padded neighbor slots](#padded-neighbor-slots)).

Benchmarks on the 192-atom liquid water dataset (50,000-update accuracy parity
and a clean paired timing run against deepmd-kit 3.0.1) are published in
[WATER_TRAINING_BENCHMARK.md](WATER_TRAINING_BENCHMARK.md).

## Matched deepmd-kit recipe

Both implementations use the archived recipe: 6 Å cutoff, 1 Å smoothing onset,
24 slots per species, embedding widths 8/16/32 without residual time steps,
axis width 8, fitting widths 32/32/32 with time steps, 20,000 updates of one frame each, Adam with deepmd-kit's
`exp` learning rate (2e-3 decaying to 1e-5 in steps every 500 updates), and
loss prefactors interpolated by `lr / start_lr` from 0.02/1000/0.02 to 2/1/1 for
energy/force/virial, with deepmd-kit's 1/N normalization of the energy and
virial terms. [Archived recipe](../test/fixtures/lj/input.json)
On the Julia side these are `ExponentialDecay`, `EFLoss(energy=0.02 => 2,
forces=1000 => 1, virial=0.02 => 1, intensive=false)` and
`SeE2ASpec(resnet_dt=false, fitting_resnet_dt=true)`. Companion tests check the
schedule and the loss value against deepmd-kit's `LearningRateExp` and
`EnergyStdLoss`.

Deepmd-kit 3.2.0 (PyTorch 2.12.0, Float64) trained with `dp --pt train`, saving
a checkpoint every 1,000 updates. Its seed-1 run reproduces the archived
`lj_binary.dp` exactly (validation RMSEs equal to 1e-15), which confirms that
the generated input is the archived recipe. Seed `s` sets deepmd-kit's network
and training seeds; in Julia it seeds weight initialization (`Xoshiro(s)`) and
shuffling (`Xoshiro(s + 1)`). Each deepmd-kit checkpoint was converted to `.dp`
and scored with the same Julia `metrics` as the Julia runs: unweighted RMSE over
all validation frames. These values differ from deepmd-kit's `lcurve.out`, which
averages per-batch RMSEs over one batch.

Remaining differences are the random streams, deepmd-kit's statistics from 10
frames per system (`data_stat_nbatch`) against the whole training split in
Julia, and sampling: deepmd-kit draws with replacement, while Julia shuffles
each epoch.

### Accuracy

Validation RMSE after 20,000 updates:

| Split | Seed | Implementation | Energy (eV/atom) | Force (eV/Å) | Virial (eV/atom) |
|---|---:|---|---:|---:|---:|
| Archived 540/60 | 1 | DeepMDMolly | 2.10e-4 | 3.66e-3 | 9.48e-4 |
| Archived 540/60 | 2 | DeepMDMolly | 2.49e-4 | 3.39e-3 | 8.44e-4 |
| Archived 540/60 | 3 | DeepMDMolly | 2.34e-4 | 3.39e-3 | 8.99e-4 |
| Archived 540/60 | mean ± sd | DeepMDMolly | 2.31e-4 ± 0.20e-4 | 3.48e-3 ± 0.16e-3 | 8.97e-4 ± 0.52e-4 |
| Archived 540/60 | 1 | deepmd-kit | 2.89e-4 | 4.37e-3 | 1.23e-3 |
| Archived 540/60 | 2 | deepmd-kit | 1.74e-4 | 3.45e-3 | 8.45e-4 |
| Archived 540/60 | 3 | deepmd-kit | 2.33e-4 | 2.96e-3 | 7.69e-4 |
| Archived 540/60 | mean ± sd | deepmd-kit | 2.32e-4 ± 0.58e-4 | 3.59e-3 ± 0.71e-3 | 9.48e-4 ± 2.5e-4 |
| Whole trajectories 500/100 | 1 | DeepMDMolly | 2.17e-4 | 4.23e-3 | 1.12e-3 |
| Whole trajectories 500/100 | 1 | deepmd-kit | 2.48e-4 | 4.56e-3 | 1.34e-3 |

The means agree within the spread between seeds. On the whole-trajectory
holdout, both implementations lose about 20% in force error compared with the
archived split.

### Learning curves

Validation RMSE on the archived split, mean ± standard deviation over seeds 1–3:

| Updates | Julia energy | deepmd-kit energy | Julia force | deepmd-kit force | Julia virial | deepmd-kit virial |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 3.2e-3 ± 1.3e-3 | 3.6e-3 ± 0.2e-3 | 7.5e-3 ± 0.3e-3 | 7.9e-3 ± 1.4e-3 | 7.5e-3 ± 0.6e-3 | 8.3e-3 ± 2.7e-3 |
| 2,000 | 3.8e-3 ± 2.4e-3 | 2.4e-3 ± 1.4e-3 | 7.1e-3 ± 1.6e-3 | 6.4e-3 ± 0.1e-3 | 3.8e-3 ± 0.7e-3 | 2.5e-3 ± 1.3e-3 |
| 3,000 | 1.7e-3 ± 0.9e-3 | 1.8e-3 ± 0.4e-3 | 5.0e-3 ± 0.4e-3 | 5.5e-3 ± 0.6e-3 | 1.9e-3 ± 0.6e-3 | 2.4e-3 ± 0.6e-3 |
| 5,000 | 1.0e-3 ± 0.9e-3 | 7.8e-4 ± 5.1e-4 | 4.3e-3 ± 0.3e-3 | 4.7e-3 ± 0.6e-3 | 2.0e-3 ± 0.8e-3 | 1.5e-3 ± 0.4e-3 |
| 10,000 | 4.7e-4 ± 1.5e-4 | 7.1e-4 ± 3.8e-4 | 3.7e-3 ± 0.2e-3 | 3.8e-3 ± 0.8e-3 | 1.4e-3 ± 0.3e-3 | 1.2e-3 ± 0.3e-3 |
| 15,000 | 1.9e-4 ± 0.7e-4 | 5.4e-4 ± 0.6e-4 | 3.5e-3 ± 0.2e-3 | 3.6e-3 ± 0.7e-3 | 1.0e-3 ± 0.1e-3 | 1.1e-3 ± 0.4e-3 |
| 20,000 | 2.3e-4 ± 0.2e-4 | 2.3e-4 ± 0.6e-4 | 3.5e-3 ± 0.2e-3 | 3.6e-3 ± 0.7e-3 | 9.0e-4 ± 0.5e-4 | 9.5e-4 ± 2.5e-4 |

Every 1,000-update checkpoint of every run is in each run's `metrics.csv`.

### Time and memory

The paired runs above shared the machine and include a suspension, so they are
not used for timing. Separate 3,000-update runs of the same recipe (archived
split, seed 1) ran alone on an otherwise idle machine, one thread each:

| Run | Steady updates/s | First update (s) | Process wall time (s) | CPU time (s) | Peak RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| DeepMDMolly | 25 | 43.1 | 192.9 | 192.3 | 1.48 |
| deepmd-kit, 4 data-loader workers (default) | 36 | 0.6 | 100.1 | 117.3 | 0.56 |
| deepmd-kit, `NUM_WORKERS=0` | 36 | 0.05 | 99.1 | 100.0 | 0.56 |

Steady rates are from updates 1,000–3,000: Julia's cumulative `fit` time and
deepmd-kit's logged time per 1,000 batches. Data-loader workers do not change
deepmd-kit's rate. At this size Julia is about 1.4 times slower per update. It
also spends about 80 s loading and compiling before the second update. Peak RSS
is the main process's, as reported by GNU Time. A full 20,000-update run takes
about 15 minutes in Julia and 10 minutes in deepmd-kit at these rates.

## Constant-rate baseline

The first benchmark used a simpler Julia recipe and fewer updates, before
schedules were available.

Both Julia runs use the same architecture (6 Å cutoff, 1 Å smoothing onset,
24 slots per species, embedding widths 8/16/32, axis width 8, fitting widths
32/32/32), residual time steps in both networks, one frame per update, Adam
at `1e-3` and constant energy/force/virial weights of 1/1/0.1. Weight
initialization uses Xoshiro seed 42 and shuffling uses seed 43. Normalization
and the rank-one composition fit use the training split for each run. Each run
performs 2,160 updates and evaluates held-out metrics at initialization, after
the first update, at each epoch boundary and at the final step.

The archived deepmd-kit model provides a quality reference on its original
validation split. Its original recipe used 20,000 updates, learning-rate and
loss-weight schedules, and disabled embedding time steps.
[Archived recipe](../test/fixtures/lj/input.json)

| Validation split | Model | Updates | Energy RMSE (eV/atom) | Force RMSE (eV/Å) | Virial RMSE (eV/atom) |
|---|---|---:|---:|---:|---:|
| Archived 540/60 | DeepMDMolly, initialized | 0 | 1.04400 | 0.0731638 | 0.0238584 |
| Archived 540/60 | DeepMDMolly, trained | 2,160 | 0.000974538 | 0.00887187 | 0.00224909 |
| Archived 540/60 | Archived deepmd-kit | 20,000 | 0.000288681 | 0.00436675 | 0.00122978 |
| Whole trajectories 500/100 | DeepMDMolly, initialized | 0 | 1.03906 | 0.0827378 | 0.0351673 |
| Whole trajectories 500/100 | DeepMDMolly, trained | 2,160 | 0.00112433 | 0.0105923 | 0.00329654 |

Deepmd-kit 3.2.0 with PyTorch 2.12.0 independently reproduced the archived
model's RMSE and the final RMSE of both Julia-exported models on their
respective validation splits. The timing and memory measurements come from
one fresh Julia process per split.

| Julia run | Wall time (s) | Peak RSS (GiB) | First update (s) | Warm updates/s |
|---|---:|---:|---:|---:|
| Archived split | 181.80 | 1.474 | 52.54 | 20.98 |
| Whole trajectories | 167.75 | 1.425 | 44.79 | 21.98 |

Warm throughput divides the 2,159 updates after the first by their
cumulative `fit` time. It includes the dataset checks at each chunk and
excludes held-out evaluation and export.

### Profile and dual-number products

Each update differentiates the energy twice: with respect to the displacements
for the forces (pass 1), then with respect to the parameters at dual-number
displacements whose partial carries the force and virial residuals (pass 2).
Warm timings of the matched recipe at aa87b68, one frame of 64 atoms and the
same frame replicated to 512 atoms, ms and MiB allocated per call:

| Stage | 64 atoms | 512 atoms |
|---|---:|---:|
| Geometry preparation | 0.22 / 0.3 | 1.2 / 2.2 |
| Pass 1 | 4.0 / 7.3 | 21 / 58 |
| Pass 2 | 44 / 33 | 223 / 247 |
| Whole frame gradient | 43 / 42 | 328 / 318 |
| Adam update | 0.23 / 0.06 | 0.24 / 0.06 |

Pass 2 took about 90% of each update. The hand-written derivatives accepted
only real arrays, so Zygote differentiated the generic code on dual numbers:
matrix products in generic loops, indexing pullbacks that fill whole arrays,
and about half of the time in allocation. The same parameter gradient of the
energy alone, through the hand-written derivatives, took 4.3 ms.

The dense layer, se_e2_a and energy fitting derivatives now also take arrays
of dual numbers with one partial. Their products are single BLAS calls on the
arrays' memory, read as real arrays with each element's value and partial in
adjacent rows (`mm` and `bmm` in `src/nn/dual.jl`). Pass 2's gradients agree
with the generic code's to 2e-15 (Float64) and 8e-7 (Float32) relative.

Training throughput of the matched recipe, seed 1, before and after, in
alternating fresh processes on the same machine. The machine was busy with
other work, so both rates are below the idle-machine 25 updates/s above:

| Code | Steady updates/s | First update (s) | Peak RSS (GiB) |
|---|---:|---:|---:|
| aa87b68 | 12.9, 14.8 | 111, 116 | 1.35, 1.38 |
| Dual-number products | 24.1, 22.3 | 63, 60 | 1.18, 1.17 |

Pass 2 still allocated about 21 MiB per call (its arrays hold two numbers per
element), and garbage collection took about 30% of training time. Under WSL2,
much of that cost is the large arrays that glibc returns to the operating system
and the next call faults back in.

### Reused temporary arrays

The same derivatives now take their temporary arrays (layer activations and
their gradients, products, slices of the environment matrix) from a
`DeepMDMolly.Workspace` when one is active. An evaluation's `k`th request gets
the array of the previous evaluation's `k`th request if its type and size match.
Training keeps one workspace per task for each kind of pass, so frames of one
size allocate the same arrays every update. Results (forces, parameter
gradients) stay newly allocated, and evaluations outside training are
unchanged. The gradients are identical, bit for bit, whether arrays are reused
or new.

Paired measurements on the same, less busy machine, before and after:

| | Frame gradient (ms) | GC per call (ms) | Allocated per call (MiB) | Updates/s | GC share of `fit` |
|---|---:|---:|---:|---:|---:|
| Dual-number products | 30.7, 31.2 | 11.2, 11.6 | 29.9 | 38.2, 42.6 | 32–36% |
| With workspaces | 16.9, 16.9 | 0.66, 0.71 | 5.5 | 60.9, 59.9 | 4–9% |

Frame gradients are averaged over 200 calls on 100 frames; updates/s is the best of
three 200-update chunks of `fit`. The first update took 26–31 s in both.

### Idle-machine rerun

The matched recipe (archived split, seed 1) ran for 3,000 updates on an otherwise
idle second machine, an Intel Xeon E5-2640 v4 with Julia 1.13.0. Each run was pinned
to one core with one Julia, BLAS and PyTorch thread, one after another. That
machine has deepmd-kit 3.0.1 with PyTorch 2.4.1, not the 3.2.0 of the runs above;
its recipe and data are the same, and the generated datasets are byte-identical.

| Run | Steady updates/s | First update (s) | Process wall time (s) | Peak RSS (GiB) |
|---|---:|---:|---:|---:|
| DeepMDMolly before these changes (`aa87b68`) | 19.7 | 55.8 | 235.6 | 1.60 |
| DeepMDMolly with both changes (`4244918`) | 51.4 | 28.6 | 113.7 | 1.33 |
| deepmd-kit, `NUM_WORKERS=0` | 30.9 | 0.1 | 106.0 | 0.60 |
| deepmd-kit, default data-loader workers on the same core | 27.2 | 0.8 | 120.0 | 0.60 |
| deepmd-kit on the GTX 1070 Ti | 24.1 | 2.0 | 138.9 | 1.28 |

Steady rates are from updates 1,000–3,000, as above: Julia's cumulative `fit` time
and deepmd-kit's logged wall time per 1,000 batches. (deepmd-kit's "average
training time" divides two intervals by all 3,000 batches, so it overstates the
rate.) The two Julia runs give the same validation errors at every checkpoint to
about 15 digits. The old code's ratio to deepmd-kit, 0.64, matches the 0.69 of
the laptop timings above. At 51 updates/s a 20,000-update run takes about 7.5
minutes in Julia and 11 minutes in deepmd-kit, counting Julia's start-up. On this
64-atom system the GPU does not help deepmd-kit.

### Water-sized frames

On deepmd-kit's water example (192 atoms, its `examples/water/se_e2_a` recipe), Julia
was slower than deepmd-kit per update: 0.58 s against 0.47 s on one core of the
second machine. A profile of one update on the laptop found three causes, all in the
force terms' parameter gradient and its input:

- **Type instability.** The prepared frame's type is not inferred, so the loop that
  builds the force residual dispatched dynamically on each of the 26,500 neighbor
  slots, about 150 ms of a 660 ms update. A function barrier and a scalar loop make
  it 0.1 ms.
- **Zygote's projection.** Zygote projects each `rrule`'s parameter tangent onto the
  parameter's type. For `Float64` parameters with dual-number tangents, that copies
  the tangents element by element: about a fifth of the pass. Training now chains the
  descriptor's and fitting's derivatives directly
  (`DeepMDMolly.model_parameter_pullback`), as `model_pullback` does for forces, and
  falls back to Zygote for models without it.
- **Real-by-dual products.** These multiplied a real form of the real factor that
  doubles the arithmetic. For large real factors (the fitting layers), the product
  now multiplies the dual factor's values and partials apart, copying them out and
  back. For small factors the copies cost as much as they save, so those keep the
  real form. (An earlier estimate that these products cost 4–5 times a real product
  was measured without a workspace; with one, the embedding's cost about 3 times.)

Paired timings on the laptop, alternating fresh processes, Float64, one thread. The
laptop was busy throughout, so only the pairs compare:

| | Water update (ms) | GC per update (ms) | Allocated (MiB) | Ar/Kr updates/s |
|---|---:|---:|---:|---:|
| Before (`4244918`) | 600, 642, 589 | 30–39 | 127 | 51.1, 49.8 |
| After | 462, 453 | 3–6 | 63 | 67.8, 68.6 |

The water update is `loss_and_gradient` on the first training frame, averaged over
15 calls; Ar/Kr is the best of three 200-update chunks of `fit` on the matched
recipe. Gradients equal the old code's to 1e-15 relative. In an earlier, also busy,
session, deepmd-kit 3.2's full training step on the same water frame took 524 ms on
this laptop, so Julia now looks somewhat faster at this size too; that comparison is
not paired.

On the second machine the gain was smaller. A 3,000-update run of `61c17d6`, on one core
beside the long water runs, took 0.551 and 0.545 s per update (updates 1,000–2,000 and
2,000–3,000), against 0.660 s for the older code on the same socket at the same time and
0.470–0.483 s for deepmd-kit 3.0.1 on the other socket: 1.20 times the older code, and
still about 1.1–1.15 times slower than deepmd-kit. After the padded-slot collapsing and
pass 1/2 optimizations below, a clean paired 1,500-update run at `bf88782` on that same
machine reached **0.3921 s/update** against deepmd-kit's **0.4652 s/update** (1.19× faster;
see [WATER_TRAINING_BENCHMARK.md](WATER_TRAINING_BENCHMARK.md)).

### Padded neighbor slots

A profile of the water update put 63% of it in the embedding networks, which ran on every
neighbor slot, padding included: 36% of water's slots and 69% of Ar/Kr's are padding.
Padding cannot simply be dropped, because its normalized environment row is
`-davg/dstd`, not zero, and contributes to the energy. But it does not depend on the
positions, and with deepmd-kit's statistics all padded slots of a center type in a
neighbor section get the same embedding input. The networks now run on the real slots
plus one row per distinct padded input (two on water); the padded slots copy that row's
output, and their gradients are summed into it. The contraction is unchanged. Results
agree with evaluating every slot to rounding (about 5e-16 relative in Float64, 3e-7 in
Float32); energies are identical. The derivative applies on CPU arrays wherever forces
come from the hand-written derivatives, in training and in inference; device arrays and
energy-only evaluation still evaluate every slot. More than 16 distinct padded inputs in
a block fall back to every slot.

Since the number of real slots changes from frame to frame, the workspace now reuses an
array's memory for any request of the same element type that fits in it (Julia 1.11 and
later), instead of only for the same size. Without this the embedding's buffers were
reallocated on every frame and the gain was lost. Datasets mixing structure sizes benefit
too.

Paired runs on the laptop, alternating fresh processes, Float64, one thread, with the
collapsing on and off (the same code otherwise):

| | Water update (ms) | Water forces, inference (ms) | Ar/Kr updates/s |
|---|---:|---:|---:|
| Every slot | 394, 383 | 102, 117 | 68.5, 77.0 |
| Padding collapsed | 301, 307 | 94, 87 | 105.3, 104.0 |

The water update is `frame_gradient` averaged over eight training frames (best of four
rounds); forces are `evaluate` on the same frames; Ar/Kr is 2,000 updates of `fit` on the
matched recipe after a one-update warm-up.

## Reproduce

Run from the repository root with NumPy and the companion project installed.
The recorded environment used Julia 1.13.1, NumPy 2.5.3, Optimisers 0.4.11,
Zygote 0.7.18 and ForwardDiff 1.5.0. Both timed runs used one Julia thread
and one OpenBLAS thread on an AMD Ryzen 5 5625U under WSL.
[Companion project setup](../lib/DeepMDMollyTraining/README.md)

```sh
work=test/fixtures/lj/data/native_benchmark
mkdir -p "$work"
python test/fixtures/lj/generate_data.py --output "$work/datasets" --trajectory-holdout

export OPENBLAS_NUM_THREADS=1
for split in reference trajectory; do
    mkdir -p "$work/$split"
    /usr/bin/time -o "$work/$split/resources.txt" -f 'elapsed_seconds=%e\npeak_rss_kib=%M' \
        julia --startup-file=no --threads=1 --project=lib/DeepMDMollyTraining \
        dev/benchmarks/training_lj.jl "$work/datasets" "$split" 2160 "$work/$split" \
        2>&1 | tee "$work/$split/run.log"
done
```

This reproduces the constant-rate baseline. The matched recipe adds the
`deepmd` recipe argument and a seed to the Julia driver, and runs deepmd-kit
through `training_lj_deepmd.py` (in the same directory) with a Python that has
deepmd-kit. It then scores the deepmd-kit checkpoints:

```sh
export OMP_NUM_THREADS=1 DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1
for seed in 1 2 3; do
    out=$work/recipe/julia/reference/seed$seed
    julia --startup-file=no --threads=1 --project=lib/DeepMDMollyTraining \
        dev/benchmarks/training_lj.jl "$work/datasets" reference 20000 "$out" deepmd $seed
    run=$work/recipe/deepmd/reference/seed$seed
    python dev/benchmarks/training_lj_deepmd.py config "$work/datasets" 20000 $seed "$run"
    (cd "$run" && dp --pt train input.json)
    python dev/benchmarks/training_lj_deepmd.py convert "$run"
    julia --startup-file=no --project=lib/DeepMDMollyTraining \
        dev/benchmarks/training_lj_score.jl "$work/datasets" "$run"
done
```

For the trajectory split, pass `trajectory` to the Julia driver and
`$work/datasets/trajectory` to the deepmd-kit config and the scorer.
The recorded matched runs used deepmd-kit 3.2.0 and PyTorch 2.12.0.

The driver writes a checkpoint and a `.dp` export per run and verifies that
reloading the export reproduces the final held-out metrics. It also writes the
validation metrics at each checkpoint step to `metrics.csv`. GNU Time reports
wall time and peak RSS for each Julia process, including compilation,
validation and export. The logged cumulative fit times cover `fit` calls.
