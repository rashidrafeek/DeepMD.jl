# Ar/Kr scratch training on CPU

The benchmark trains Float64 `se_e2_a` models from scratch on analytic,
switched Lennard-Jones labels for 64-atom Ar/Kr frames. The data generator uses
seed 2024. The reference split regenerates the archived 540 training and 60
validation frames byte for byte. The trajectory split uses the same 600 frames
and withholds both complete 50-frame trajectories at 100 K / 1.04 box scale
and 180 K / 0.97 box scale. Its disjoint training and validation sets contain
500 and 100 frames, respectively.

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

## Results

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

## Next performance step

Profile the CPU path first. The measured warm rate was about 21–22 updates/s
on this 64-atom system, and the first update consumed 45–53 seconds. Profile
warm geometry preparation, mixed differentiation and allocations separately
from the first call, then repeat at a larger atom count. Benchmark a compiled
backend if mixed differentiation dominates on representative workloads.
Compare it at matched optimization settings and validation error using the
same splits. The archived deepmd-kit recipe provides an accuracy reference
at a different update budget and with different schedules.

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

The driver writes a checkpoint and a `.dp` export per run and verifies that
reloading the export reproduces the final held-out metrics. GNU Time reports
wall time and peak RSS for each Julia process, including compilation,
validation and export. The logged cumulative fit times cover `fit` calls.
