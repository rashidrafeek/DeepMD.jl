2026-10-19, AMD Ryzen 5 5625U with Radeon Graphics (6 cores, 12 hardware threads). DeepMDMolly 6000730 on Julia 1.13.1; deepmd-kit 3.2.0 with TensorFlow 2.21.0. Median time per evaluation, in ms.

Plain model:

| Atoms | DeepMDMolly, 1 thread | DeepMDMolly, 6 threads | deepmd-kit, 1 thread | deepmd-kit, best multithreaded |
|---|---|---|---|---|
| 192 | 199 | 112 | 104 | 77 (6 TensorFlow threads) |
| 1536 | 1078 | 576 | 1334 | 821 (6 TensorFlow threads) |
| 12288 | 7746 | 3891 | 12742* | 7128* (defaults) |

Compressed model:

| Atoms | DeepMDMolly, 1 thread | DeepMDMolly, 6 threads | deepmd-kit, 1 thread | deepmd-kit, best multithreaded |
|---|---|---|---|---|
| 192 | 37 | 14 | 39 | 36 (6 TensorFlow threads) |
| 1536 | 292 | 137 | 346 | 266 (6 TensorFlow threads) |
| 12288 | 2066 | 934 | 4834 | 3022 (6 TensorFlow threads) |

\* deepmd-kit's times from an earlier run (2026-10-15), with the same models and versions; see environment.txt.

deepmd-kit's time divided by DeepMDMolly's (above 1, DeepMDMolly is faster), on one thread and with the fastest multithreaded setting of each:

| Model | Atoms | 1 thread | Multithreaded |
|---|---|---|---|
| plain | 192 | 0.52 | 0.69 |
| plain | 1536 | 1.24 | 1.43 |
| plain | 12288 | 1.64* | 1.83* |
| compressed | 192 | 1.04 | 2.59 |
| compressed | 1536 | 1.19 | 1.94 |
| compressed | 12288 | 2.34 | 3.24 |

DeepMDMolly's results match deepmd-kit's: |ΔE| ≤ 3e-10 eV, |ΔF| ≤ 6e-13 eV/Å and |ΔW| ≤ 3e-9 eV. Garbage collection takes 8-58% of DeepMDMolly's time.
