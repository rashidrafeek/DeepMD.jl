2026-10-15, AMD Ryzen 5 5625U with Radeon Graphics (6 cores, 12 hardware threads). DeepMDMolly 8b4781e on Julia 1.13.1; deepmd-kit 3.2.0 with TensorFlow 2.21.0. Median time per evaluation, in ms.

Plain model:

| Atoms | DeepMDMolly, 1 thread | DeepMDMolly, 6 threads | deepmd-kit, 1 thread | deepmd-kit, best multithreaded |
|---|---|---|---|---|
| 192 | 218 | 112 | 101 | 74 (6 TensorFlow threads) |
| 1536 | 1499 | 711 | 1306 | 777 (defaults) |
| 12288 | 10091 | 5027 | 12742 | 7128 (defaults) |

Compressed model:

| Atoms | DeepMDMolly, 1 thread | DeepMDMolly, 6 threads | deepmd-kit, 1 thread | deepmd-kit, best multithreaded |
|---|---|---|---|---|
| 192 | 87 | 38 | 44 | 36 (6 TensorFlow threads) |
| 1536 | 740 | 422 | 312 | 270 (6 TensorFlow threads) |
| 12288 | 6278 | 2964 | 3531 | 2937 (6 TensorFlow threads) |

deepmd-kit's time divided by DeepMDMolly's (above 1, DeepMDMolly is faster), on one thread and with the fastest multithreaded setting of each:

| Model | Atoms | 1 thread | Multithreaded |
|---|---|---|---|
| plain | 192 | 0.46 | 0.67 |
| plain | 1536 | 0.87 | 1.09 |
| plain | 12288 | 1.26 | 1.42 |
| compressed | 192 | 0.51 | 0.95 |
| compressed | 1536 | 0.42 | 0.64 |
| compressed | 12288 | 0.56 | 0.99 |

DeepMDMolly's results match deepmd-kit's: |ΔE| ≤ 3e-10 eV, |ΔF| ≤ 6e-13 eV/Å and |ΔW| ≤ 3e-9 eV. Garbage collection takes 16-56% of DeepMDMolly's time.
