# First training milestone

The executable regression is `test/training_gradients.jl`, included in the normal
package test suite before Molly loads. Run it with `Pkg.test()`. It uses existing
test dependencies and committed fixtures.

## Method

For fixed neighbor topology the energy is E(p,D), the force assembly is a linear
map A applied to G = ∂E/∂D, and W = −Σ D ⊗ G. With loss cotangents c, a and B
for total energy, forces and total virial, define each real neighbor slot's
direction as uᵢⱼ = aᵢ − aⱼ − BᵀDᵢⱼ. Then

```math
\nabla_p L = c\nabla_p E +
  \left.\frac{d}{d\epsilon}\nabla_p E(p,D+\epsilon u)\right|_{\epsilon=0}.
```

The implementation computes the displacement gradient with Zygote, assembles
forces with the package's existing force routine, and seeds one ForwardDiff dual
direction through a Zygote parameter gradient. c and u are computed beforehand
and held fixed. Each resulting parameter cotangent contains the energy gradient
in its value and the mixed derivative in its tangent. Unused leaves become
shape-matched zeros, including empty bias/time-step arrays. A dedicated dual tag
identifies this directional calculation.

This follows the chain rule directly and avoids constructing a full force
Jacobian. The virial depends explicitly on D, but D is fixed when differentiating
with respect to p, so only its dependence through G contributes.

Zygote documents mutation and second-derivative limitations, including custom
rules that may fail under further differentiation. The implementation exercises
the real model's dual-number path and checks its result against public inference.
ForwardDiff documents generic numeric storage requirements and perturbation
tags. Both informed the decision to differentiate the energy kernel with explicit
parameters and to keep geometry preparation outside that derivative. [Zygote
limitations](https://fluxml.ai/Zygote.jl/stable/limitations/) · [ForwardDiff advanced
usage](https://juliadiff.org/ForwardDiff.jl/stable/user/advanced/) · [ForwardDiff
limitations](https://juliadiff.org/ForwardDiff.jl/stable/user/limitations/)

## Coverage and acceptance

The trained `lj_binary.dp` model supplies both embedding and fitting networks.
The original 64-atom periodic frame uses analytic fixture labels. The shuffled
frame uses the same labels in shuffled atom order. A sheared triclinic frame and
an all-Ar frame use independently perturbed prediction targets to provide sizable
residuals. The latter has an absent Kr species. A nonsymmetric target virial
makes a transpose mistake observable.

For every frame, the test checks energy-only, force-only, virial-only and combined
losses. Each loss has two seeded Gaussian directions in each parameter block and
three centered-difference step sizes (1e-3, 3e-4 and 1e-4). Directions have unit
Euclidean norm and affect all
leaves in their block. The finite-difference objective reconstructs a calculator
and calls public `evaluate` on fresh parameter trees. This independently checks
the optimized inference implementation against mixed differentiation.

Predicted energy, forces and virial must agree with public inference. Every
gradient leaf must be finite, absent-species first-layer networks must have zero
gradients, and directional derivatives must pass at every step size. The
directional tolerance is relative 2e-4 plus absolute 2e-9, allowing finite
difference cancellation in the already well-fitted physical frame. Agreement at
several step sizes guards against a favorable single perturbation.

This milestone qualifies CPU Float64 differentiation for this uncompressed
descriptor. The helper remains in the test suite while the companion trainer
API is designed in the next milestone. Model initialization, optimizer loops,
checkpointing, GPU performance and other descriptors each have separate
acceptance criteria in `TRAINING_PLAN.md`.

## Verified result

On Julia 1.13.1 in WSL, all 344 assertions passed in 71.2 seconds including
compilation. The suite explicitly requires nonzero directional derivatives,
finite gradient leaves and zero weights' gradients for unused species networks.
It covers 192 centered differences across the four frames. Float64 CPU is the
validated scope. The full inference suite and Julia 1.10 compatibility were
outside this local run.
