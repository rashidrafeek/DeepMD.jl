# Shared pieces of the autodiff spike: test problem, loss, reference values.

using Zygote, ForwardDiff, Optimisers
using Printf, Random, LinearAlgebra
include("toy.jl")

const PE, PF, PV = 1.0, 1.0, 0.1

function timeit(f; n=5)
    f()
    return minimum(@elapsed(f()) for _ in 1:n)
end

function attempt(f, label)
    try
        return f()
    catch err
        msg = first(sprint(showerror, err), 400)
        println(rpad(label, 34), "FAILED: ", replace(msg, '\n' => ' '))
        return nothing
    end
end

flat(g) = Optimisers.destructure(g)[1]

loss_from(E0, F, W, ref) =
    PE * (E0 - ref.E)^2 + PF * sum(abs2, F .- ref.F) + PV * sum(abs2, W .- ref.W)

# u such that ⟨u, G⟩ = ⟨∂L/∂F, F(G)⟩ + ⟨∂L/∂W, W(G)⟩, for the derivative trick below.
function adjoint_direction(F, W, D, nlist, ref)
    nnei, nat = size(nlist)
    w = 2PF .* (F .- ref.F)
    V = 2PV .* (W .- ref.W)
    wj = reshape(w[:, vec(nlist)], 3, nnei, nat)
    VD = reshape(transpose(V) * reshape(D, 3, :), 3, nnei, nat)
    return (reshape(w, 3, 1, nat) .- wj) .- VD
end

# Reference loss: inner Zygote gradient only, never differentiated.
function true_loss(model, ps, st, D, sys, ref)
    E0, back = Zygote.pullback(d -> toy_energy(model, ps, st, d, sys.mask), D)
    G = only(back(1.0))
    return loss_from(E0, forces_from_grad(G, sys.nlist), virial_from_grad(G, D), ref)
end

# Test problem: model, system, finite-difference forces, labels for the loss and
# a finite-difference directional derivative of the loss along v.
function make_problem(; natoms=128)
    rng = Xoshiro(1)
    model = toy_model()
    ps, st = toy_setup(rng, model)
    sys = random_system(rng; natoms)
    D = edge_vectors(sys.x, sys.nlist, sys.shift)
    energy(d) = toy_energy(model, ps, st, d, sys.mask)

    h = 1e-5
    E_of_x(x) = energy(edge_vectors(x, sys.nlist, sys.shift))
    probes = [(rand(rng, 1:3), rand(rng, 1:natoms)) for _ in 1:4]
    F_fd = map(probes) do (a, i)
        xp, xm = copy(sys.x), copy(sys.x)
        xp[a, i] += h
        xm[a, i] -= h
        -(E_of_x(xp) - E_of_x(xm)) / 2h
    end

    # Labels: the model's own outputs, perturbed so the loss is nonzero.
    G = only(Zygote.gradient(energy, D))
    F0, W0 = forces_from_grad(G, sys.nlist), virial_from_grad(G, D)
    ref = (; E=energy(D) + 0.3, F=F0 .+ 0.1 .* randn(rng, size(F0)), W=W0 .+ 0.1 .* randn(rng, 3, 3))

    θ0, re = Optimisers.destructure(ps)
    v = randn(rng, length(θ0))
    L(θ) = true_loss(model, re(θ), st, D, sys, ref)
    hθ = 1e-6
    dL_fd = (L(θ0 .+ hθ .* v) - L(θ0 .- hθ .* v)) / 2hθ

    println("Julia $(VERSION), $(Threads.nthreads()) thread(s); toy model with $(length(θ0)) parameters, $(nameof(DenseLayer)) layers")
    println("$(natoms) atoms, $(size(D, 2)) neighbor slots, $(Int(sum(sys.mask))) real pairs\n")
    return (; model, ps, st, sys, D, energy, probes, F_fd, ref, v, dL_fd,
              t_energy=timeit(() -> energy(D)), t_loss=timeit(() -> L(θ0)))
end

function report_forces(name, G, t, p)
    F = forces_from_grad(G, p.sys.nlist)
    err = maximum(abs(F[a, i] - f) for ((a, i), f) in zip(p.probes, p.F_fd))
    @printf("  %-32s %9.2f ms  (%.1f× energy)  max |F - F_fd| = %.1e\n",
            name, 1e3 * t, t / p.t_energy, err)
end

function report_loss_grad(name, g, t, p)
    rel = abs(dot(g, p.v) - p.dL_fd) / abs(p.dL_fd)
    @printf("  %-32s %9.2f ms  (%.1f× loss)  rel. error vs FD = %.1e\n",
            name, 1e3 * t, t / p.t_loss, rel)
end
