# Reactant part of the autodiff spike: the same checks with Enzyme running
# inside Reactant-compiled (XLA) functions on fixed-shape arrays.
# Run: julia --project=. spike_reactant.jl

using Reactant, Enzyme
include("common.jl")

to_host(x::NamedTuple) = map(to_host, x)
to_host(x::AbstractArray) = Array(x)
to_host(x::Number) = x
to_host(x) = Float64(x)

# Reactant's NNlib.scatter fails on reshaped traced arrays, so inside compiled
# code the neighbor scatter and gather are a one-hot matrix S (nnei·nat × nat)
# with S[(k, i), j] = 1 when nlist[k, i] == j.
function onehot(nlist)
    S = zeros(length(nlist), size(nlist, 2))
    for (row, j) in enumerate(vec(nlist))
        S[row, j] = 1
    end
    return S
end
forces_onehot(G, S) = dropdims(sum(G; dims=2); dims=2) .- reshape(G, 3, :) * S

function adjoint_direction_onehot(F, W, D, S, ref)
    _, nnei, nat = size(D)
    w = 2PF .* (F .- ref.F)
    V = 2PV .* (W .- ref.W)
    wj = reshape(w * transpose(S), 3, nnei, nat)
    VD = reshape(transpose(V) * reshape(D, 3, :), 3, nnei, nat)
    return (reshape(w, 3, 1, nat) .- wj) .- VD
end

function grad_D(model, ps, st, D, mask)
    dD = Enzyme.make_zero(D)
    _, E = Enzyme.autodiff(ReverseWithPrimal, Const(toy_energy), Active,
        Const(model), Const(ps), Const(st), Duplicated(D, dD), Const(mask))
    return E, dD
end

function inner_loss(ps, model, st, D, mask, S, ref)
    dD = Enzyme.make_zero(D)
    _, E0 = Enzyme.autodiff(ReverseWithPrimal, Const(toy_energy), Active,
        Const(model), Const(ps), Const(st), Duplicated(D, dD), Const(mask))
    return loss_from(E0, forces_onehot(dD, S), virial_from_grad(dD, D), ref)
end

function nested_reverse(ps, model, st, D, mask, S, ref)
    dps = Enzyme.make_zero(ps)
    Enzyme.autodiff(Reverse, Const(inner_loss), Active, Duplicated(ps, dps),
        Const(model), Const(st), Const(D), Const(mask), Const(S), Const(ref))
    return dps
end

function grad_ps(ps, model, st, D, mask)
    dps = Enzyme.make_zero(ps)
    Enzyme.autodiff(Reverse, Const(toy_energy), Active,
        Const(model), Duplicated(ps, dps), Const(st), Const(D), Const(mask))
    return dps
end

# The derivative trick: ∂θ L = c ∂θE + d/dε ∂θE(θ, D + εu), with u from the
# current forces and virial.
combine(c, a::NamedTuple, b::NamedTuple) = map((x, y) -> combine(c, x, y), a, b)
combine(c, a, b) = c .* a .+ b

function forward_over_reverse_full(ps, model, st, D, mask, S, ref)
    E0, G = grad_D(model, ps, st, D, mask)
    u = adjoint_direction_onehot(forces_onehot(G, S), virial_from_grad(G, D), D, S, ref)
    dg, g = Enzyme.autodiff(ForwardWithPrimal, Const(grad_ps), Const(ps), Const(model), Const(st),
        Duplicated(D, u), Const(mask))
    c = 2PE * (E0 - ref.E)
    return combine(c, g, dg)
end

function timed_compile(f, args...)
    t = @elapsed compiled = Reactant.compile(f, args)
    return compiled, t
end

function main(; natoms=128)
    p = make_problem(; natoms)
    (; model, ps, st, sys, D, ref) = p
    rps, rst = Reactant.to_rarray(ps), Reactant.to_rarray(st)
    rD, rmask, rS = Reactant.to_rarray(D), Reactant.to_rarray(sys.mask), Reactant.to_rarray(onehot(sys.nlist))
    rref = (; E=ref.E, F=Reactant.to_rarray(ref.F), W=Reactant.to_rarray(ref.W))

    println("Reactant (XLA on CPU)\n")
    println("First order: G = ∂E/∂D")
    attempt("  Enzyme in Reactant") do
        f, tc = timed_compile(grad_D, model, rps, rst, rD, rmask)
        _, G = f(model, rps, rst, rD, rmask)
        t = timeit(() -> Array(last(f(model, rps, rst, rD, rmask))))
        report_forces("Enzyme in Reactant", Array(G), t, p)
        @printf("  %-32s %9.1f s\n", "  compile time", tc)
    end

    println("\nSecond order: ∂θ of energy + force + virial loss")
    attempt("  nested reverse") do
        f, tc = timed_compile(nested_reverse, rps, model, rst, rD, rmask, rS, rref)
        g = flat(to_host(f(rps, model, rst, rD, rmask, rS, rref)))
        t = timeit(() -> to_host(f(rps, model, rst, rD, rmask, rS, rref)); n=3)
        report_loss_grad("nested reverse", g, t, p)
        @printf("  %-32s %9.1f s\n", "  compile time", tc)
    end
    attempt("  forward over reverse (JVP)") do
        f, tc = timed_compile(forward_over_reverse_full, rps, model, rst, rD, rmask, rS, rref)
        g = flat(to_host(f(rps, model, rst, rD, rmask, rS, rref)))
        t = timeit(() -> to_host(f(rps, model, rst, rD, rmask, rS, rref)); n=3)
        report_loss_grad("forward over reverse (JVP)", g, t, p)
        @printf("  %-32s %9.1f s\n", "  compile time", tc)
    end
end

main(; natoms=parse(Int, get(ENV, "NATOMS", "128")))
