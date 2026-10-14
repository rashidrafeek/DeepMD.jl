# Autodiff spike for DeepMDMolly. Checks, on the toy model in toy.jl:
#   1. first order: G = ∂E/∂D (forces and virial) with Zygote, Enzyme, Mooncake;
#   2. second order: ∂θ of an energy + force + virial loss (what training needs).
# Run: julia --project=. spike.jl

using Enzyme, Mooncake, DifferentiationInterface
include("common.jl")

# Second-order methods. Each returns ∂L/∂θ as a flat vector.

zygote_over_zygote(model, ps, st, D, sys, ref) =
    flat(only(Zygote.gradient(p -> true_loss(model, p, st, D, sys, ref), ps)))

struct JVPTag end

# ∂θ⟨u, G(θ)⟩ = d/dε ∂θ E(θ, D + εu): one reverse pass over dual numbers in D.
function forward_over_zygote(model, ps, st, D, sys, ref)
    E0, back = Zygote.pullback(d -> toy_energy(model, ps, st, d, sys.mask), D)
    G = only(back(1.0))
    u = adjoint_direction(forces_from_grad(G, sys.nlist), virial_from_grad(G, D), D, sys.nlist, ref)
    Dd = ForwardDiff.Dual{JVPTag}.(D, u)
    gd = flat(only(Zygote.gradient(p -> toy_energy(model, p, st, Dd, sys.mask), ps)))
    c = 2PE * (E0 - ref.E)
    return c .* ForwardDiff.value.(gd) .+ ForwardDiff.partials.(gd, 1)
end

# Nested Enzyme fails static activity analysis on this model (EnzymeRuntimeActivityError),
# so the second-order methods enable runtime activity.
const RT_REVERSE = Enzyme.set_runtime_activity(Reverse)
const RT_REVERSE_PRIMAL = Enzyme.set_runtime_activity(ReverseWithPrimal)
const RT_FORWARD = Enzyme.set_runtime_activity(Forward)

function enzyme_inner_loss(ps, model, st, D, mask, nlist, ref)
    dD = Enzyme.make_zero(D)
    _, E0 = Enzyme.autodiff_deferred(RT_REVERSE_PRIMAL, Const(toy_energy), Active,
        Const(model), Const(ps), Const(st), Duplicated(D, dD), Const(mask))
    return loss_from(E0, forces_from_grad(dD, nlist), virial_from_grad(dD, D), ref)
end

function enzyme_over_enzyme(model, ps, st, D, sys, ref)
    dps = Enzyme.make_zero(ps)
    Enzyme.autodiff(RT_REVERSE, Const(enzyme_inner_loss), Active, Duplicated(ps, dps),
        Const(model), Const(st), Const(D), Const(sys.mask), Const(sys.nlist), Const(ref))
    return flat(dps)
end

function enzyme_grad_ps!(dps, ps, model, st, D, mask)
    Enzyme.autodiff_deferred(RT_REVERSE, Const(toy_energy), Active,
        Const(model), Duplicated(ps, dps), Const(st), Const(D), Const(mask))
    return nothing
end

function forward_over_enzyme(model, ps, st, D, sys, ref)
    dD = Enzyme.make_zero(D)
    _, E0 = Enzyme.autodiff(ReverseWithPrimal, Const(toy_energy), Active,
        Const(model), Const(ps), Const(st), Duplicated(D, dD), Const(sys.mask))
    u = adjoint_direction(forces_from_grad(dD, sys.nlist), virial_from_grad(dD, D), D, sys.nlist, ref)
    dps, ddps = Enzyme.make_zero(ps), Enzyme.make_zero(ps)
    Enzyme.autodiff(RT_FORWARD, Const(enzyme_grad_ps!), Duplicated(dps, ddps), Const(ps),
        Const(model), Const(st), Duplicated(copy(D), u), Const(sys.mask))
    return 2PE * (E0 - ref.E) .* flat(dps) .+ flat(ddps)
end

# Each method can run alone (ONLY=<substring>), so a slow compile cannot block the rest.
selected(name) = (only = get(ENV, "ONLY", ""); isempty(only) || occursin(only, name))

function enzyme_grad_D(model, ps, st, D, mask)
    dD = Enzyme.make_zero(D)
    Enzyme.autodiff(Reverse, Const(toy_energy), Active,
        Const(model), Const(ps), Const(st), Duplicated(D, dD), Const(mask))
    return dD
end

function main(; natoms=128)
    p = make_problem(; natoms)
    (; model, ps, st, sys, D, ref) = p

    println("First order: G = ∂E/∂D, forces checked against finite differences")
    @printf("  %-32s %9.2f ms\n", "energy only", 1e3 * p.t_energy)
    backends = [("Zygote (DI)", AutoZygote()), ("Mooncake (DI)", AutoMooncake(; config=nothing))]
    for (name, backend) in backends
        selected(name) || continue
        attempt("  $name") do
            prep = DifferentiationInterface.prepare_gradient(p.energy, backend, D)
            G = DifferentiationInterface.gradient(p.energy, prep, backend, D)
            t = timeit(() -> DifferentiationInterface.gradient(p.energy, prep, backend, D))
            report_forces(name, G, t, p)
        end
    end
    selected("Enzyme (direct)") && attempt("  Enzyme (direct)") do
        G = enzyme_grad_D(model, ps, st, D, sys.mask)
        t = timeit(() -> enzyme_grad_D(model, ps, st, D, sys.mask))
        report_forces("Enzyme (direct)", G, t, p)
    end

    println("\nSecond order: ∂θ of energy + force + virial loss")
    @printf("  %-32s %9.2f ms\n", "loss only (includes first order)", 1e3 * p.t_loss)
    methods = [
        ("Zygote over Zygote", zygote_over_zygote),
        ("ForwardDiff over Zygote (JVP)", forward_over_zygote),
        ("Enzyme over Enzyme", enzyme_over_enzyme),
        ("Enzyme forward over reverse (JVP)", forward_over_enzyme),
    ]
    for (name, method) in methods
        selected(name) || continue
        attempt("  $name") do
            t_first = @elapsed g = method(model, ps, st, D, sys, ref)
            t = timeit(() -> method(model, ps, st, D, sys, ref); n=3)
            report_loss_grad(name, g, t, p)
            @printf("  %-32s %9.1f s\n", "  first call (compile)", t_first)
        end
    end
end

main(; natoms=parse(Int, get(ENV, "NATOMS", "128")))
