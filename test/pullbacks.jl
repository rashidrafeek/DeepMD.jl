# The hand-written pullbacks (rrules for CPU arrays) against Zygote on the generic code.
# A view instead of an Array selects the generic code path.

using Zygote
using DeepMDMolly: DPLayer, layer_forward, fitting_forward, se_a_forward, total_energy, SiLUT
import NNlib
import LuxCore

# Gradients agree, treating `nothing` (Zygote's zero) as zeros of any structure.
iszero_tree(x) = x === nothing || (x isa AbstractArray{<:Number} ? all(iszero, x) : all(iszero_tree, x))
function same_gradient(a, b)
    (a === nothing || b === nothing) && return iszero_tree(a) && iszero_tree(b)
    a isa AbstractArray{<:Number} && return isapprox(a, b; rtol=1e-10, atol=1e-12)
    a isa NamedTuple && return all(same_gradient(a[k], b[k]) for k in keys(a))
    return length(a) == length(b) && all(same_gradient(x, y) for (x, y) in zip(a, b))
end

@testset "layer pullbacks" begin
    rng = Xoshiro(5)
    activations = (tanh, identity, NNlib.relu, NNlib.relu6, NNlib.softplus, NNlib.sigmoid,
                   NNlib.swish, NNlib.gelu_tanh, SiLUT(3.0))
    for f in activations, (n_in, n_out) in ((4, 4), (3, 6), (5, 2)), bias in (true, false), dt in (true, false)
        l = DPLayer(n_in, n_out, f, bias, dt && n_out in (n_in, 2n_in), true)
        ps = LuxCore.initialparameters(rng, l)
        x = 2 .* randn(rng, n_in, 7)
        @test layer_forward(l, x, ps) ≈ layer_forward(l, view(x, :, :), ps)
        loss(x, ps) = sum(abs2, layer_forward(l, x, ps))
        gx, gps = Zygote.gradient(loss, x, ps)
        gx_ref, gps_ref = Zygote.gradient(loss, view(x, :, :), ps)
        @test gx ≈ gx_ref
        @test same_gradient(gps, gps_ref)
    end
end

# The forces' derivatives, hand-written for every descriptor, against Zygote on the generic
# code. large_cubic has neighbors just inside the cutoff, where DPA-1's derivative through
# the neighbor directions is sensitive to rounding.
@testset "force derivatives: $name" for name in [setdiff(SUPPORTED_MODELS, MESSAGE_PASSING_MODELS);
                                                  ZYGOTE_MESSAGE_PASSING]
    model, ps, st = load_model(model_path(name))
    pot = DeepPotential(model, ps, st)
    for config in fixture_configs()
        (; x, cell, types) = fixture_config(config)
        nb, order, ctx = DeepMDMolly.prepare(pot, x, cell, types)
        e, back = DeepMDMolly.model_pullback(model, nb.D, ctx, ps, st)
        G = back(ones(length(e)))
        Gz = only(Zygote.gradient(D -> total_energy(D, model, ps, st, ctx), view(nb.D, :, :, :)))
        @test G ≈ Gz rtol = 1e-12 atol = 1e-15
    end
end

# The hand-written code of message-passing models has its own forward pass, on chunks of
# atoms; the generic code (for Zygote and other backends) must give the same energies.
@testset "message passing: generic code, $name" for name in [MESSAGE_PASSING_MODELS; ENERGY_ONLY_MODELS;
                                                              CHARGE_SPIN_MODELS]
    model, ps, st = load_model(model_path(name))
    pot = DeepPotential(model, ps, st)
    for config in fixture_configs()
        (; x, cell, types) = fixture_config(config)
        nb, order, ctx = DeepMDMolly.prepare(pot, x, cell, types)
        e, _ = DeepMDMolly.model_pullback(model, nb.D, ctx, ps, st)
        @test DeepMDMolly.atomic_energies(model, view(nb.D, :, :, :), ctx, ps, st) ≈ e rtol = 1e-12 atol = 1e-14
        # Energy-only evaluations take the same forward pass without keeping its states.
        # (Linear models weight their parts' energies with the generic code.)
        @test DeepMDMolly.model_energies(model, nb.D, ctx, ps, st) ≈ e rtol = 1e-12 atol = 1e-14
    end
end

# Message-passing models have no rrules: both arrays take the generic code.
@testset "model pullbacks: $name" for name in setdiff(SUPPORTED_MODELS, MESSAGE_PASSING_MODELS)
    model, ps, st = load_model(model_path(name))
    pot = DeepPotential(model, ps, st)
    # single_type leaves two types without atoms, and their networks unused.
    for config in ("triclinic", "single_type")
        (; x, cell, types) = fixture_config(config)
        nb, order, ctx = DeepMDMolly.prepare(pot, x, cell, types)
        D = nb.D
        E(D, ps) = total_energy(D, model, ps, st, ctx)
        @test E(D, ps) ≈ E(view(D, :, :, :), ps)
        gD, gps = Zygote.gradient(E, D, ps)
        gD_ref, gps_ref = Zygote.gradient(E, view(D, :, :, :), ps)
        @test gD ≈ gD_ref
        @test same_gradient(gps, gps_ref)
        model isa DeepMDMolly.EnergyModel || continue
        # The fitting alone.
        desc = first(model.descriptor((D, ctx), ps.descriptor, st.descriptor))
        fit(desc, nps) = sum(abs2, fitting_forward(model.fitting, desc, ctx, nps))
        gd, gn = Zygote.gradient(fit, desc, ps.fitting.nets)
        gd_ref, gn_ref = Zygote.gradient(fit, view(desc, :, :), ps.fitting.nets)
        @test gd ≈ gd_ref
        @test same_gradient(gn, gn_ref)
    end
end
