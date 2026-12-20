# Mixed parameter/displacement derivatives on the shipped, trained se_e2_a model.
# Keep these checks below the calculator so parameter differentiation never traverses
# neighbor selection, inference caches, threaded buffers or host/device transfers.
import ForwardDiff
using LinearAlgebra: dot, norm

struct TrainingGradientTag end

# Restore the parameter tree's array shapes, including empty/unused parameter leaves.
training_gradient(ps::AbstractArray{<:Number}, ::Nothing, c) = zero(ps)
training_gradient(ps, ::Nothing, c) = map(p -> training_gradient(p, nothing, c), ps)
training_gradient(ps::AbstractArray{<:Number}, g, c) =
    c .* ForwardDiff.value.(g) .+ ForwardDiff.partials.(g, 1)
training_gradient(ps, g, c) = map((p, d) -> training_gradient(p, d, c), ps, g)

function training_loss(prediction, labels, weights)
    n = size(labels.forces, 2)
    return weights.energy * ((prediction.energy - labels.energy) / n)^2 +
           weights.forces * sum(abs2, prediction.forces - labels.forces) / (3n) +
           weights.virial * sum(abs2, prediction.virial - labels.virial) / (9n^2)
end

function training_loss_gradient(model, ps, st, frame, labels, weights)
    nb, order, ctx = DeepMDMolly.prepare(
        DeepPotential(model, ps, st), frame.x, frame.cell, frame.types)
    energy, back = Zygote.pullback(
        D -> DeepMDMolly.total_energy(D, model, ps, st, ctx), nb.D)
    G = only(back(one(energy)))
    fv = DeepMDMolly.forces_virial(G, nb, order)
    prediction = (; energy, fv...)
    n = length(frame.types)
    c = 2weights.energy * (energy - labels.energy) / n^2
    a = (2weights.forces / (3n)) .* (fv.forces - labels.forces)[:, order.perm]
    B = (2weights.virial / (9n^2)) .* (fv.virial - labels.virial)
    u = zero(nb.D)
    # F_i += G_ij, F_j -= G_ij, W -= D_ij ⊗ G_ij. These are
    # cotangents of the loss, held fixed while differentiating the energy.
    for i in axes(u, 3), k in axes(u, 2)
        iszero(nb.mask[k, i]) && continue
        j = nb.index[k, i]
        u[:, k, i] .= a[:, i] .- a[:, j] .- transpose(B) * nb.D[:, k, i]
    end
    Ddual = ForwardDiff.Dual{TrainingGradientTag}.(nb.D, u)
    raw = only(Zygote.gradient(
        p -> DeepMDMolly.total_energy(Ddual, model, p, st, ctx), ps))
    return training_loss(prediction, labels, weights), training_gradient(ps, raw, c), prediction
end

parameter_map(f, ps::AbstractArray{<:Number}) = f(ps)
parameter_map(f, ps) = map(p -> parameter_map(f, p), ps)
parameter_zip(f, ps::AbstractArray{<:Number}, ds) = f(ps, ds)
parameter_zip(f, ps, ds) = map((p, d) -> parameter_zip(f, p, d), ps, ds)
parameter_sum(x::Number) = x
parameter_sum(x) = sum(parameter_sum, x)
parameter_leaves(x::AbstractArray{<:Number}) = [x]
parameter_leaves(x) = reduce(vcat, map(parameter_leaves, collect(x)); init=Vector{Float64}[])

@testset "training mixed gradients" begin
    model, ps, st = load_model(model_path("lj_binary"))
    x, cell, types, physical = h5open(joinpath(FIXTURES, "lj_reference.h5")) do f
        g = f["frame_0"]
        (read(g["coord"]), read(g["cell"]), vec(read(g["atype"])) .+ 1,
         (; energy=read(g["label_energy"]), forces=read(g["label_force"]),
            virial=read(g["label_virial"])))
    end
    rng = Xoshiro(20261117)
    permutation = randperm(rng, length(types))
    skew = [1.0 0.12 0.03; 0.0 1.0 0.07; 0.0 0.0 1.0]
    frames = [
        "physical" => (; x, cell, types),
        "shuffled" => (; x=x[:, permutation], cell, types=types[permutation]),
        "skew" => (; x=skew * x, cell=skew * cell, types),
        "absent species" => (; x, cell, types=ones(Int, length(types))),
    ]
    weights_list = [
        (; energy=1.0, forces=0.0, virial=0.0),
        (; energy=0.0, forces=1.0, virial=0.0),
        (; energy=0.0, forces=0.0, virial=1.0),
        (; energy=0.7, forces=1.3, virial=0.4),
    ]
    @testset "$name" for (name, frame) in frames
        public_prediction = evaluate(frame.x, frame.cell, frame.types,
                                     DeepPotential(model, ps, st))
        # Synthetic targets give sizable, independent residuals in geometries with
        # no analytic fixture labels. A nonsymmetric virial tests the transpose.
        labels = if name == "physical"
            physical
        elseif name == "shuffled"
            (; physical.energy, forces=physical.forces[:, permutation], physical.virial)
        else
            (; energy=public_prediction.energy + length(types),
               forces=public_prediction.forces + randn(rng, size(x)),
               virial=public_prediction.virial + length(types) .* randn(rng, 3, 3))
        end
        for weights in weights_list
            loss, gradient, prediction = training_loss_gradient(model, ps, st, frame, labels, weights)
            @test prediction.energy ≈ public_prediction.energy rtol=1e-11 atol=1e-11
            @test prediction.forces ≈ public_prediction.forces rtol=1e-10 atol=1e-11
            @test prediction.virial ≈ public_prediction.virial rtol=1e-10 atol=1e-10
            @test loss ≈ training_loss(public_prediction, labels, weights)
            @test parameter_sum(parameter_map(p -> count(!isfinite, p), gradient)) == 0
            if name == "absent species"
                @test all(p -> all(iszero, p.weight), gradient.fitting.nets[2])
                @test all(p -> all(iszero, p.weight), gradient.descriptor.embeddings[2])
            end
            @testset "$weights / $block / direction $trial" for
                    block in (:descriptor, :fitting), trial in 1:2
                direction = parameter_map(p -> randn(rng, size(p)), ps[block])
                magnitude = sqrt(parameter_sum(parameter_map(p -> sum(abs2, p), direction)))
                direction = parameter_map(p -> p ./ magnitude, direction)
                ad = parameter_sum(parameter_zip(dot, gradient[block], direction))
                @test abs(ad) > 1e-12
                for h in (1e-3, 3e-4, 1e-4)
                    function displaced_loss(step)
                        changed = parameter_zip((p, d) -> p .+ step .* d, ps[block], direction)
                        parameters = merge(ps, NamedTuple{(block,)}((changed,)))
                        result = evaluate(frame.x, frame.cell, frame.types,
                                          DeepPotential(model, parameters, st))
                        return training_loss(result, labels, weights)
                    end
                    fd = (displaced_loss(h) - displaced_loss(-h)) / (2h)
                    @test isapprox(ad, fd; rtol=2e-4, atol=2e-9)
                end
            end
        end
    end
end

# A parameter tangent at real or dual displacements as one vector: c × value + partial.
restored_leaf(p, ::Nothing) = zero(vec(p))
restored_leaf(p, g) = vec(0.3 .* ForwardDiff.value.(g) .+
                          (eltype(g) <: ForwardDiff.Dual ? ForwardDiff.partials.(g, 1) : 0))
restored(ps, g) = ps isa AbstractArray{<:Number} ? [restored_leaf(ps, g)] :
    reduce(vcat, map(restored, collect(ps), g === nothing ? fill(nothing, length(ps)) : collect(g));
           init=Vector{Float64}[])
restored_vector(ps, g) = reduce(vcat, restored(ps, g))

# The parameter tangent that training chains from the hand-written derivatives, against
# Zygote's, at real and dual displacements: with both embedding layouts, excluded types,
# vacuum energies, tabulated networks, and types absent from the structure.
@testset "parameter pullback: $name" for name in
        ("se_e2_a", "se_e2_a_two_side", "se_e2_a_exclude", "se_e2_a_atom_ener", "se_e2_a_cmp_dp_compressed")
    model, ps, st = load_model(model_path(name))
    rng = Xoshiro(11)
    @testset "$config" for config in ("triclinic", "single_type")
        frame = fixture_config(config)
        nb, order, ctx = DeepMDMolly.prepare(DeepPotential(model, ps, st), frame.x, frame.cell, frame.types)
        u = randn(rng, size(nb.D)) .* reshape(nb.mask, 1, size(nb.mask)...)
        for D in (nb.D, ForwardDiff.Dual{TrainingGradientTag}.(nb.D, u))
            e, back = DeepMDMolly.model_parameter_pullback(model, D, ctx, ps, st)
            energy, zygote_back = Zygote.pullback(p -> DeepMDMolly.total_energy(D, model, p, st, ctx), ps)
            @test ForwardDiff.value(sum(e)) ≈ ForwardDiff.value(energy) rtol=1e-13
            g = back(ones(length(e)))
            reference = only(zygote_back(one(ForwardDiff.value(energy))))
            @test restored_vector(ps, g) ≈ restored_vector(ps, reference) rtol=1e-12
            config == "single_type" && @test g.fitting.nets[1] === nothing
            if name == "se_e2_a_cmp_dp_compressed"
                @test all(n -> n isa DeepMDMolly.TabulatedNet, model.descriptor.embeddings)
                @test all(isnothing, g.descriptor.embeddings)
                if config == "triclinic" && eltype(D) <: ForwardDiff.Dual
                    real_grad(X) = last(DeepMDMolly.model_parameter_pullback(model, X, ctx, ps, st))(ones(size(X, 3)))
                    h = 1e-6
                    fd = (restored_vector(ps, real_grad(nb.D .+ h .* u)) .-
                          restored_vector(ps, real_grad(nb.D .- h .* u))) ./ (0.6h) .+
                         restored_vector(ps, real_grad(nb.D))
                    got = restored_vector(ps, g)
                    @test norm(got) > 0
                    @test got ≈ fd rtol=1e-6
                end
            end
        end
    end
end
@test DeepMDMolly.model_parameter_pullback(first(load_model(model_path("dpa1"))), nothing,
                                           nothing, nothing, nothing) === nothing

# The embedding network runs once per distinct padded input (see shared_padding): the
# contraction and its pullback against Zygote on the generic code, which evaluates every
# slot, at real and dual environment matrices, with two padded inputs (two center types)
# and with too many distinct ones to group.
@testset "padded slots share network rows" begin
    model, ps, st = load_model(model_path("se_e2_a"))
    net, p = model.descriptor.embeddings[1], ps.descriptor.embeddings[1]
    rng = Xoshiro(5)
    nslot, nat = 20, 6
    mask = Float64.(rand(rng, nslot, nat) .< 0.6)
    pad = ([0.3, -0.1, 0.2, 0.05], [-0.7, 0.0, 0.1, 0.2])
    for (label, padded) in (("grouped", (k, i) -> pad[1 + (i > 3)]),
                            ("varied", (k, i) -> [0.01 * (k + nslot * i), 0.0, 0.0, 0.0]))
        R0 = randn(rng, 4, nslot, nat)
        for i in 1:nat, k in 1:nslot
            iszero(mask[k, i]) && (R0[:, k, i] = padded(k, i))
        end
        U = randn(rng, size(R0)) .* reshape(mask, 1, nslot, nat)
        @testset "$label, $(eltype(R))" for R in (R0, ForwardDiff.Dual{TrainingGradientTag}.(R0, U))
            rows = DeepMDMolly.shared_padding(reshape(R[1:1, :, :], 1, :), mask)
            if label == "grouped"
                @test rows !== nothing && rows.nc == count(!iszero, mask) + 2
            else
                @test rows === nothing
            end
            ΔT = randn(rng, DeepMDMolly.out_dims(net), 4, nat)
            T, back = DeepMDMolly.contract_pullback(net, R, p, mask)
            ΔR, Δp = back(ΔT)
            T_np, back_np = DeepMDMolly.contract_pullback(net, R, p, mask; need_input=false)
            ΔR_np, Δp_np = back_np(ΔT)
            @test T_np == T
            @test ΔR_np isa DeepMDMolly.ChainRulesCore.NoTangent
            @test restored_vector(p, DeepMDMolly.ChainRulesCore.unthunk(Δp_np)) ≈
                  restored_vector(p, DeepMDMolly.ChainRulesCore.unthunk(Δp)) rtol=1e-14
            reference(R, p) = sum(ΔT .* DeepMDMolly.embed_contract(net, p, R))
            gR, gp = Zygote.gradient(reference, R, p)
            v(x) = ForwardDiff.value.(x)
            @test v(T) ≈ v(DeepMDMolly.embed_contract(net, p, R)) rtol=1e-13
            @test restored_vector(p, DeepMDMolly.ChainRulesCore.unthunk(Δp)) ≈ restored_vector(p, gp) rtol=1e-12
            real = reshape(mask .!= 0, 1, nslot, nat)
            @test restored_leaf(R, ΔR .* real) ≈ restored_leaf(R, gR .* real) rtol=1e-12
        end
    end
end

# The products that the hand-written derivatives take at dual-number displacements (BLAS
# calls on real arrays) against Julia's generic products of dual numbers.
@testset "dual-number products, $V" for V in (Float64, Float32)
    rng = Xoshiro(7)
    dual(dims...) = ForwardDiff.Dual{TrainingGradientTag}.(randn(rng, V, dims...), randn(rng, V, dims...))
    plain(dims...) = randn(rng, V, dims...)
    bt = DeepMDMolly.batched_transpose
    matrices = [(plain(5, 3), dual(3, 7)), (plain(3, 5)', dual(3, 7)), (dual(5, 3), plain(3, 7)),
             (dual(5, 3), plain(7, 3)'), (dual(5, 3), dual(7, 3)'), (dual(5, 3), dual(3, 7)),
             (dual(3, 5)', dual(3, 7)), (plain(5, 3), plain(3, 7)), (dual(3, 5)', plain(3, 7)),
             (plain(5, 3), dual(7, 3)'),
             # Real factors large enough to multiply the values and partials apart.
             (plain(130, 140), dual(140, 3)), (plain(140, 130)', dual(140, 3))]
    batched = [(dual(5, 3, 4), bt(dual(7, 3, 4))), (dual(5, 3, 4), dual(3, 7, 4)),
               (bt(dual(3, 5, 4)), dual(3, 7, 4)), (dual(5, 3, 4), plain(3, 7, 4)),
               (plain(5, 3, 4), dual(3, 7, 4)), (bt(plain(3, 5, 4)), dual(3, 7, 4)),
               (dual(5, 3, 4), dual(3, 7, 1)), (bt(dual(3, 5, 4)), plain(3, 7, 4)),
               (plain(130, 140, 2), dual(140, 3, 2))]
    tol = 10eps(V)
    for (product, reference, cases) in ((DeepMDMolly.mm, *, matrices),
                                        (DeepMDMolly.bmm, DeepMDMolly.batched_mul, batched))
        for (A, B) in cases
            C, R = product(A, B), reference(A, B)
            @test typeof(C) == typeof(R)
            @test ForwardDiff.value.(C) ≈ ForwardDiff.value.(R) rtol=tol
            eltype(R) <: ForwardDiff.Dual &&
                @test ForwardDiff.partials.(C, 1) ≈ ForwardDiff.partials.(R, 1) rtol=tol
        end
    end
end

@testset "workspace" begin
    ws = DeepMDMolly.Workspace()
    a, b = DeepMDMolly.with_workspace(ws) do
        DeepMDMolly.buffer(Float64, 3, 4), DeepMDMolly.buffer(Float32, 2)
    end
    @test size(a) == (3, 4) && eltype(b) == Float32
    a2, b2, c2 = DeepMDMolly.with_workspace(ws) do
        DeepMDMolly.buffer(Float64, 3, 4), DeepMDMolly.buffer(Float32, 3), DeepMDMolly.buffer(Int, 1)
    end
    @test pointer(a2) == pointer(a)   # same request: the same memory
    @test size(b2) == (3,) && eltype(b2) == Float32
    @test length(ws.arrays) == 3
    # A smaller request of the same type reuses the memory where arrays can wrap it.
    a3 = DeepMDMolly.with_workspace(() -> DeepMDMolly.buffer(Float64, 2, 5), ws)
    @test size(a3) == (2, 5)
    VERSION >= v"1.11" && @test pointer(a3) == pointer(a)
    @test DeepMDMolly.buffer(Float64, 3, 4) !== a   # no active workspace: a new array

    # A parameter gradient at dual displacements, twice under one workspace, equals the
    # gradient without one.
    model, ps, st = load_model(model_path("lj_binary"))
    x, cell, types = h5open(joinpath(FIXTURES, "lj_reference.h5")) do f
        g = f["frame_0"]
        read(g["coord"]), read(g["cell"]), vec(read(g["atype"])) .+ 1
    end
    nb, order, ctx = DeepMDMolly.prepare(DeepPotential(model, ps, st), x, cell, types)
    u = randn(Xoshiro(3), size(nb.D)) .* reshape(nb.mask, 1, size(nb.mask)...)
    D = ForwardDiff.Dual{TrainingGradientTag}.(nb.D, u)
    gradient() = only(Zygote.gradient(p -> DeepMDMolly.total_energy(D, model, p, st, ctx), ps))
    real_leaves(g) = parameter_map(vec, training_gradient(ps, g, 0.3))
    flatten(t) = reduce(vcat, parameter_leaves(t))
    plain = flatten(real_leaves(gradient()))
    ws = DeepMDMolly.Workspace()
    first_use = DeepMDMolly.with_workspace(gradient, ws)
    @test flatten(real_leaves(first_use)) ≈ plain rtol=1e-13
    kept = deepcopy(first_use)
    @test DeepMDMolly.with_workspace(gradient, ws) == kept
    @test first_use == kept   # results are new arrays, which later evaluations leave alone
    forces() = only(Zygote.gradient(D -> DeepMDMolly.total_energy(D, model, ps, st, ctx), nb.D))
    @test DeepMDMolly.with_workspace(forces, DeepMDMolly.Workspace()) ≈ forces() rtol=1e-13
end
