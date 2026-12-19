# Forces and virials as derivatives of the energy, and the symmetries of the model.

using ADTypes: AutoForwardDiff

energy_at(pot, x, cell, types) = evaluate(x, cell, types, pot; forces=false).energy

@testset "derivatives: $name" for name in SUPPORTED_MODELS
    pot = DeepPotential(model_path(name); skin=0.0)
    (; x, cell, types) = fixture_config("triclinic")
    r = evaluate(x, cell, types, pot)
    h = 1e-5
    for (a, i) in ((1, 1), (2, 7), (3, 19))
        xp, xm = copy(x), copy(x)
        xp[a, i] += h
        xm[a, i] -= h
        fd = -(energy_at(pot, xp, cell, types) - energy_at(pot, xm, cell, types)) / 2h
        @test r.forces[a, i] ≈ fd atol = 1e-8
    end
    # Under a strain x -> (I + ε) x of positions and cell, W = -(∂E/∂ε)ᵀ. The central
    # differences with steps h and h/2 are combined to cancel their h² errors (dpa2's third
    # derivative along these strains is about 1e4 eV).
    function strain_difference(h)
        W = zeros(3, 3)
        for a in 1:3, b in 1:3
            ε = zeros(3, 3)
            ε[a, b] = h
            Ep = energy_at(pot, (I + ε) * x, (I + ε) * cell, types)
            Em = energy_at(pot, (I - ε) * x, (I - ε) * cell, types)
            W[b, a] = -(Ep - Em) / 2h
        end
        return W
    end
    W_fd = (4 .* strain_difference(h / 2) .- strain_difference(h)) ./ 3
    # The difference quotient's error grows with the energy, hundreds of eV with a ZBL table.
    @test r.virial ≈ W_fd atol = 1e-8 rtol = 1e-8
end

# "force derivatives" (test/pullbacks.jl) compares every model's gradient with Zygote's;
# this checks the forces, virials and per-atom values computed from it, so by default one
# model for each way they are computed: atom and pair exclusions and linear models. The
# extended tests add a message-passing model, whose per-atom virials take three more
# gradients (Zygote takes about 2 minutes to compile it).
const AD_BACKEND_MODELS = EXTENDED ? [setdiff(SUPPORTED_MODELS, MESSAGE_PASSING_MODELS); "dpa3_compress"] :
                          ["se_e2_a", "se_e2_a_exclude", "dpa1_exclude", "dpa1_zbl"]

@testset "AD backends agree with the built-in derivatives" begin
    (; x, cell, types) = fixture_config("triclinic")
    for name in AD_BACKEND_MODELS
        r = evaluate(x, cell, types, DeepPotential(model_path(name)); atomic=true)
        rz = evaluate(x, cell, types, DeepPotential(model_path(name); backend=AutoZygote()); atomic=true)
        @test rz.energy ≈ r.energy rtol = 1e-12
        @test rz.forces ≈ r.forces atol = 1e-12
        @test rz.virial ≈ r.virial atol = 1e-12
        @test rz.atom_energy ≈ r.atom_energy atol = 1e-12
        @test rz.atom_virial ≈ r.atom_virial atol = 1e-12
    end
end

# A type with sel 0 has no neighbor slots: the se_e2_a fixtures without C's section.
@testset "sel 0 for a type: $name" for name in ("se_e2_a", "se_e2_a_two_side")
    tree = read_dp(model_path(name))["model"]
    d = tree["descriptor"]
    kept = 1:sum(d["sel"][1:2])
    d["sel"] = [d["sel"][1:2]; 0]
    for k in ("davg", "dstd")
        d["@variables"][k] = d["@variables"][k][:, kept, :]
    end
    model, ps, st = DeepMDMolly.build_model(tree, Float64)
    (; x, cell, types) = fixture_config("triclinic")
    @test 3 in types
    r = evaluate(x, cell, types, DeepPotential(model, ps, st); atomic=true)
    @test evaluate(x, cell, types, DeepPotential(model, ps, st); forces=false).energy ≈ r.energy rtol = 1e-12
    @test sum(r.atom_energy) ≈ r.energy rtol = 1e-12
    rz = evaluate(x, cell, types, DeepPotential(model, ps, st; backend=AutoZygote()))
    @test rz.forces ≈ r.forces atol = 1e-12
    @test rz.virial ≈ r.virial atol = 1e-12
end

@testset "invariances" begin
    pot = DeepPotential(model_path("se_e2_a"); skin=0.0)
    (; x, cell, types) = fixture_config("triclinic")
    r = evaluate(x, cell, types, pot; atomic=true)
    @test sum(r.forces; dims=2) ≈ zeros(3, 1) atol = 1e-10
    @test r.virial ≈ r.virial' atol = 1e-10
    @test dropdims(sum(r.atom_virial; dims=3); dims=3) ≈ r.virial atol = 1e-10
    # Rotation of positions and cell.
    θ = 0.7
    Q = [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1] * [1 0 0; 0 cos(1.1) -sin(1.1); 0 sin(1.1) cos(1.1)]
    rq = evaluate(Q * x, Q * cell, types, pot)
    @test rq.energy ≈ r.energy rtol = 1e-12
    @test rq.forces ≈ Q * r.forces atol = 1e-10
    @test rq.virial ≈ Q * r.virial * Q' atol = 1e-10
    # Translation, and periodic images of atoms.
    rt = evaluate(x .+ [0.3, -1.7, 2.2], cell, types, pot)
    @test rt.energy ≈ r.energy rtol = 1e-12
    @test rt.forces ≈ r.forces atol = 1e-10
    ri = evaluate(x .+ cell * rand(Xoshiro(4), -2:2, 3, size(x, 2)), cell, types, pot)
    @test ri.energy ≈ r.energy rtol = 1e-12
    @test ri.forces ≈ r.forces atol = 1e-10
    # Permutation of atoms.
    p = randperm(Xoshiro(3), size(x, 2))
    rp = evaluate(x[:, p], cell, types[p], pot; atomic=true)
    @test rp.energy ≈ r.energy rtol = 1e-12
    @test rp.forces ≈ r.forces[:, p] atol = 1e-10
    @test rp.atom_energy ≈ r.atom_energy[p] atol = 1e-12
    @test rp.atom_virial ≈ r.atom_virial[:, :, p] atol = 1e-10
    # Errors.
    @test_throws ArgumentError evaluate(x, cell, fill(4, size(x, 2)), pot)
    @test_throws DimensionMismatch evaluate(x, cell, types[1:end-1], pot)
end

# Displacements are computed from Float64 positions whatever the model's precision, so a
# Float32 model gives the same results wherever the structure sits. (Converting positions
# first gave force errors of 1e-5 eV/Å at 1000 Å for DPA-1.)
@testset "single precision far from the origin: $name" for name in ("se_e2_a", "dpa1")
    (; x, cell, types) = fixture_config("triclinic")
    pot = DeepPotential(model_path(name); precision=Float32)
    near = evaluate(x, cell, types, pot)
    for offset in (1e3, 1e5)
        far = evaluate(x .+ offset, cell, types, pot)
        @test far.energy ≈ near.energy rtol = 1e-6
        @test maxdiff(far.forces, near.forces) <= 1e-6 * maximum(abs, near.forces)
    end
end

@testset "bad inputs" begin
    pot = DeepPotential(model_path("se_e2_a"))
    (; x, cell, types) = fixture_config("triclinic")
    @test_throws "no atoms" evaluate(zeros(3, 0), cell, Int[], pot)
    @test_throws "finite" evaluate(fill(NaN, size(x)), cell, types, pot)
    @test_throws "finite" evaluate(x, fill(Inf, 3, 3), types, pot)
    @test_throws "singular" evaluate(x, [1.0 0 1; 0 1 0; 0 0 0], types, pot)
    @test_throws DimensionMismatch evaluate(x[1:2, :], cell, types, pot)
    @test_throws DimensionMismatch evaluate(x, cell[1:2, :], types, pot)
    # Atoms at the same position, directly or through a periodic image, have no inverse
    # distance: an error naming them, not NaN energies and forces.
    box = [12.0 0 0; 0 12.0 0; 0 0 12.0]
    @test_throws "atoms 1 and 2 coincide" evaluate(zeros(3, 2), nothing, [1, 2], pot)
    @test_throws "atoms 1 and 3 coincide" evaluate([1.0 3.0 13.0; 0 0 0; 0 0 0], box, [1, 2, 1], pot)
    single = DeepPotential(model_path("se_e2_a"); precision=Float32)
    @test_throws "coincide" evaluate([0.0 1e-30; 0 0; 0 0], nothing, [1, 2], single)
    @test isfinite(evaluate([0.0 1e-30; 0 0; 0 0], nothing, [1, 2], pot).energy)
    @test isfinite(evaluate(zeros(3, 1), box, [1], pot).energy)
    # Atoms of an excluded pair (C–C here) do not interact, and may coincide.
    excluding = DeepPotential(model_path("se_e2_a_exclude"))
    apart = evaluate([0.0 9.0; 0 0; 0 0], nothing, [3, 3], excluding)
    together = evaluate(zeros(3, 2), nothing, [3, 3], excluding)
    @test together.energy == apart.energy
    @test all(iszero, together.forces)
    # Model files: a missing one, PyTorch and text graphs, unknown extensions, and files
    # that are not deepmd-kit's.
    dir = mktempdir()
    @test_throws "no model file" DeepPotential(joinpath(dir, "missing.dp"))
    for (file, message) in (("model.pth", "convert-backend"), ("model.pt", "convert-backend"),
                            ("model.pbtxt", "text format"), ("model.xyz", "extension"),
                            ("model.dp", "not HDF5"))
        write(joinpath(dir, file), "not a model")
        @test_throws message DeepPotential(joinpath(dir, file))
    end
    h5open(f -> f["data"] = [1.0], joinpath(dir, "other.dp"), "w")
    @test_throws "no model description" DeepPotential(joinpath(dir, "other.dp"))
end

# The DP+ZBL weight is a switch of the soft minimum σ of an atom's neighbor distances,
# Σ r exp(-r/α) / Σ exp(-r/α). Taken literally (as deepmd-kit does) every exponential
# underflows for a small α, the atom counts as having no neighbors, and the repulsion is
# dropped: here below sw_rmin = 1 Å, where the model is the pair table alone.
@testset "DP+ZBL: soft minimum with a small α, $T" for T in (Float32, Float64)
    tree = read_dp(model_path("dpa1_zbl"))
    @test tree["model"]["smin_alpha"] == 0.1
    with_alpha(α) = DeepPotential(merge(tree, Dict("model" => merge(tree["model"], Dict("smin_alpha" => α))));
                                  precision=T)
    rtol = T == Float32 ? 1e-5 : 1e-12
    # One neighbor at 0.9 Å: σ = 0.9 Å whatever α is.
    pair, pair_types = [0.0 0.9; 0 0; 0 0], [1, 2]
    reference = evaluate(pair, nothing, pair_types, with_alpha(0.1))
    @test abs(reference.forces[1, 1]) > 1
    for α in (0.005, 0.001)
        result = evaluate(pair, nothing, pair_types, with_alpha(α))
        @test result.energy ≈ reference.energy rtol = rtol
        @test result.forces ≈ reference.forces rtol = rtol
    end
    # In the switching interval (1 to 1.6 Å), with two neighbors of similar weight, one of
    # no weight and an atom without neighbors: forces are the energy's derivatives, and the
    # hand-written and generic weights agree.
    x = [0.0 1.2 0.0 -1.5 30.0; 0.0 0.0 1.2004 0.0 0.0; 0.0 0.0 0.0 0.0 0.0]
    types = [1, 2, 2, 3, 1]
    pot = with_alpha(0.001)
    model, ps, st = pot.model, pot.ps, pot.st
    nb, order, ctx = DeepMDMolly.prepare(pot, x, nothing, types)
    s = model.slots[model.weight_slots]
    w, _ = DeepMDMolly.zbl_weights_pullback(model, nb.D[:, s, :], ctx.mask[s, :])
    @test w ≈ DeepMDMolly.zbl_weights(model, nb.D[:, s, :], ctx.mask[s, :]) rtol = rtol
    @test 0.05 < w[order.iperm[1]] < 0.95
    @test w[order.iperm[5]] == 0
    e, back = DeepMDMolly.model_pullback(model, nb.D, ctx, ps, st)
    G = back(ones(T, length(e)))
    Gz = only(Zygote.gradient(D -> DeepMDMolly.total_energy(D, model, ps, st, ctx), view(nb.D, :, :, :)))
    @test all(isfinite, G)
    @test G ≈ Gz rtol = T == Float32 ? 1e-3 : 1e-9
    if T == Float64
        forces = evaluate(x, nothing, types, pot).forces
        h = 1e-6
        for (a, i) in ((1, 1), (2, 3), (1, 2))
            step = zeros(size(x))
            step[a, i] = h
            numeric = -(energy_at(pot, x .+ step, nothing, types) - energy_at(pot, x .- step, nothing, types)) / 2h
            @test forces[a, i] ≈ numeric rtol = 1e-5
        end
    end
    @test_throws "smin_alpha" with_alpha(0.0)
end

@testset "PairTabModel: distance bounds" begin
    coeffs = zeros(Float64, 4, 2, 1, 1)
    coeffs[4, :, 1, 1] .= [10.0, 20.0]
    coeffs[3, :, 1, 1] .= [2.0, 4.0]
    m = DeepMDMolly.PairTabModel(DeepMDMolly.NeighborSpec(3.0, [4], true), 1.5, 0.5, coeffs, ["A"], fill(false, 1, 1))
    st = (; out_bias=zeros(Float64, 1))
    pot = DeepPotential(m, NamedTuple(), st)
    @test_throws "below the pair table's lower bound" evaluate([0.0 1.4; 0 0; 0 0], nothing, [1, 1], pot)
    @test_throws "below the pair table's lower bound" evaluate([0.0 0.25; 0 0; 0 0], nothing, [1, 1], pot; forces=false)
    @test evaluate([0.0 1.5; 0 0; 0 0], nothing, [1, 1], pot; forces=false).energy ≈ 10.0
    @test evaluate([0.0 2.0; 0 0; 0 0], nothing, [1, 1], pot; forces=false).energy ≈ 20.0
    # Empty slots (distance 1.0 in slot_distances) do not trigger the rmin = 1.5 lower bound.
    @test evaluate(zeros(3, 1), nothing, [1], pot; forces=false).energy == 0.0
    @test evaluate(zeros(3, 1), nothing, [1], pot).energy == 0.0
    x175 = [0.0 1.75; 0 0; 0 0]
    ref175 = evaluate(x175, nothing, [1, 1], pot)
    @test ref175.energy ≈ 11.0
    for backend in (AutoZygote(), AutoForwardDiff())
        rb = evaluate(x175, nothing, [1, 1], DeepPotential(m, NamedTuple(), st; backend))
        @test rb.energy ≈ ref175.energy
        @test rb.forces ≈ ref175.forces atol = 1e-12
        r0 = evaluate(zeros(3, 1), nothing, [1], DeepPotential(m, NamedTuple(), st; backend))
        @test r0.energy == 0.0 && all(iszero, r0.forces)
    end
    # Float32 exact lower bound and padding above rcut.
    m32 = DeepMDMolly.PairTabModel(DeepMDMolly.NeighborSpec(4.1, [4], true), 0.01, 0.01,
                                   Float32.(coeffs), ["A"], fill(false, 1, 1))
    @test DeepMDMolly.spline_interval(m32, Float32(0.01)) == (1, 0.0f0)
    @test_throws "below the pair table's lower bound" DeepMDMolly.spline_interval(m32, prevfloat(Float32(0.01)))
    m32_pad = DeepMDMolly.PairTabModel(DeepMDMolly.NeighborSpec(4.1, [4], true), 1.5, 0.5,
                                       Float32.(coeffs), ["A"], fill(false, 1, 1))
    @test evaluate(zeros(3, 1), nothing, [1], DeepPotential(m32_pad, NamedTuple(), (; out_bias=zeros(Float32, 1)));
                   forces=false).energy == 0.0f0
    # Upper-end rounding clamps k before computing offset uu - k.
    m_round = DeepMDMolly.PairTabModel(DeepMDMolly.NeighborSpec(5.0, [4], true), 0.0, 0.7,
                                       zeros(Float64, 4, 5, 1, 1), ["A"], fill(false, 1, 1))
    @test DeepMDMolly.spline_interval(m_round, prevfloat(3.5)) == (5, 1.0)
    m_round32 = DeepMDMolly.PairTabModel(DeepMDMolly.NeighborSpec(3.0, [4], true), 0.1, 0.7,
                                         zeros(Float32, 4, 3, 1, 1), ["A"], fill(false, 1, 1))
    @test DeepMDMolly.spline_interval(m_round32, prevfloat(Float32(0.1 + 3 * 0.7))) == (3, 1.0f0)
    zbl = DeepPotential(model_path("dpa1_zbl"))
    @test_throws "below the pair table's lower bound" evaluate([0.0 0.005; 0 0; 0 0], nothing, [1, 2], zbl)
end

# deepmd-kit's exponential switch w = exp(-e) with e = exp(20 (r - rmin) / rmin) has the
# derivative -(20 / rmin) w e. e overflows past r = 5.4 rmin in single precision (36 rmin in
# double), where w is 0 and the product would be NaN: in the hand-written derivatives and in
# those Zygote and ForwardDiff take of the generic code.
@testset "exponential switch past its overflow, $T" for T in (Float32, Float64)
    rmin, rmax = 0.5, 4.0
    a = big(20) / big(T(rmin))
    for r in T.(0.05:0.05:3.95)
        w, dw = DeepMDMolly.switch_weight_and_derivative(r, rmin, rmax, true)
        @test w == DeepMDMolly.exp_switch_weight(r, rmin, rmax)
        e = exp(a * (big(r) - big(T(rmin))))
        @test isfinite(dw)
        @test dw ≈ T(-a * e * exp(-e)) rtol = (T == Float32 ? 1e-3 : 1e-10) atol = 100 * floatmin(T)
    end
    @test last(DeepMDMolly.switch_weight_and_derivative(T(2.8), rmin, rmax, true)) == 0
    # A small rmin overflows in double precision as well.
    @test last(DeepMDMolly.switch_weight_and_derivative(T(3.9), 0.1, rmax, true)) == 0

    # One atom with a neighbor at each distance, in a direction off the axes.
    rs = T.(0.05:0.05:3.95)
    D = reshape(T[0.48, 0.6, 0.64] .* rs', 3, :, 1)
    mask = ones(T, length(rs), 1)
    ΔR = T.(reshape(sin.(1:4length(rs)), 4, :, 1))
    env(D) = sum(ΔR .* DeepMDMolly.env_matrix(D, mask, rmin, rmax; exp_switch=true))
    hand = DeepMDMolly.env_matrix_pullback(ΔR, D, mask, rmin, rmax; exp_switch=true)
    tol = T == Float32 ? 1e-4 : 1e-12
    for g in (only(Zygote.gradient(env, D)), DeepMDMolly.ForwardDiff.gradient(env, D))
        @test all(isfinite, g)
        @test g ≈ hand rtol = tol
    end
    Δsw = T.(reshape(cos.(1:length(rs)), :, 1))
    sw(D) = sum(Δsw .* DeepMDMolly.switch_weights(D, mask, rmin, rmax; exp_switch=true))
    hand = DeepMDMolly.switch_pullback!(zero(D), Δsw, D, mask, rmin, rmax; exp_switch=true)
    for g in (only(Zygote.gradient(sw, D)), DeepMDMolly.ForwardDiff.gradient(sw, D))
        @test all(isfinite, g)
        @test g ≈ hand rtol = tol
    end
end

# DPA-3 with the exponential switch and a smoothing radius far below deepmd-kit's advice
# (0.5 Å for a 4 Å cutoff): the atoms no longer see each other at 2.8 Å, and the forces
# are zero, not NaN.
@testset "DPA-3: exponential switch with a small smoothing radius" begin
    tree = read_dp(model_path("dpa3"))
    args = tree["model"]["descriptor"]["repflow_args"]
    @test !args["use_exp_switch"] && args["e_rcut_smth"] == 0.5
    with_args(changes...) = merge(tree, Dict("model" => merge(tree["model"], Dict("descriptor" =>
        merge(tree["model"]["descriptor"], Dict("repflow_args" => merge(args, Dict(changes...))))))))
    switched = with_args("use_exp_switch" => true)
    types = [1, 2]
    double = DeepPotential(switched)
    for T in (Float32, Float64), r in (0.52, 2.8)
        x = [0.0 r; 0 0; 0 0]
        result = evaluate(x, nothing, types, DeepPotential(switched; precision=T))
        @test all(isfinite, result.forces) && all(isfinite, result.virial)
        h = 1e-5
        numeric = (energy_at(double, x .- [h 0; 0 0; 0 0], nothing, types) -
                   energy_at(double, x .+ [h 0; 0 0; 0 0], nothing, types)) / 2h
        @test result.forces[1, 1] ≈ numeric rtol = (T == Float32 ? 1e-3 : 1e-6) atol = 1e-6
        if EXTENDED   # Zygote takes about 2 minutes to compile DPA-3.
            generic = evaluate(x, nothing, types, DeepPotential(switched; precision=T, backend=AutoZygote()))
            @test generic.forces ≈ result.forces rtol = (T == Float32 ? 1e-4 : 1e-10) atol = 1e-6
            @test generic.virial ≈ result.virial rtol = (T == Float32 ? 1e-4 : 1e-10) atol = 1e-6
        end
    end
    @test_throws "use_exp_switch" DeepPotential(with_args("use_exp_switch" => true, "e_rcut_smth" => 0.0))
end

# Every part of a linear model receives the same frame parameters, so parts that take
# different ones are rejected when the model is built.
@testset "linear models: parts with other inputs" begin
    tree = read_dp(model_path("dpa1_linear"))["model"]
    plain = read_dp(model_path("se_e2_a"))["model"]
    with_fparam = read_dp(model_path("se_e2_a_fparam"))["model"]
    @test plain["type_map"] == with_fparam["type_map"] == tree["type_map"]
    DeepMDMolly.build_model(merge(tree, Dict("models" => [plain, plain])), Float64)   # builds
    @test_throws "different frame or atomic parameters" DeepMDMolly.build_model(
        merge(tree, Dict("models" => [plain, with_fparam])), Float64)
end

# deepmd-kit's per-atom virials of message-passing models depend on the positions wrapped
# into the cell, which moving an atom by a lattice vector leaves alone.
@testset "message passing: invariances, $name" for name in ("dpa2", "dpa3")
    (; x, cell, types) = fixture_config("small_cubic")
    n = size(x, 2)
    θ = 0.7
    Q = [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1]
    pot = DeepPotential(model_path(name); skin=0.0)
    r = evaluate(x, cell, types, pot; atomic=true)
    rq = evaluate(Q * x, Q * cell, types, pot)
    @test rq.energy ≈ r.energy rtol = 1e-12
    @test rq.forces ≈ Q * r.forces atol = 1e-10
    @test rq.virial ≈ Q * r.virial * Q' atol = 1e-10
    p = [1; 1 .+ randperm(Xoshiro(3), n - 1)]
    rp = evaluate(x[:, p], cell, types[p], pot; atomic=true)
    @test rp.energy ≈ r.energy rtol = 1e-12
    @test rp.forces ≈ r.forces[:, p] atol = 1e-10
    @test rp.atom_virial ≈ r.atom_virial[:, :, p] atol = 1e-10
    xs = copy(x)
    xs[:, 2] .+= cell[:, 1] .- 2 .* cell[:, 3]
    rs = evaluate(xs, cell, types, pot; atomic=true)
    @test rs.forces ≈ r.forces atol = 1e-10
    @test rs.atom_virial ≈ r.atom_virial atol = 1e-10
end

@testset "DPA-1 invariances and the first atom" begin
    (; x, cell, types) = fixture_config("small_cubic")
    n = size(x, 2)
    θ = 0.9
    Q = [cos(θ) 0 sin(θ); 0 1 0; -sin(θ) 0 cos(θ)]
    for name in ("dpa1", "se_atten_v2")
        pot = DeepPotential(model_path(name); skin=0.0)
        r = evaluate(x, cell, types, pot)
        rq = evaluate(Q * x, Q * cell, types, pot)
        @test rq.energy ≈ r.energy rtol = 1e-12
        @test rq.forces ≈ Q * r.forces atol = 1e-10
        rt = evaluate(x .+ [1.3, 0.2, -0.6], cell, types, pot)
        @test rt.energy ≈ r.energy rtol = 1e-12
        # Permutations that keep the first atom first.
        p = [1; 1 .+ randperm(Xoshiro(2), n - 1)]
        rp = evaluate(x[:, p], cell, types[p], pot)
        @test rp.energy ≈ r.energy rtol = 1e-12
        @test rp.forces ≈ r.forces[:, p] atol = 1e-10
    end
    # In concat mode the empty neighbor slots carry the first atom's type, as in deepmd-kit,
    # so the energy depends on which atom comes first. deepmd-kit 3.2.0's energies (PyTorch
    # backend) with the first atom of each type moved to the front:
    pot = DeepPotential(model_path("dpa1"))
    for (t, e) in zip(1:3, (13.538390747486105, 13.496364666642599, 13.48873854939286))
        i = findfirst(==(t), types)
        p = [i; setdiff(1:n, i)]
        @test evaluate(x[:, p], cell, types[p], pot; forces=false).energy ≈ e atol = 1e-10
    end
end
