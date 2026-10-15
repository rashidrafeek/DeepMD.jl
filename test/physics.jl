# Forces and virials as derivatives of the energy, and the symmetries of the model.

energy_at(pot, x, cell, types) = evaluate(pot, x, cell, types; forces=false).energy

@testset "derivatives: $name" for name in SUPPORTED_MODELS
    pot = DeepPotential(model_path(name); skin=0.0)
    (; x, cell, types) = fixture_config("triclinic")
    r = evaluate(pot, x, cell, types)
    h = 1e-5
    for (a, i) in ((1, 1), (2, 7), (3, 19))
        xp, xm = copy(x), copy(x)
        xp[a, i] += h
        xm[a, i] -= h
        fd = -(energy_at(pot, xp, cell, types) - energy_at(pot, xm, cell, types)) / 2h
        @test r.forces[a, i] ≈ fd atol = 1e-8
    end
    # Under a strain x -> (I + ε) x of positions and cell, W = -(∂E/∂ε)ᵀ.
    W_fd = zeros(3, 3)
    for a in 1:3, b in 1:3
        ε = zeros(3, 3)
        ε[a, b] = h
        Ep = energy_at(pot, (I + ε) * x, (I + ε) * cell, types)
        Em = energy_at(pot, (I - ε) * x, (I - ε) * cell, types)
        W_fd[b, a] = -(Ep - Em) / 2h
    end
    @test r.virial ≈ W_fd atol = 1e-8
end

@testset "AD backends agree with the built-in derivatives" begin
    (; x, cell, types) = fixture_config("triclinic")
    for name in SUPPORTED_MODELS
        r = evaluate(DeepPotential(model_path(name)), x, cell, types)
        rz = evaluate(DeepPotential(model_path(name); backend=AutoZygote()), x, cell, types)
        @test rz.energy ≈ r.energy rtol = 1e-12
        @test rz.forces ≈ r.forces atol = 1e-12
        @test rz.virial ≈ r.virial atol = 1e-12
    end
end

@testset "invariances" begin
    pot = DeepPotential(model_path("se_e2_a"); skin=0.0)
    (; x, cell, types) = fixture_config("triclinic")
    r = evaluate(pot, x, cell, types; atomic=true)
    @test sum(r.forces; dims=2) ≈ zeros(3, 1) atol = 1e-10
    @test r.virial ≈ r.virial' atol = 1e-10
    @test dropdims(sum(r.atom_virial; dims=3); dims=3) ≈ r.virial atol = 1e-10
    # Rotation of positions and cell.
    θ = 0.7
    Q = [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1] * [1 0 0; 0 cos(1.1) -sin(1.1); 0 sin(1.1) cos(1.1)]
    rq = evaluate(pot, Q * x, Q * cell, types)
    @test rq.energy ≈ r.energy rtol = 1e-12
    @test rq.forces ≈ Q * r.forces atol = 1e-10
    @test rq.virial ≈ Q * r.virial * Q' atol = 1e-10
    # Translation, and periodic images of atoms.
    rt = evaluate(pot, x .+ [0.3, -1.7, 2.2], cell, types)
    @test rt.energy ≈ r.energy rtol = 1e-12
    @test rt.forces ≈ r.forces atol = 1e-10
    ri = evaluate(pot, x .+ cell * rand(Xoshiro(4), -2:2, 3, size(x, 2)), cell, types)
    @test ri.energy ≈ r.energy rtol = 1e-12
    @test ri.forces ≈ r.forces atol = 1e-10
    # Permutation of atoms.
    p = randperm(Xoshiro(3), size(x, 2))
    rp = evaluate(pot, x[:, p], cell, types[p]; atomic=true)
    @test rp.energy ≈ r.energy rtol = 1e-12
    @test rp.forces ≈ r.forces[:, p] atol = 1e-10
    @test rp.atom_energy ≈ r.atom_energy[p] atol = 1e-12
    @test rp.atom_virial ≈ r.atom_virial[:, :, p] atol = 1e-10
    # Errors.
    @test_throws ArgumentError evaluate(pot, x, cell, fill(4, size(x, 2)))
    @test_throws DimensionMismatch evaluate(pot, x, cell, types[1:end-1])
end
