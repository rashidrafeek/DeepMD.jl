# Neighbor search against brute force, and what is reused between calls.

using DeepMDMolly: find_candidates, Candidates, AtomOrder, NeighborSpec, pad_neighbors

# All (i, j, image) with |x_j + C image - x_i| <= rc, searching images up to nmax.
function brute_force_pairs(x, cell, rc; nmax=5)
    n = size(x, 2)
    images = cell === nothing ? [[0, 0, 0]] : vec([[a, b, c] for a in -nmax:nmax, b in -nmax:nmax, c in -nmax:nmax])
    pairs = Set{Tuple{Int, Int, Vector{Int}}}()
    for i in 1:n, j in 1:n, img in images
        (i == j && iszero(img)) && continue
        shift = cell === nothing ? zeros(3) : cell * img
        norm(x[:, j] + shift - x[:, i]) <= rc && push!(pairs, (i, j, img))
    end
    return pairs
end

candidate_pairs(c::Candidates) =
    Set((i, c.neighbor[k], Vector(c.image[k])) for i in 1:(length(c.offsets) - 1)
        for k in c.offsets[i]:(c.offsets[i + 1] - 1))

random_cell(rng) = [8.0 0 0; 0 7.0 0; 0 0 9.0] .+ 1.5 .* (rand(rng, 3, 3) .- 0.5)

@testset "candidate search matches brute force" begin
    rng = Xoshiro(1)
    for config in fixture_configs()
        (; x, cell) = fixture_config(config)
        # Cutoffs avoid the fixture cell lengths, where images sit exactly at rc.
        for rc in (2.5, 4.0, 5.3)
            @test candidate_pairs(find_candidates(x, cell, rc)) == brute_force_pairs(x, cell, rc)
        end
    end
    # Skewed cells, atoms far outside the cell, a cell thinner than the cutoff.
    for trial in 1:5
        cell = random_cell(rng)
        x = cell * (3 .* rand(rng, 3, 20) .- 1)
        @test candidate_pairs(find_candidates(x, cell, 4.5)) == brute_force_pairs(x, cell, 4.5)
    end
    thin = [10.0 0 0; 0 10.0 0; 0 0 2.0]
    x = thin * rand(rng, 3, 6)
    @test candidate_pairs(find_candidates(x, thin, 4.5)) == brute_force_pairs(x, thin, 4.5)
    # Pairs spread over a large region, for which the cell list takes fewer, larger bins.
    x = 100 .* rand(rng, 3, 15)
    x = [x x .+ 3 .* (rand(rng, 3, 15) .- 0.5)]
    @test length(candidate_pairs(find_candidates(x, nothing, 4.5))) >= 30
    @test candidate_pairs(find_candidates(x, nothing, 4.5)) == brute_force_pairs(x, nothing, 4.5)
end

@testset "padded slots" begin
    (; x, cell, types) = fixture_config("dense_overflow")
    order = AtomOrder(types, 3)
    @test issorted(order.types)
    @test order.types == types[order.perm]
    candidates = find_candidates(x, cell, 4.0)
    pairs = brute_force_pairs(x, cell, 4.0)
    # (distance, neighbor) for the neighbors of atom i within the cutoff, nearest first.
    near(i) = sort([(norm(x[:, j] + cell * img - x[:, i]), j) for (ii, j, img) in pairs if ii == i])
    # Each type's section holds the nearest neighbors of that type among considered(i).
    function check_sections(spec, considered)
        nb = pad_neighbors((spec,), x, cell, candidates, order)
        for s in 1:size(x, 2)
            kept = considered(order.perm[s])
            for t in 1:3
                want = [r for (r, j) in kept if types[j] == t][1:min(end, spec.sel[t])]
                slots = (sum(spec.sel[1:(t - 1)]) + 1):sum(spec.sel[1:t])
                got = [norm(nb.D[:, k, s]) for k in slots if nb.mask[k, s] == 1]
                @test got ≈ want
                @test all(types[order.perm[nb.index[k, s]]] == t for k in slots if nb.mask[k, s] == 1)
            end
            pad = nb.mask[:, s] .== 0
            @test all(nb.index[pad, s] .== s)
            @test all(iszero, nb.D[:, pad, s])
        end
        return nb
    end
    # deepmd-kit's PyTorch and NumPy backends: the sum(sel) nearest, then at most sel[t]
    # per type. Its TensorFlow backend: the sel[t] nearest of each type.
    filled = check_sections(NeighborSpec(4.0, [3, 4, 2], false), i -> near(i)[1:min(end, 9)])
    filled_tf = check_sections(NeighborSpec(4.0, [3, 4, 2], false, true), near)
    @test sum(filled_tf.mask) > sum(filled.mask)
    # Mixed types: one section in distance order.
    mixed = NeighborSpec(4.0, [7], true)
    nbm = pad_neighbors((mixed,), x, cell, find_candidates(x, cell, 4.0), order)
    r = [norm(nbm.D[:, k, 1]) for k in 1:7 if nbm.mask[k, 1] == 1]
    @test issorted(r)
end

# Two atoms in a small cubic cell: each has 8 images of the other at one distance and 6 of
# itself at another, more than the sections hold, so the order of ties decides which are
# kept. It does not depend on the candidates' order.
@testset "padded slots: ties" begin
    cell = [3.0 0 0; 0 3.0 0; 0 0 3.0]
    x = [0.0 1.5; 0.0 1.5; 0.0 1.5]
    order = AtomOrder([1, 2], 2)
    candidates = find_candidates(x, cell, 3.5)
    @test diff(candidates.offsets) == [14, 14]
    rng = Xoshiro(4)
    # Filled slots: of the nearest 8 (all images of the other atom), as many as their type's
    # section holds; the nearest sel[t] of each type t; the nearest 7.
    for (spec, filled) in ((NeighborSpec(3.5, [3, 5], false), [5, 3]), (NeighborSpec(3.5, [3, 5], false, true), [8, 8]),
                           (NeighborSpec(3.5, [7], true), [7, 7]))
        nb = pad_neighbors((spec,), x, cell, candidates, order)
        @test vec(sum(nb.mask; dims=1)) == filled
        for trial in 1:5
            p = reduce(vcat, [(candidates.offsets[i] - 1) .+ randperm(rng, 14) for i in 1:2])
            shuffled = Candidates(candidates.offsets, candidates.neighbor[p], candidates.image[p])
            nbs = pad_neighbors((spec,), x, cell, shuffled, order)
            @test nbs.D == nb.D && nbs.index == nb.index && nbs.mask == nb.mask
        end
    end
end

@testset "candidate reuse with a skin" begin
    (; x, cell, types) = fixture_config("small_cubic")
    pot = DeepPotential(model_path("se_e2_a"); skin=1.0)
    fresh = DeepPotential(model_path("se_e2_a"); skin=0.0)
    rng = Xoshiro(2)
    evaluate(x, cell, types, pot)
    @test DeepMDMolly.neighbor_rebuilds(pot) == 1
    # Small moves reuse the candidates and give the same result as a fresh search.
    x2 = x .+ 0.2 .* (rand(rng, 3, size(x, 2)) .- 0.5)
    r, r_fresh = evaluate(x2, cell, types, pot), evaluate(x2, cell, types, fresh)
    @test DeepMDMolly.neighbor_rebuilds(pot) == 1
    @test r.energy ≈ r_fresh.energy rtol = 1e-12
    @test r.forces ≈ r_fresh.forces rtol = 1e-10
    # Wrapping atoms back into the cell is not a move.
    x3 = x2 .+ cell * rand(rng, -1:1, 3, size(x, 2))
    r3 = evaluate(x3, cell, types, pot)
    @test DeepMDMolly.neighbor_rebuilds(pot) == 1
    @test r3.energy ≈ r.energy rtol = 1e-12
    @test r3.forces ≈ r.forces rtol = 1e-10
    # A move beyond skin / 2 or a new cell triggers a rebuild.
    x4 = copy(x2)
    x4[:, 1] .+= [0.6, 0, 0]
    evaluate(x4, cell, types, pot)
    @test DeepMDMolly.neighbor_rebuilds(pot) == 2
    evaluate(1.01 .* x4, 1.01 .* cell, types, pot)
    @test DeepMDMolly.neighbor_rebuilds(pot) == 3
    evaluate(x4, nothing, types, pot)
    @test DeepMDMolly.neighbor_rebuilds(pot) == 4
end

# Changes to a potential's parameters or state take effect on the next call.
@testset "no stale energies" begin
    (; x, cell, types) = fixture_config("small_cubic")
    pot = DeepPotential(model_path("se_e2_a"))
    e = evaluate(x, cell, types, pot).energy
    pot.st.out_bias .+= 0.5
    @test evaluate(x, cell, types, pot; forces=false).energy ≈ e + 0.5 * length(types)
    @test evaluate(x, cell, types, pot; atomic=true).energy ≈ e + 0.5 * length(types)
end

@testset "huge nonperiodic extents" begin
    for far in (1e10, 1e20)
        cand = find_candidates([0.0 1.5 far; 0.0 0.0 far; 0.0 0.0 far], nothing, 4.0)
        @test cand.offsets == [1, 2, 3, 3]
        @test cand.neighbor == [2, 1]
    end
    s = DeepMDMolly.grid_shape(DeepMDMolly.SVector(1e308, 1.0, 1.0), 0.5, 2)
    @test all(>=(1), s) && prod(s) <= 8 * 2 + 64
end
