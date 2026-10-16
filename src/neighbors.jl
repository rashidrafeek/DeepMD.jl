# Neighbor lists in two stages:
#
# 1. `find_candidates`: every pair within `rcut + skin`, over all periodic images, from a
#    cell list. Expensive, and reusable while atoms move less than `skin / 2`.
# 2. `pad_neighbors`: each evaluation selects deepmd-kit's padded neighbor slots from the
#    candidates and computes the displacement vectors the model takes as input.
#
# Positions are 3 × natoms matrices; a cell is a 3 × 3 matrix whose columns are the
# lattice vectors, or `nothing` for a nonperiodic system.

"""
    NeighborSpec(rcut, sel, mixed_types, per_type=false)

One padded neighbor list a descriptor needs. With `mixed_types = false`, slots are split
into sections of `sel[t]` slots for neighbors of type `t`; otherwise there are `sum(sel)`
slots for neighbors of any type. Within that, neighbors are sorted by distance.

The sections differ between deepmd-kit's backends when an atom has more neighbors of some
type than `sel` allows. Its PyTorch and NumPy backends take the nearest `sum(sel)`
neighbors of any type and sort those into the sections, so a type can get fewer than
`sel[t]` neighbors although more are within `rcut`. Its TensorFlow backend, and
`per_type`, fill each section with the nearest `sel[t]` neighbors of that type.
"""
struct NeighborSpec
    rcut::Float64
    sel::Vector{Int}
    mixed_types::Bool
    per_type::Bool
end

NeighborSpec(rcut, sel, mixed_types) = NeighborSpec(rcut, sel, mixed_types, false)

nslots(spec::NeighborSpec) = sum(spec.sel)

Base.:(==)(a::NeighborSpec, b::NeighborSpec) =
    a.rcut == b.rcut && a.sel == b.sel && a.mixed_types == b.mixed_types && a.per_type == b.per_type
Base.hash(s::NeighborSpec, h::UInt) = hash((s.rcut, s.sel, s.mixed_types, s.per_type), hash(NeighborSpec, h))

"""
    Candidates

Candidate neighbors in compressed sparse form: for atom `i`, entries
`offsets[i]:offsets[i + 1] - 1` hold a neighbor index and the lattice image such that
the neighbor sits at `x[:, j] + cell * image`.
"""
struct Candidates
    offsets::Vector{Int}
    neighbor::Vector{Int}
    image::Vector{SVector{3, Int}}
end

positions_svec(x::AbstractMatrix{T}) where {T} = [SVector{3, T}(x[1, i], x[2, i], x[3, i]) for i in axes(x, 2)]

# Distances between opposite faces of the cell spanned by the columns of C.
function face_distances(C::SMatrix{3, 3})
    a, b, c = C[:, 1], C[:, 2], C[:, 3]
    V = abs(det(C))
    return SVector(V / norm(cross(b, c)), V / norm(cross(c, a)), V / norm(cross(a, b)))
end

# Split 1:n into one chunk per thread, run f(chunk) on each, and return the results.
function map_chunks(f, n::Integer)
    nchunks = min(n, Threads.nthreads())
    nchunks <= 1 && return [f(1:n)]
    bounds = round.(Int, range(0, n; length=nchunks + 1))
    tasks = [Threads.@spawn f((bounds[c] + 1):bounds[c + 1]) for c in 1:nchunks]
    return fetch.(tasks)
end

"""
    find_candidates(x, cell, rc) -> Candidates

All pairs closer than `rc`, including every periodic image. Atoms may lie outside the cell.
"""
function find_candidates(x::AbstractMatrix{T}, cell, rc::Real) where {T}
    n = size(x, 2)
    pos = positions_svec(x)
    zero_image = zero(SVector{3, Int})
    if cell === nothing
        wraps = fill(zero_image, n)
        home = pos
        gpos, gatom, gimage = pos, collect(1:n), fill(zero_image, n)
    else
        # Search with wrapped positions, then express images relative to the input positions.
        C = SMatrix{3, 3, T}(cell)
        Cinv = inv(C)
        frac = [Cinv * p for p in pos]
        wraps = [SVector{3, Int}(floor.(Int, f)) for f in frac]
        fwrapped = [f - w for (f, w) in zip(frac, wraps)]
        home = [C * f for f in fwrapped]
        margin = T(rc) ./ face_distances(C)
        nimg = ceil.(Int, margin)
        gpos, gatom, gimage = SVector{3, T}[], Int[], SVector{3, Int}[]
        for c in -nimg[3]:nimg[3], b in -nimg[2]:nimg[2], a in -nimg[1]:nimg[1]
            img = SVector(a, b, c)
            for i in 1:n
                f = fwrapped[i] + img
                all(-margin .<= f .<= 1 .+ margin) || continue
                push!(gpos, C * f)
                push!(gatom, i)
                push!(gimage, img)
            end
        end
    end

    # Cell list over all images with bins at least rc wide.
    lo = reduce((p, q) -> min.(p, q), gpos)
    hi = reduce((p, q) -> max.(p, q), gpos)
    nbins = max.(1, floor.(Int, (hi - lo) ./ T(rc)))
    while prod(nbins) > 8 * length(gpos) + 64
        nbins = max.(1, nbins .÷ 2)
    end
    binsize = max.((hi - lo) ./ nbins, T(rc))
    bin_of(p) = clamp.(floor.(Int, (p - lo) ./ binsize) .+ 1, 1, nbins)
    linear = LinearIndices(Tuple(nbins))
    gbin = [linear[bin_of(p)...] for p in gpos]
    bin_start = zeros(Int, length(linear) + 1)
    for b in gbin
        bin_start[b + 1] += 1
    end
    cumsum!(bin_start, bin_start)
    bin_items = Vector{Int}(undef, length(gpos))
    fill_pos = bin_start[1:end-1] .+ 1
    for (g, b) in enumerate(gbin)
        bin_items[fill_pos[b]] = g
        fill_pos[b] += 1
    end

    rc2 = T(rc)^2
    chunks = map_chunks(n) do atoms
        neighbor, image, counts = Int[], SVector{3, Int}[], Int[]
        for i in atoms
            p = home[i]
            bi = bin_of(p)
            before = length(neighbor)
            for bz in max(bi[3] - 1, 1):min(bi[3] + 1, nbins[3]),
                by in max(bi[2] - 1, 1):min(bi[2] + 1, nbins[2]),
                bx in max(bi[1] - 1, 1):min(bi[1] + 1, nbins[1])
                b = linear[bx, by, bz]
                for g in (bin_start[b] + 1):bin_start[b + 1]
                    item = bin_items[g]
                    j, img = gatom[item], gimage[item]
                    (j == i && img == zero_image) && continue
                    d = gpos[item] - p
                    if dot(d, d) <= rc2
                        push!(neighbor, j)
                        push!(image, img - wraps[j] + wraps[i])
                    end
                end
            end
            push!(counts, length(neighbor) - before)
        end
        (neighbor, image, counts)
    end
    offsets = cumsum(vcat(1, reduce(vcat, (c[3] for c in chunks))))
    return Candidates(offsets, reduce(vcat, (c[1] for c in chunks)), reduce(vcat, (c[2] for c in chunks)))
end

"""
    AtomOrder(types, ntypes)

The model's internal atom order: atoms sorted by type, keeping the input order within a
type, so each type occupies a contiguous range.
"""
struct AtomOrder
    perm::Vector{Int}                # model order -> input order
    iperm::Vector{Int}               # input order -> model order
    types::Vector{Int}               # types in model order
    ranges::Vector{UnitRange{Int}}   # model-order range of each type
end

function AtomOrder(types::AbstractVector{<:Integer}, ntypes::Integer)
    all(t -> 1 <= t <= ntypes, types) ||
        throw(ArgumentError("atom types must lie in 1:$ntypes"))
    groups = [findall(==(t), types) for t in 1:ntypes]
    perm = reduce(vcat, groups)
    iperm = invperm(perm)
    stops = cumsum(length.(groups))
    ranges = [(stop - length(g) + 1):stop for (g, stop) in zip(groups, stops)]
    return AtomOrder(perm, iperm, Vector{Int}(types[perm]), ranges)
end

"""
    PaddedNeighbors

The padded neighbor slots of every atom for all of a model's `NeighborSpec`s, stacked
along the slot axis, in model atom order:

- `D`: 3 × nnei × natoms displacements `x[j] + shift - x[i]`, zero for padding;
- `index`: neighbor of each slot, the atom itself for padding;
- `mask`: 1 for real neighbors, 0 for padding.
"""
struct PaddedNeighbors{T}
    D::Array{T, 3}
    index::Matrix{Int}
    mask::Matrix{T}
end

"""
    pad_neighbors(specs, x, cell, candidates, order) -> PaddedNeighbors

Fill each spec's slots the way deepmd-kit does: neighbors within `rcut` sorted by
distance, the nearest `sum(sel)` kept, and then, unless `mixed_types`, the first `sel[t]`
of each type `t` placed in that type's section. With `per_type`, all neighbors within
`rcut` are candidates for the sections, not only the nearest `sum(sel)`.
"""
function pad_neighbors(specs, x::AbstractMatrix{T}, cell, cand::Candidates, order::AtomOrder) where {T}
    nat = size(x, 2)
    nnei = sum(nslots, specs)
    pos = positions_svec(x)
    C = cell === nothing ? zero(SMatrix{3, 3, T}) : SMatrix{3, 3, T}(cell)
    D = zeros(T, 3, nnei, nat)
    index = repeat((1:nat)', nnei, 1)
    mask = zeros(T, nnei, nat)
    ntypes = length(order.ranges)
    map_chunks(nat) do atoms
        found = Tuple{T, Int, SVector{3, T}}[]
        filled = zeros(Int, ntypes)
        for s in atoms
            i = order.perm[s]
            empty!(found)
            for c in cand.offsets[i]:(cand.offsets[i + 1] - 1)
                j = cand.neighbor[c]
                d = pos[j] + C * cand.image[c] - pos[i]
                push!(found, (norm(d), j, d))
            end
            sort!(found; by=first)
            offset = 0
            for spec in specs
                nsel = nslots(spec)
                kept = 0
                fill!(filled, 0)
                for (r, j, d) in found
                    r > spec.rcut && break
                    if spec.mixed_types || !spec.per_type
                        kept == nsel && break
                        kept += 1
                    end
                    if spec.mixed_types
                        slot = offset + kept
                    else
                        t = order.types[order.iperm[j]]
                        filled[t] < spec.sel[t] || continue
                        filled[t] += 1
                        slot = offset + sum(view(spec.sel, 1:(t - 1))) + filled[t]
                    end
                    D[:, slot, s] = d
                    index[slot, s] = order.iperm[j]
                    mask[slot, s] = 1
                end
                offset += nsel
            end
        end
    end
    return PaddedNeighbors(D, index, mask)
end
