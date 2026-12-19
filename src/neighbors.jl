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
    NeighborSpec(rcut, sel, mixed_types, per_type=false, nearest=sum(sel))

One padded neighbor list a descriptor needs. With `mixed_types = false`, slots are split
into sections of `sel[t]` slots for neighbors of type `t`; otherwise there are `sum(sel)`
slots for neighbors of any type. Within that, neighbors are sorted by distance.

The sections differ between deepmd-kit's backends when an atom has more neighbors of some
type than `sel` allows. Its PyTorch and NumPy backends take the `nearest` neighbors of any
type (normally `sum(sel)`) and sort those into the sections, so a type can get fewer than
`sel[t]` neighbors although more are within `rcut`. Its TensorFlow backend, and
`per_type`, fill each section with the nearest `sel[t]` neighbors of that type.
"""
struct NeighborSpec
    rcut::Float64
    sel::Vector{Int}
    mixed_types::Bool
    per_type::Bool
    nearest::Int
end

NeighborSpec(rcut, sel, mixed_types, per_type=false) = NeighborSpec(rcut, sel, mixed_types, per_type, sum(sel))

nslots(spec::NeighborSpec) = sum(spec.sel)

Base.:(==)(a::NeighborSpec, b::NeighborSpec) =
    a.rcut == b.rcut && a.sel == b.sel && a.mixed_types == b.mixed_types && a.per_type == b.per_type &&
    a.nearest == b.nearest
Base.hash(s::NeighborSpec, h::UInt) =
    hash((s.rcut, s.sel, s.mixed_types, s.per_type, s.nearest), hash(NeighborSpec, h))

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
    home, wraps, points = search_points(positions_svec(x), cell, T(rc))
    grid = CellGrid(points..., T(rc))
    rc2 = T(rc)^2
    # Count each atom's candidates, then store them in place.
    offsets = ones(Int, n + 1)
    map_chunks(n) do atoms
        for i in atoms
            offsets[i + 1] = scan_near!(nothing, nothing, 0, grid, home, wraps, i, rc2)
        end
    end
    cumsum!(offsets, offsets)
    neighbor = Vector{Int}(undef, offsets[end] - 1)
    image = Vector{SVector{3, Int}}(undef, offsets[end] - 1)
    map_chunks(n) do atoms
        for i in atoms
            scan_near!(neighbor, image, offsets[i], grid, home, wraps, i, rc2)
        end
    end
    return Candidates(offsets, neighbor, image)
end

# Each atom's position in the search, the image that put it there, and the points searched
# as (positions, atoms, images). Without a cell, the atoms themselves. With one, the atoms
# wrapped into the cell and all their periodic images within rc of it; `scan_near!` then
# expresses the images found relative to the input positions.
function search_points(pos::Vector{SVector{3, T}}, ::Nothing, rc) where {T}
    zero_images = fill(zero(SVector{3, Int}), length(pos))
    return pos, zero_images, (pos, collect(eachindex(pos)), zero_images)
end

function search_points(pos::Vector{SVector{3, T}}, cell, rc) where {T}
    C = SMatrix{3, 3, T}(cell)
    Cinv = inv(C)
    frac = [Cinv * p for p in pos]
    wraps = [SVector{3, Int}(floor.(Int, f)) for f in frac]
    fwrapped = frac .- wraps
    home = [C * f for f in fwrapped]
    margin = rc ./ face_distances(C)
    nimg = ceil.(Int, margin)
    gpos, gatom, gimage = SVector{3, T}[], Int[], SVector{3, Int}[]
    for c in -nimg[3]:nimg[3], b in -nimg[2]:nimg[2], a in -nimg[1]:nimg[1]
        img = SVector(a, b, c)
        for i in eachindex(fwrapped)
            f = fwrapped[i] + img
            all(-margin .<= f .<= 1 .+ margin) || continue
            push!(gpos, C * f)
            push!(gatom, i)
            push!(gimage, img)
        end
    end
    return home, wraps, (gpos, gatom, gimage)
end

# A cell list: bins at least rc / divisions wide, so that the points within rc of a point
# lie within `divisions` bins of its own along each axis. The points are sorted by bin,
# x fastest, with bin b's at starts[b]:(starts[b + 1] - 1), so each row of bins along x is
# one range.
struct CellGrid{T}
    lo::SVector{3, T}
    width::SVector{3, T}
    shape::SVector{3, Int}
    reach::Int
    starts::Vector{Int}
    pos::Vector{SVector{3, T}}
    atom::Vector{Int}
    image::Vector{SVector{3, Int}}
end

const BIN_DIVISIONS = 2

function CellGrid(pos::Vector{SVector{3, T}}, atom, image, rc::T, divisions::Int=BIN_DIVISIONS) where {T}
    lo = reduce((p, q) -> min.(p, q), pos)
    hi = reduce((p, q) -> max.(p, q), pos)
    shape = grid_shape(hi - lo, rc / divisions, length(pos))
    width = max.((hi - lo) ./ shape, rc / divisions)
    linear = LinearIndices(Tuple(shape))
    bins = [linear[bin_of(lo, width, shape, p)...] for p in pos]
    starts = zeros(Int, length(linear) + 1)
    starts[1] = 1
    for b in bins
        starts[b + 1] += 1
    end
    cumsum!(starts, starts)
    next = starts[1:(end - 1)]
    order = similar(bins)
    for (k, b) in enumerate(bins)
        order[next[b]] = k
        next[b] += 1
    end
    return CellGrid(lo, width, shape, divisions, starts, pos[order], atom[order], image[order])
end

# Bins at least `width` wide; fewer, larger ones for points spread thinly (a cluster in a
# large region).
function grid_shape(extent, width, npoints)
    limit = 8 * npoints + 64
    raw = max.(1.0, floor.(Float64.(extent) ./ Float64(width)))
    raw = ifelse.(isfinite.(raw), raw, Float64(limit))
    while !(prod(raw) <= limit)
        raw = max.(1.0, floor.(raw ./ 2))
    end
    return Int.(raw)
end

bin_of(lo, width, shape, p) = clamp.(floor.(Int, (p - lo) ./ width) .+ 1, 1, shape)
bin_of(grid::CellGrid, p) = bin_of(grid.lo, grid.width, grid.shape, p)

# The points within rc of atom i, other than itself. Stores their atoms, and their images
# relative to the input positions, at neighbor[k], image[k] and on, unless `neighbor` is
# `nothing`, and returns how many there are.
function scan_near!(neighbor, image, k, grid::CellGrid, home, wraps, i, rc2)
    p = home[i]
    bx, by, bz = bin_of(grid, p)
    nx, ny, nz = grid.shape
    m = grid.reach
    zero_image = zero(SVector{3, Int})
    count = 0
    @inbounds for z in max(bz - m, 1):min(bz + m, nz), y in max(by - m, 1):min(by + m, ny)
        row = ((z - 1) * ny + (y - 1)) * nx
        for g in grid.starts[row + max(bx - m, 1)]:(grid.starts[row + min(bx + m, nx) + 1] - 1)
            d = grid.pos[g] - p
            dot(d, d) <= rc2 || continue
            j, img = grid.atom[g], grid.image[g]
            (j == i && img == zero_image) && continue
            if neighbor !== nothing
                neighbor[k + count] = j
                image[k + count] = img - wraps[j] + wraps[i]
            end
            count += 1
        end
    end
    return count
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
    ModelContext

What a model needs about a structure besides the displacements `D`, in model atom order:

- `mask` (nnei × natoms): 1 for real neighbors, 0 for empty or excluded slots;
- `types`: each atom's type, and `ranges`, the atoms of each type;
- `neighbor_types` (nnei × natoms): each slot's neighbor type, `padding_type` for empty
  slots (the first atom's type, as in deepmd-kit);
- `index` (nnei × natoms): each slot's neighbor atom, the atom itself for empty slots;
- `fparam`, `aparam`, `charge_spin`: the frame and atomic parameters and the total charge
  and multiplicity, checked against the model, or `nothing`;
- `keep` (1 × nnei × natoms): with type exclusions, 0 for the slots of excluded pairs,
  set by `excluded_as_padding`; otherwise `nothing`.

[`sub_context`](@ref) selects slots and atoms, and `with_context` replaces fields.
"""
struct ModelContext{M, TY, R, NT, I, F, A, C, K}
    mask::M
    types::TY
    ranges::R
    neighbor_types::NT
    padding_type::Int
    index::I
    fparam::F
    aparam::A
    charge_spin::C
    keep::K
end

# The context with the given fields replaced.
function with_context(c::ModelContext; kwargs...)
    field(name) = haskey(kwargs, name) ? kwargs[name] : getfield(c, name)
    return ModelContext(map(field, fieldnames(ModelContext))...)
end
ChainRulesCore.@non_differentiable with_context(::Any)

"""
    sub_context(ctx; slots=:, atoms=:)

The context of some neighbor slots (the slots of one part of a hybrid descriptor or linear
model, or a shorter nested list) and some atoms. A chunk of atoms must have a single type:
its `ranges` are then that type's `1:length(atoms)`.
"""
function sub_context(c::ModelContext; slots=Colon(), atoms=Colon())
    ranges = atoms isa Colon ? c.ranges :
             (t = findfirst(r -> first(atoms) in r, c.ranges);
              [u == t ? (1:length(atoms)) : (1:0) for u in eachindex(c.ranges)])
    return ModelContext(c.mask[slots, atoms], c.types[atoms], ranges, c.neighbor_types[slots, atoms],
                        c.padding_type, c.index[slots, atoms], c.fparam,
                        c.aparam === nothing ? nothing : c.aparam[:, atoms], c.charge_spin,
                        c.keep === nothing ? nothing : c.keep[:, slots, atoms])
end
ChainRulesCore.@non_differentiable sub_context(::Any)

# Its arrays on a device (see `to_device`).
move(device, c::ModelContext) = ModelContext(map(f -> move(device, getfield(c, f)), fieldnames(ModelContext))...)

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
    pad_neighbors([T,] specs, x, cell, candidates, order) -> PaddedNeighbors

Fill each spec's slots the way deepmd-kit does: neighbors within `rcut` sorted by
distance, the nearest `sum(sel)` kept (or `nearest`), and then, unless `mixed_types`, the
first `sel[t]` of each type `t` placed in that type's section. With `per_type`, all
neighbors within `rcut` are candidates for the sections.

Distances and displacements are computed in the precision of `x` and stored as `T`
(default `eltype(x)`), so Float64 positions keep a Float32 model's displacements accurate
far from the origin.
"""
pad_neighbors(specs, x::AbstractMatrix, cell, cand::Candidates, order::AtomOrder) =
    pad_neighbors(eltype(x), specs, x, cell, cand, order)

function pad_neighbors(::Type{T}, specs, x::AbstractMatrix{X}, cell, cand::Candidates,
                       order::AtomOrder) where {T, X}
    nat = size(x, 2)
    nnei = sum(nslots, specs)
    pos = positions_svec(x)
    C = cell === nothing ? zero(SMatrix{3, 3, X}) : SMatrix{3, 3, X}(cell)
    D = zeros(T, 3, nnei, nat)
    index = repeat((1:nat)', nnei, 1)
    mask = zeros(T, nnei, nat)
    map_chunks(nat) do atoms
        fill_slots!(D, index, mask, specs, pos, C, cand, order, atoms)
    end
    return PaddedNeighbors(D, index, mask)
end

# Nearest first. Ties, as between an atom's images on either side in a small cell, go by
# atom and then displacement, so that the slots don't depend on the candidates' order.
nearer((r1, j1, d1), (r2, j2, d2)) =
    r1 < r2 || (r1 == r2 && (j1 < j2 || (j1 == j2 && Tuple(d1) < Tuple(d2))))

function fill_slots!(D, index, mask, specs, pos::Vector{SVector{3, T}}, C, cand, order, atoms) where {T}
    rmax = maximum(spec -> spec.rcut, specs)
    found = Tuple{T, Int, SVector{3, T}}[]
    filled = zeros(Int, length(order.ranges))
    # The slot before each spec's slots, and before each of its type sections.
    before = cumsum([0; [nslots(spec) for spec in specs]])
    sections = [before[k] .+ cumsum([0; spec.sel[1:(end - 1)]]) for (k, spec) in enumerate(specs)]
    for s in atoms
        i = order.perm[s]
        empty!(found)
        for c in cand.offsets[i]:(cand.offsets[i + 1] - 1)
            j = cand.neighbor[c]
            d = pos[j] + C * cand.image[c] - pos[i]
            r = norm(d)
            r <= rmax && push!(found, (r, j, d))
        end
        sort!(found; lt=nearer, alg=QuickSort)
        for (k, spec) in enumerate(specs)
            kept = 0
            fill!(filled, 0)
            nearest = spec.mixed_types ? nslots(spec) : spec.per_type ? length(found) : spec.nearest
            for (r, j, d) in found
                r > spec.rcut && break
                kept == nearest && break
                kept += 1
                if spec.mixed_types
                    slot = before[k] + kept
                else
                    t = order.types[order.iperm[j]]
                    filled[t] < spec.sel[t] || continue
                    filled[t] += 1
                    slot = sections[k][t] + filled[t]
                end
                D[1, slot, s], D[2, slot, s], D[3, slot, s] = d
                index[slot, s] = order.iperm[j]
                mask[slot, s] = 1
            end
        end
    end
    return nothing
end

"""
    exclude_pairs!(nb, order, excluded) -> nb

Empty the slots of neighbors whose pair of types is excluded (`excluded[ti, tj]`), as
deepmd-kit does for a model's `pair_exclude_types`: after the slots are filled, so the
other neighbors keep theirs.
"""
function exclude_pairs!(nb::PaddedNeighbors, order::AtomOrder, excluded::AbstractMatrix{Bool})
    any(excluded) || return nb
    for s in axes(nb.index, 2), k in axes(nb.index, 1)
        (iszero(nb.mask[k, s]) || !excluded[order.types[s], order.types[nb.index[k, s]]]) && continue
        nb.mask[k, s] = 0
        nb.index[k, s] = s
        nb.D[:, k, s] .= 0
    end
    return nb
end

"""
    check_distances(nb, order) -> nb

Throw for a real neighbor at zero distance: atoms at the same position, directly or through
a periodic image. Inverse distances are undefined there, and the energy, forces and virial
would all be NaN. Excluded pairs are padding by now and may coincide.
"""
function check_distances(nb::PaddedNeighbors, order::AtomOrder)
    D = nb.D
    @inbounds for s in axes(D, 3), k in axes(D, 2)
        iszero(nb.mask[k, s]) && continue
        # The squared distance as the model computes it, which underflows before D does.
        D[1, k, s]^2 + D[2, k, s]^2 + D[3, k, s]^2 > 0 && continue
        i, j = order.perm[s], order.perm[nb.index[k, s]]
        throw(ArgumentError("atoms $i and $j coincide (at zero distance, counting periodic images)"))
    end
    return nb
end
