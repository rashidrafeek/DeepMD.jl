# se_e2_a: the two-body embedding descriptor with full (radial and angular) information,
# matching deepmd-kit's se_e2_a (deepmd/dpmodel/descriptor/se_e2_a.py).

"""
    DescrptSeA

The se_e2_a descriptor. For each atom, the normalized environment matrix `R`
(4 × nnei, with `nnei = sum(sel)`) and the embedding `G` of its first row (ng × nnei) give
`T = G Rᵀ / original_nnei` (ng × 4) and the descriptor `T[1:axis_neuron, :] Tᵀ`,
flattened with `axis_neuron` varying fastest, the layout deepmd-kit uses.
`original_nnei` is `nnei`, except in TensorFlow models whose `sel` was changed after
training: deepmd-kit then still divides by the original `sum(sel)`.

With `type_one_side`, neighbor type `t` uses embedding network `t`; otherwise center type
`ti` and neighbor type `tj` use network `ti + (tj - 1) * ntypes`. With
`per_type_neighbors`, neighbors are selected as in deepmd-kit's TensorFlow backend (see
[`NeighborSpec`](@ref)). Neighbors whose pair of types is `excluded` (deepmd-kit's
`exclude_types`) get zero rows in the normalized environment matrix.

Parameters: `embeddings`, a vector with one entry per network. State: the statistics
`davg` and `dstd` (4 × nnei × ntypes).
"""
struct DescrptSeA{E <: AbstractVector} <: LuxCore.AbstractLuxLayer
    rcut::Float64
    rcut_smth::Float64
    sel::Vector{Int}
    original_nnei::Int
    axis_neuron::Int
    type_one_side::Bool
    protection::Float64
    ntypes::Int
    per_type_neighbors::Bool
    excluded::Matrix{Bool}
    embeddings::E
end

neighbor_specs(d::DescrptSeA) = (NeighborSpec(d.rcut, d.sel, false, d.per_type_neighbors),)
output_dim(d::DescrptSeA) = out_dims(first(d.embeddings)) * d.axis_neuron
max_width(d::DescrptSeA) = maximum(max_width, d.embeddings)

# Slot range of neighbor type t.
section(sel::AbstractVector, t::Integer) = (sum(sel[1:(t - 1)]) + 1):sum(sel[1:t])
section(d, t::Integer) = section(d.sel, t)

LuxCore.initialparameters(rng::AbstractRNG, d::DescrptSeA) =
    (; embeddings=map(net -> LuxCore.initialparameters(rng, net), d.embeddings))
function LuxCore.initialstates(::AbstractRNG, d::DescrptSeA)
    nnei = sum(d.sel)
    return (; davg=zeros(4, nnei, d.ntypes), dstd=ones(4, nnei, d.ntypes))
end

# The embedding-network applications of a two-body descriptor (se_e2_a, se_e2_r):
# (network, neighbor slots, atoms). With type_one_side, network t covers the type-t slots
# of all atoms; otherwise network (ti, tj) covers the type-tj slots of the center type-ti
# atoms, which are contiguous because atoms are sorted by type.
function embedding_blocks(d, ctx)
    d.type_one_side && return [(tj, section(d, tj), 1:size(ctx.mask, 2)) for tj in 1:d.ntypes]
    return [(ti + (tj - 1) * d.ntypes, section(d, tj), ctx.ranges[ti])
            for ti in 1:d.ntypes if !isempty(ctx.ranges[ti]) for tj in 1:d.ntypes]
end

# Σ over neighbors of G ⊗ R for one block: R is 4 × nslot × natoms, the result ng × 4 × natoms.
# A type with sel 0 has no slots, so ng is not inferred from the network's empty output.
function embed_contract(net, ps, R::AbstractArray{T, 3}) where {T}
    nslot, nat = size(R, 2), size(R, 3)
    s = reshape(R[1:1, :, :], 1, nslot * nat)
    g = reshape(first(net(s, ps, NamedTuple())), out_dims(net), nslot, nat)
    return batched_mul(g, batched_transpose(R))
end

(d::DescrptSeA)((D, ctx), ps, st) = (descriptor_forward(d, D, ctx, ps, st), st)

function descriptor_forward(d::DescrptSeA, D, ctx, ps, st)
    return se_a_forward(d, D, ctx, ps.embeddings, per_atom(st.davg, ctx.types),
                        per_atom(st.dstd, ctx.types))
end

device_pullback(::DescrptSeA) = true

function descriptor_pullback(d::DescrptSeA, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st)
    desc, back = ChainRulesCore.rrule(se_a_forward, d, D, ctx, ps.embeddings,
                                      per_atom(st.davg, ctx.types), per_atom(st.dstd, ctx.types))
    return desc, Δ -> back(Δ)[3]
end

"""
    normalized_env(d, D, ctx, davg, dstd; radial_only=false)

A descriptor's environment matrix normalized by `davg` and `dstd` (per atom), with zero
rows for the neighbors whose pair of types `d.excluded` lists, or for TensorFlow models
(`d.per_type_neighbors`) the whole sections of those neighbor types.
"""
function normalized_env(d, D, ctx, davg, dstd; radial_only::Bool=false)
    R = (env_matrix(D, ctx.mask, d.rcut_smth, d.rcut; protection=d.protection, radial_only) .- davg) ./ dstd
    any(d.excluded) || return R
    return R .* exclusion_keep(d, ctx, eltype(R))
end

exclusion_keep(d, ctx, ::Type{T}) where {T} =
    d.per_type_neighbors ? section_keep(d.excluded, d.sel, ctx, T) : pair_keep(d.excluded, ctx, T)

# The gradient with respect to D of sum(ΔRn .* normalized_env(d, D, ...)).
function normalized_env_pullback(d, ΔRn::AbstractArray{T, 3}, D::AbstractArray{T, 3}, ctx, dstd) where {T}
    ΔR = any(d.excluded) ? ΔRn .* exclusion_keep(d, ctx, T) ./ dstd : ΔRn ./ dstd
    return env_matrix_pullback(ΔR, D, ctx.mask, d.rcut_smth, d.rcut; protection=d.protection)
end

# Generic array code, differentiable by any backend; davg and dstd are per atom here.
function se_a_forward(d::DescrptSeA, D, ctx, eps, davg, dstd)
    R = normalized_env(d, D, ctx, davg, dstd)
    if d.type_one_side
        gr = embed_contract(d.embeddings[1], eps[1], R[:, section(d, 1), :])
        for tj in 2:d.ntypes
            gr = gr .+ embed_contract(d.embeddings[tj], eps[tj], R[:, section(d, tj), :])
        end
    else
        blocks = map(filter(ti -> !isempty(ctx.ranges[ti]), 1:d.ntypes)) do ti
            Rb = R[:, :, ctx.ranges[ti]]
            net(tj) = ti + (tj - 1) * d.ntypes
            gb = embed_contract(d.embeddings[net(1)], eps[net(1)], Rb[:, section(d, 1), :])
            for tj in 2:d.ntypes
                gb = gb .+ embed_contract(d.embeddings[net(tj)], eps[net(tj)], Rb[:, section(d, tj), :])
            end
            gb
        end
        gr = reduce((a, b) -> cat(a, b; dims=3), blocks)
    end
    gr = gr ./ d.original_nnei
    out = batched_mul(gr[1:d.axis_neuron, :, :], batched_transpose(gr))   # axis × ng × natoms
    return reshape(out, :, size(out, 3))
end

# Hand-written derivative for CPU and device arrays: the environment matrix derivative in closed
# form, the contractions as batched products, and the networks through their layers'
# rrules (see `contract_pullback`; tabulated networks are fused with the contraction).
# Zygote's generic version spends most of its time on this glue.
function se_a_with_pullback(d::DescrptSeA, D::AbstractArray{T, 3}, ctx, eps, davg, dstd;
                            need_input::Bool=true) where {T <: RuleFloat}
    nnei, nat = size(D, 2), size(D, 3)
    axis = d.axis_neuron
    ng = out_dims(first(d.embeddings))
    Rn = normalized_env(d, D, ctx, davg, dstd)
    Tm = scratch_zeros(D, T, ng, 4, nat)
    saved = map(embedding_blocks(d, ctx)) do (net, slots, atoms)
        Tb, back = contract_pullback(d.embeddings[net], scratch_index(Rn, :, slots, atoms), eps[net],
                                     view(ctx.mask, slots, atoms); need_input)
        view(Tm, :, :, atoms) .+= Tb
        (; net, slots, atoms, back)
    end
    Tm ./= d.original_nnei
    T1 = scratch_index(Tm, 1:axis, :, :)
    desc = reshape(bmm(T1, batched_transpose(Tm)), axis * ng, nat)

    function se_a_pullback(Δ)
        if !need_input && all(net -> net isa TabulatedNet, d.embeddings)
            return ChainRulesCore.NoTangent(), ChainRulesCore.@thunk([ChainRulesCore.NoTangent() for _ in eps])
        end
        Δout = reshape(ChainRulesCore.unthunk(Δ), axis, ng, nat)
        # desc = T1 Tᵀ: ΔT = Δoutᵀ T1, plus Δout T on the first axis rows.
        ΔT = bmm(batched_transpose(Δout), T1)
        view(ΔT, 1:axis, :, :) .+= bmm(Δout, Tm)
        ΔT ./= d.original_nnei
        ΔRn = need_input ? scratch_zeros(D, T, 4, nnei, nat) : nothing
        Δeps = Any[ChainRulesCore.ZeroTangent() for _ in eps]   # nets of absent types stay zero
        for (; net, slots, atoms, back) in saved
            ΔRb, Δeps[net] = back(scratch_index(ΔT, :, :, atoms))
            need_input && (view(ΔRn, :, slots, atoms) .+= ΔRb)
        end
        ΔD = need_input ? normalized_env_pullback(d, ΔRn, D, ctx, dstd) : ChainRulesCore.NoTangent()
        Δeps_all = ChainRulesCore.@thunk [ChainRulesCore.unthunk(Δeps[k]) for k in eachindex(Δeps)]
        return ΔD, Δeps_all
    end
    return desc, se_a_pullback
end

function ChainRulesCore.rrule(::typeof(se_a_forward), d::DescrptSeA, D::AbstractArray{T, 3}, ctx, eps,
                              davg, dstd) where {T <: RuleFloat}
    desc, back = se_a_with_pullback(d, D, ctx, eps, davg, dstd; need_input=true)
    function se_a_rrule_pullback(Δ)
        ΔD, Δeps_all = back(Δ)
        no = ChainRulesCore.NoTangent()
        return no, no, ΔD, no, Δeps_all, no, no
    end
    return desc, se_a_rrule_pullback
end

"""
    contract_pullback(net, R, ps, mask; need_input=true) -> (T, pullback)

One block's `T = Σⱼ g(R[1, j]) ⊗ R[:, j]` (ng × 4 × natoms) for `R` (4 × nslot × natoms),
and a pullback `ΔT -> (ΔR, Δps)`. This method evaluates the network through its layers'
pullbacks and contracts with batched products; tabulated networks fuse the two. `ΔR` is
needed only where `mask` is nonzero, since padding does not depend on the positions, but
the parameters' gradient takes every slot. With `need_input = false`, `ΔR` and the
embedding's input gradient are skipped.
"""
function contract_pullback(net, R::AbstractArray{T, 3}, ps, mask; need_input::Bool=true) where {T}
    ng, nslot, nat = out_dims(net), size(R, 2), size(R, 3)
    s = reshape(scratch_index(R, 1:1, :, :), 1, :)
    rows = shared_padding(s, mask)
    if rows === nothing
        g, back = net_with_pullback(net, s, ps; need_input)
        g3 = reshape(g, ng, nslot, nat)
    else
        gc, back_rows = net_with_pullback(net, rows.input, ps; need_input)
        g3 = expand_rows(gc, rows, nslot, nat)
        back = Δg -> begin
            Δsc, Δps = back_rows(collapse_rows(Δg, rows))
            return need_input ? spread_rows(Δsc, rows, mask) : ChainRulesCore.NoTangent(), Δps
        end
    end
    Tb = bmm(g3, batched_transpose(R))
    g3_saved = need_input ? g3 : nothing
    function contract_back(ΔT)
        if !need_input
            net isa TabulatedNet && return ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent()
            _, Δps = back(reshape(bmm(ΔT, R), ng, :))
            return ChainRulesCore.NoTangent(), Δps
        end
        # T = Σ g Rᵀ: Δg = ΔT R and ΔR = ΔTᵀ g, plus the embedding input's gradient.
        Δs, Δps = back(reshape(bmm(ΔT, R), ng, :))
        ΔR = bmm(batched_transpose(ΔT), g3_saved)
        view(ΔR, 1, :, :) .+= reshape(Δs, nslot, nat)
        return ΔR, Δps
    end
    return Tb, contract_back
end

# Padded slots (mask 0) have an environment matrix row that does not depend on the
# positions: with deepmd-kit's statistics every padded slot of a center type gets the same
# embedding input. The network then runs on the real slots and one slot per distinct padded
# input, about a third fewer rows on typical systems; the padded slots copy that slot's
# output, and the gradients of its copies are summed. Their input gradients are left zero,
# which the environment matrix's pullback ignores. `nothing` when nothing would be saved,
# for device arrays, or when the padded inputs are too varied to group.
const MAX_PADDING_INPUTS = 16

shared_padding(s, mask) = nothing
function shared_padding(s::Matrix{T}, mask::AbstractMatrix) where {T}
    nslot, nat = size(mask)
    n = nslot * nat
    npad = count(iszero, mask)
    npad > MAX_PADDING_INPUTS || return nothing
    nreal = n - npad
    col = buffer(Int, n)   # slot -> network row
    src = buffer(Int, n)   # network row -> a slot it takes its input from
    inputs = T[]
    c = 0
    @inbounds for i in 1:nat, k in 1:nslot
        j = k + (i - 1) * nslot
        if !iszero(mask[k, i])
            c += 1
            col[j] = c
            src[c] = j
        else
            x = s[j]
            g = findfirst(y -> same_input(x, y), inputs)
            if g === nothing
                length(inputs) == MAX_PADDING_INPUTS && return nothing
                push!(inputs, x)
                g = length(inputs)
                src[nreal + g] = j
            end
            col[j] = nreal + g
        end
    end
    nc = nreal + length(inputs)
    input = buffer(T, 1, nc)
    @inbounds for r in 1:nc
        input[r] = s[src[r]]
    end
    return (; col, nreal, nc, input)
end
ChainRulesCore.@non_differentiable shared_padding(::Any...)

# Inputs that give the network the same output and derivatives: equal values, and for dual
# numbers equal partials (ForwardDiff compares values only). Zeros of either sign are
# equal, as padding's partials may be either.
same_input(x, y) = x == y
same_input(x::ForwardDiff.Dual, y::ForwardDiff.Dual) =
    ForwardDiff.value(x) == ForwardDiff.value(y) &&
    ForwardDiff.partials(x).values == ForwardDiff.partials(y).values

# The network output of every slot (ng × nslot × nat) from its rows' output (ng × nc).
function expand_rows(gc::Matrix{T}, rows, nslot, nat) where {T}
    ng = size(gc, 1)
    g3 = buffer(T, ng, nslot, nat)
    g = reshape(g3, ng, :)
    @inbounds for j in axes(g, 2)
        c = rows.col[j]
        @simd for a in 1:ng
            g[a, j] = gc[a, c]
        end
    end
    return g3
end

# The gradient of the network rows (ng × nc) from that of every slot (ng × nslot*nat):
# real slots copy theirs, the slots sharing a padded row add theirs to it.
function collapse_rows(Δg::AbstractMatrix{T}, rows) where {T}
    ng = size(Δg, 1)
    Δgc = buffer(T, ng, rows.nc)
    fill!(view(Δgc, :, (rows.nreal + 1):rows.nc), zero(T))
    @inbounds for j in axes(Δg, 2)
        c = rows.col[j]
        if c <= rows.nreal
            @simd for a in 1:ng
                Δgc[a, c] = Δg[a, j]
            end
        else
            @simd for a in 1:ng
                Δgc[a, c] += Δg[a, j]
            end
        end
    end
    return Δgc
end

# The embedding input's gradient of every slot (1 × nslot*nat), zero for padding.
function spread_rows(Δsc::AbstractMatrix{T}, rows, mask) where {T}
    nslot, nat = size(mask)
    Δs = buffer(T, 1, nslot * nat)
    @inbounds for j in eachindex(Δs)
        c = rows.col[j]
        Δs[j] = c <= rows.nreal ? Δsc[c] : zero(T)
    end
    return Δs
end

# The neighbor count that T is divided by. read_pb records `original_sel` for TensorFlow
# models whose sel was changed after training; other models have no such key.
original_nnei(data::AbstractDict, sel) = sum(something(get(data, "original_sel", nothing), sel))

# `tensorflow`: the model comes from a TensorFlow graph, so neighbors are selected as there.
function build_se_e2_a(data::AbstractDict, ntypes::Integer, ::Type{T}; tensorflow::Bool=false) where {T}
    data["spin"] === nothing || throw(ArgumentError("spin models are not supported"))
    get(data["env_mat"], "use_exp_switch", false) &&
        throw(ArgumentError("the exponential switch function is not supported yet"))
    nets, ps = build_collection(tabulated_collection(data["embeddings"], get(data, "compress", nothing)), T)
    expected = data["type_one_side"] ? ntypes : ntypes^2
    length(nets) == expected ||
        throw(ArgumentError("expected $expected embedding networks, found $(length(nets))"))
    sel = Vector{Int}(data["sel"])
    d = DescrptSeA(Float64(data["rcut"]), Float64(data["rcut_smth"]), sel, original_nnei(data, sel),
                   Int(data["axis_neuron"]), Bool(data["type_one_side"]),
                   Float64(data["env_protection"]), Int(ntypes), tensorflow,
                   exclusion_matrix(data["exclude_types"], ntypes), nets)
    vars = data["@variables"]
    st = (; davg=Array{T, 3}(vars["davg"]), dstd=Array{T, 3}(vars["dstd"]))
    size(st.davg) == (4, sum(d.sel), ntypes) ||
        throw(ArgumentError("unexpected davg shape $(size(st.davg))"))
    return d, (; embeddings=ps), st
end
