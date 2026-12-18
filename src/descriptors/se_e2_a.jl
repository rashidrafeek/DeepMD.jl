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
function ChainRulesCore.rrule(::typeof(se_a_forward), d::DescrptSeA, D::AbstractArray{T, 3}, ctx, eps,
                              davg, dstd) where {T <: RuleFloat}
    nnei, nat = size(D, 2), size(D, 3)
    axis = d.axis_neuron
    ng = out_dims(first(d.embeddings))
    Rn = normalized_env(d, D, ctx, davg, dstd)
    Tm = scratch_zeros(D, T, ng, 4, nat)
    saved = map(embedding_blocks(d, ctx)) do (net, slots, atoms)
        Tb, back = contract_pullback(d.embeddings[net], scratch_index(Rn, :, slots, atoms), eps[net],
                                     view(ctx.mask, slots, atoms))
        view(Tm, :, :, atoms) .+= Tb
        (; net, slots, atoms, back)
    end
    Tm ./= d.original_nnei
    T1 = scratch_index(Tm, 1:axis, :, :)
    desc = reshape(bmm(T1, batched_transpose(Tm)), axis * ng, nat)

    function se_a_pullback(Δ)
        Δout = reshape(ChainRulesCore.unthunk(Δ), axis, ng, nat)
        # desc = T1 Tᵀ: ΔT = Δoutᵀ T1, plus Δout T on the first axis rows.
        ΔT = bmm(batched_transpose(Δout), T1)
        view(ΔT, 1:axis, :, :) .+= bmm(Δout, Tm)
        ΔT ./= d.original_nnei
        ΔRn = scratch_zeros(D, T, 4, nnei, nat)
        Δeps = Any[ChainRulesCore.ZeroTangent() for _ in eps]   # nets of absent types stay zero
        for (; net, slots, atoms, back) in saved
            ΔRb, Δeps[net] = back(scratch_index(ΔT, :, :, atoms))
            view(ΔRn, :, slots, atoms) .+= ΔRb
        end
        ΔD = normalized_env_pullback(d, ΔRn, D, ctx, dstd)
        Δeps_all = ChainRulesCore.@thunk [ChainRulesCore.unthunk(Δeps[k]) for k in eachindex(Δeps)]
        no = ChainRulesCore.NoTangent()
        return no, no, ΔD, no, Δeps_all, no, no
    end
    return desc, se_a_pullback
end

"""
    contract_pullback(net, R, ps, mask) -> (T, pullback)

One block's `T = Σⱼ g(R[1, j]) ⊗ R[:, j]` (ng × 4 × natoms) for `R` (4 × nslot × natoms),
and a pullback `ΔT -> (ΔR, Δps)`. This method evaluates the network through its layers'
pullbacks and contracts with batched products; tabulated networks fuse the two. `ΔR` is
needed only where `mask` is nonzero, since padding does not depend on the positions, but
the parameters' gradient takes every slot.
"""
function contract_pullback(net, R::AbstractArray{T, 3}, ps, mask) where {T}
    ng = out_dims(net)
    g, back = net_with_pullback(net, reshape(scratch_index(R, 1:1, :, :), 1, :), ps)
    g3 = reshape(g, ng, size(R, 2), size(R, 3))
    function contract_back(ΔT)
        # T = Σ g Rᵀ: Δg = ΔT R and ΔR = ΔTᵀ g, plus the embedding input's gradient.
        Δs, Δps = back(reshape(bmm(ΔT, R), ng, :))
        ΔR = bmm(batched_transpose(ΔT), g3)
        view(ΔR, 1, :, :) .+= reshape(Δs, size(ΔR, 2), size(ΔR, 3))
        return ΔR, Δps
    end
    return bmm(g3, batched_transpose(R)), contract_back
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
