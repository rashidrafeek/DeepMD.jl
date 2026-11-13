# se_e2_r: the two-body embedding descriptor with radial information only, matching
# deepmd-kit's se_e2_r (deepmd/dpmodel/descriptor/se_r.py).

"""
    DescrptSeR

The se_e2_r descriptor. For each atom, the normalized radial environment matrix `R`
(1 × nnei, with `nnei = sum(sel)`) and the embedding `g` of each slot's value give the
descriptor `Σⱼ g(R[j]) / (5 nnei)`, the mean over the slots divided by 5. Padding slots
count too, with `R` normalized from 0.

With `type_one_side`, neighbor type `t` uses embedding network `t`; otherwise center type
`ti` and neighbor type `tj` use network `ti + (tj - 1) * ntypes` (only deepmd-kit's
TensorFlow backend has such models). `per_type_neighbors` and `excluded` are as for
[`DescrptSeA`](@ref); excluded neighbors' values are zero, which still contribute `g(0)`.

Parameters: `embeddings`, a vector with one entry per network. State: the statistics
`davg` and `dstd` (1 × nnei × ntypes).
"""
struct DescrptSeR{E <: AbstractVector} <: LuxCore.AbstractLuxLayer
    rcut::Float64
    rcut_smth::Float64
    sel::Vector{Int}
    type_one_side::Bool
    protection::Float64
    ntypes::Int
    per_type_neighbors::Bool
    excluded::Matrix{Bool}
    embeddings::E
end

neighbor_specs(d::DescrptSeR) = (NeighborSpec(d.rcut, d.sel, false, d.per_type_neighbors),)
output_dim(d::DescrptSeR) = out_dims(first(d.embeddings))
max_width(d::DescrptSeR) = maximum(max_width, d.embeddings)

LuxCore.initialparameters(rng::AbstractRNG, d::DescrptSeR) =
    (; embeddings=map(net -> LuxCore.initialparameters(rng, net), d.embeddings))
function LuxCore.initialstates(::AbstractRNG, d::DescrptSeR)
    nnei = sum(d.sel)
    return (; davg=zeros(1, nnei, d.ntypes), dstd=ones(1, nnei, d.ntypes))
end

(d::DescrptSeR)((D, ctx), ps, st) = (descriptor_forward(d, D, ctx, ps, st), st)

function descriptor_forward(d::DescrptSeR, D, ctx, ps, st)
    return se_r_forward(d, D, ctx, ps.embeddings, per_atom(st.davg, ctx.types),
                        per_atom(st.dstd, ctx.types))
end

device_pullback(::DescrptSeR) = true

function descriptor_pullback(d::DescrptSeR, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st)
    desc, back = ChainRulesCore.rrule(se_r_forward, d, D, ctx, ps.embeddings,
                                      per_atom(st.davg, ctx.types), per_atom(st.dstd, ctx.types))
    return desc, Δ -> back(Δ)[3]
end

# Σ over one block's slots of g(R): R is 1 × nslot × natoms, the result ng × natoms.
function embed_sum(net, ps, R::AbstractArray{T, 3}) where {T}
    nslot, nat = size(R, 2), size(R, 3)
    g = reshape(first(net(reshape(R, 1, nslot * nat), ps, NamedTuple())), out_dims(net), nslot, nat)
    return dropdims(sum(g; dims=2); dims=2)
end

# Generic array code, differentiable by any backend; davg and dstd are per atom here.
function se_r_forward(d::DescrptSeR, D, ctx, eps, davg, dstd)
    R = normalized_env(d, D, ctx, davg, dstd; radial_only=true)
    blocks = ChainRulesCore.ignore_derivatives(() -> embedding_blocks(d, ctx))
    sums = [embed_sum(d.embeddings[net], eps[net], R[:, slots, atoms]) for (net, slots, atoms) in blocks]
    if d.type_one_side
        out = sum(sums)
    else
        # Blocks of one center type are consecutive, and the center types are in order.
        centers = ChainRulesCore.ignore_derivatives(() -> unique(map(last, blocks)))
        out = reduce(hcat, [sum(sums[k] for k in eachindex(blocks) if last(blocks[k]) == atoms) for atoms in centers])
    end
    return out ./ (5 * sum(d.sel))
end

function ChainRulesCore.rrule(::typeof(se_r_forward), d::DescrptSeR, D::AbstractArray{T, 3}, ctx, eps,
                              davg, dstd) where {T <: CPUFloat}
    nnei, nat = size(D, 2), size(D, 3)
    ng = output_dim(d)
    scale = 5 * sum(d.sel)
    R = normalized_env(d, D, ctx, davg, dstd; radial_only=true)
    out = zeros_like(D, T, ng, nat)
    saved = map(embedding_blocks(d, ctx)) do (net, slots, atoms)
        g, back = net_with_pullback(d.embeddings[net], reshape(R[:, slots, atoms], 1, :), eps[net])
        view(out, :, atoms) .+= dropdims(sum(reshape(g, ng, length(slots), length(atoms)); dims=2); dims=2)
        (; net, slots, atoms, back)
    end
    out ./= scale

    function se_r_pullback(Δ)
        Δout = ChainRulesCore.unthunk(Δ) ./ scale
        ΔR = zeros_like(D, T, 1, nnei, nat)
        Δeps = Any[ChainRulesCore.ZeroTangent() for _ in eps]
        for (; net, slots, atoms, back) in saved
            Δg = repeat(reshape(Δout[:, atoms], ng, 1, length(atoms)), 1, length(slots), 1)
            Δs, Δeps[net] = back(reshape(Δg, ng, :))
            view(ΔR, :, slots, atoms) .+= reshape(Δs, 1, length(slots), length(atoms))
        end
        ΔD = normalized_env_pullback(d, ΔR, D, ctx, dstd)
        Δeps_all = ChainRulesCore.@thunk [ChainRulesCore.unthunk(Δeps[k]) for k in eachindex(Δeps)]
        no = ChainRulesCore.NoTangent()
        return no, no, ΔD, no, Δeps_all, no, no
    end
    return out, se_r_pullback
end

# `tensorflow`: the model comes from a TensorFlow graph, so neighbors are selected as there.
function build_se_e2_r(data::AbstractDict, ntypes::Integer, ::Type{T}; tensorflow::Bool=false) where {T}
    get(data, "spin", nothing) === nothing || throw(ArgumentError("spin models are not supported"))
    get(get(data, "env_mat", Dict()), "use_exp_switch", false) &&
        throw(ArgumentError("the exponential switch function is not supported yet"))
    nets, ps = build_collection(tabulated_collection(data["embeddings"], get(data, "compress", nothing)), T)
    # deepmd-kit's PyTorch backend writes type_one_side = true whatever it was trained with,
    # since it only implements that; the networks show which it is.
    one_side = data["embeddings"]["ndim"] == 1
    expected = one_side ? ntypes : ntypes^2
    length(nets) == expected ||
        throw(ArgumentError("expected $expected embedding networks, found $(length(nets))"))
    sel = Vector{Int}(data["sel"])
    d = DescrptSeR(Float64(data["rcut"]), Float64(data["rcut_smth"]), sel, one_side,
                   Float64(data["env_protection"]), Int(ntypes), tensorflow,
                   exclusion_matrix(data["exclude_types"], ntypes), nets)
    vars = data["@variables"]
    st = (; davg=Array{T, 3}(vars["davg"]), dstd=Array{T, 3}(vars["dstd"]))
    size(st.davg) == (1, sum(sel), ntypes) ||
        throw(ArgumentError("unexpected davg shape $(size(st.davg))"))
    return d, (; embeddings=ps), st
end
