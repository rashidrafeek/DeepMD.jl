# se_e3 (also called se_t or se_at): the three-body embedding descriptor, matching
# deepmd-kit's se_e3 (deepmd/dpmodel/descriptor/se_t.py).

"""
    DescrptSeT

The se_e3 descriptor. With `R` the normalized environment matrix (4 × nnei) and `r[j]`
the last three components of its row `j`, each pair of neighbor slots `(j, k)` has the
angular value `θ = r[j] ⋅ r[k]`. For neighbor types `ti ≤ tj`, network `(ti, tj)` embeds
the values of the pairs with `j` in section `ti` and `k` in section `tj`, and the
descriptor is

    Σ over type pairs of Σⱼₖ θⱼₖ g(θⱼₖ) / (sel[ti] sel[tj]),

with padding slots included (normalized from zero rows). `per_type_neighbors` and
`excluded` are as for [`DescrptSeA`](@ref).

Parameters: `embeddings`, one entry per pair in `pairs`. State: the statistics `davg` and
`dstd` (4 × nnei × ntypes).
"""
struct DescrptSeT{E <: AbstractVector} <: LuxCore.AbstractLuxLayer
    rcut::Float64
    rcut_smth::Float64
    sel::Vector{Int}
    protection::Float64
    ntypes::Int
    per_type_neighbors::Bool
    excluded::Matrix{Bool}
    pairs::Vector{Tuple{Int, Int}}
    embeddings::E
end

neighbor_specs(d::DescrptSeT) = (NeighborSpec(d.rcut, d.sel, false, d.per_type_neighbors),)
output_dim(d::DescrptSeT) = out_dims(first(d.embeddings))
max_width(d::DescrptSeT) = maximum(max_width, d.embeddings)
# The networks see every pair of slots, not every slot.
values_per_atom(d::DescrptSeT) = sum(d.sel[ti] * d.sel[tj] for (ti, tj) in d.pairs) * max_width(d)

LuxCore.initialparameters(rng::AbstractRNG, d::DescrptSeT) =
    (; embeddings=map(net -> LuxCore.initialparameters(rng, net), d.embeddings))
function LuxCore.initialstates(::AbstractRNG, d::DescrptSeT)
    nnei = sum(d.sel)
    return (; davg=zeros(4, nnei, d.ntypes), dstd=ones(4, nnei, d.ntypes))
end

(d::DescrptSeT)((D, ctx), ps, st) = (descriptor_forward(d, D, ctx, ps, st), st)

function descriptor_forward(d::DescrptSeT, D, ctx, ps, st)
    return se_t_forward(d, D, ctx, ps.embeddings, per_atom(st.davg, ctx.types),
                        per_atom(st.dstd, ctx.types))
end

device_pullback(::DescrptSeT) = true

function descriptor_pullback(d::DescrptSeT, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st)
    desc, back = ChainRulesCore.rrule(se_t_forward, d, D, ctx, ps.embeddings,
                                      per_atom(st.davg, ctx.types), per_atom(st.dstd, ctx.types))
    return desc, Δ -> back(Δ)[3]
end

# The angular values θ (sel[ti] × sel[tj] × natoms) of one pair of sections.
angles(R, a, b) = batched_mul(batched_transpose(R[2:4, a, :]), R[2:4, b, :])

# Generic array code, differentiable by any backend; davg and dstd are per atom here.
function se_t_forward(d::DescrptSeT, D, ctx, eps, davg, dstd)
    R = normalized_env(d, D, ctx, davg, dstd)
    nat = size(R, 3)
    ng = output_dim(d)
    terms = map(enumerate(d.pairs)) do (p, (ti, tj))
        θ = reshape(angles(R, section(d, ti), section(d, tj)), :, 1, nat)
        g = reshape(first(d.embeddings[p](reshape(θ, 1, :), eps[p], NamedTuple())), ng, :, nat)
        reshape(batched_mul(g, θ), ng, nat) ./ size(θ, 1)
    end
    return sum(terms)
end

function ChainRulesCore.rrule(::typeof(se_t_forward), d::DescrptSeT, D::AbstractArray{T, 3}, ctx, eps,
                              davg, dstd) where {T <: CPUFloat}
    nnei, nat = size(D, 2), size(D, 3)
    ng = output_dim(d)
    R = normalized_env(d, D, ctx, davg, dstd)
    out = zeros_like(D, T, ng, nat)
    saved = map(enumerate(d.pairs)) do (p, (ti, tj))
        a, b = section(d, ti), section(d, tj)
        θ = reshape(angles(R, a, b), :, 1, nat)
        g, back = net_with_pullback(d.embeddings[p], reshape(θ, 1, :), eps[p])
        g = reshape(g, ng, :, nat)
        out .+= reshape(batched_mul(g, θ), ng, nat) ./ size(θ, 1)
        (; p, a, b, θ, g, back)
    end

    function se_t_pullback(Δ)
        Δout = ChainRulesCore.unthunk(Δ)
        ΔR = zeros_like(D, T, 4, nnei, nat)
        Δeps = Any[ChainRulesCore.ZeroTangent() for _ in eps]
        for (; p, a, b, θ, g, back) in saved
            npair = size(θ, 1)
            Δo = reshape(Δout ./ npair, ng, 1, nat)
            # Σ θ g: Δg = Δo θᵀ, and Δθ = Δoᵀ g plus the network input's gradient.
            Δs, Δeps[p] = back(reshape(batched_mul(Δo, batched_transpose(θ)), ng, :))
            Δθ = reshape(batched_mul(batched_transpose(Δo), g), length(a), length(b), nat) .+
                 reshape(Δs, length(a), length(b), nat)
            # θ = rₐᵀ r_b: Δrₐ = r_b Δθᵀ and Δr_b = rₐ Δθ.
            view(ΔR, 2:4, a, :) .+= batched_mul(R[2:4, b, :], batched_transpose(Δθ))
            view(ΔR, 2:4, b, :) .+= batched_mul(R[2:4, a, :], Δθ)
        end
        ΔD = normalized_env_pullback(d, ΔR, D, ctx, dstd)
        Δeps_all = ChainRulesCore.@thunk [ChainRulesCore.unthunk(Δeps[k]) for k in eachindex(Δeps)]
        no = ChainRulesCore.NoTangent()
        return no, no, ΔD, no, Δeps_all, no, no
    end
    return out, se_t_pullback
end

# Networks (ti, tj) with ti ≤ tj, both types having slots. deepmd-kit's collection also
# holds (unused) networks for ti > tj.
function build_se_e3(data::AbstractDict, ntypes::Integer, ::Type{T}; tensorflow::Bool=false) where {T}
    get(data, "spin", nothing) === nothing || throw(ArgumentError("spin models are not supported"))
    get(get(data, "env_mat", Dict()), "use_exp_switch", false) &&
        throw(ArgumentError("the exponential switch function is not supported yet"))
    # TensorFlow's compressed se_e3 is supported (read_pb puts the tables in the collection).
    get(data, "compress", nothing) === nothing ||
        throw(ArgumentError("compressed se_e3 models in .dp files are not supported yet"))
    collection = data["embeddings"]
    (collection["ndim"] == 2 && length(collection["networks"]) == ntypes^2) ||
        throw(ArgumentError("expected $(ntypes^2) embedding networks indexed by two types"))
    sel = Vector{Int}(data["sel"])
    pairs = [(ti, tj) for tj in 1:ntypes for ti in 1:tj if sel[ti] > 0 && sel[tj] > 0]
    isempty(pairs) && throw(ArgumentError("se_e3 needs at least one type with neighbor slots"))
    built = map(pairs) do (ti, tj)
        net = collection["networks"][ti + (tj - 1) * ntypes]
        net === nothing && throw(ArgumentError("se_e3 lacks the embedding network of types ($(ti - 1), $(tj - 1))"))
        build_net(net, T)
    end
    d = DescrptSeT(Float64(data["rcut"]), Float64(data["rcut_smth"]), sel,
                   Float64(data["env_protection"]), Int(ntypes), tensorflow,
                   exclusion_matrix(data["exclude_types"], ntypes), pairs, map(first, built))
    vars = data["@variables"]
    st = (; davg=Array{T, 3}(vars["davg"]), dstd=Array{T, 3}(vars["dstd"]))
    size(st.davg) == (4, sum(sel), ntypes) ||
        throw(ArgumentError("unexpected davg shape $(size(st.davg))"))
    return d, (; embeddings=map(last, built)), st
end
