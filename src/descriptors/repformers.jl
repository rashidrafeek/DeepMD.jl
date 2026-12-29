# DPA-2's repformer block: layers that update atom features (g1), pair features (g2) and
# equivariant pair features (h2) from each other, passing g1 between neighboring atoms,
# matching deepmd-kit's DescrptBlockRepformers (deepmd/dpmodel/descriptor/repformers.py).
#
# Arrays have features first: g1 is ng1 × natoms, g2 ng2 × nnei × natoms, h2
# 3 × nnei × natoms; the mask and switch weights are nnei × natoms, and `index` gives the
# atom in each neighbor slot.

"""
    RepformerLayer

One repformer layer. With `gg1` the neighbors' atom features, it updates

- g1 from: a self MLP (with `g1_out_mlp`); the convolution `Σⱼ g2 ⊙ gg1` (`g1_conv`,
  with `g1_out_conv`); the MLP `linear1` of the concatenation of g1 itself (without
  `g1_out_mlp`), the convolution (without `g1_out_conv`) and the symmetrized products
  `(h g)ᵀ (h g)` of g2 (`g1_grrg`) and of gg1 (`g1_drrd`) with h2; and a local attention
  over the neighbors (`g1_attn`);
- g2 from `linear2`, `g1 ⊙ gg1` (`g2_g1g1`) and a gated self-attention among the neighbors
  (`g2_attn`), unless it is the last layer (`update_chnnl_2` false);
- h2 from the same attention weights (`h2_update`).

Each representation then combines its updates by `update_style`: `:res_avg`
(`Σ u / √n`), `:res_incr` (`u₀ + Σ uₖ / √(n - 1)`) or `:res_residual` (`u₀ + Σ rₖ ⊙ uₖ`,
with the residual vectors `rₖ` among the parameters). `layers` holds the dense layers,
`nothing` where unused; those deepmd-kit follows by the activation carry it.
"""
struct RepformerLayer{F, NT <: NamedTuple}
    axis_neuron::Int
    update_chnnl_2::Bool
    g1_conv::Bool
    g1_drrd::Bool
    g1_grrg::Bool
    g1_attn::Bool
    g2_g1g1::Bool
    g2_attn::Bool
    h2_update::Bool
    attn1_hidden::Int
    attn1_nhead::Int
    attn2_hidden::Int
    attn2_nhead::Int
    attn2_gate::Bool
    attn1_shift::Float64
    attn2_shift::Float64
    activation::F
    update_style::Symbol
    smooth::Bool
    sqrt_nnei::Bool
    g1_out_conv::Bool
    g1_out_mlp::Bool
    ln_eps::Float64
    layers::NT
end

"""
    DescrptBlockRepformers

The repformer block: g2 and h2 start from the normalized environment matrix (its first
row and the rest), or with `direct_dist` from the distances and displacements over
`rcut`; g2 goes through `g2_embd`, the atom features through the activation, and then
every layer updates them. The output is the last layer's g1.

Neighbors whose pair of types is `excluded` count as empty slots, rows of the
environment matrix included.

Parameters: `g2_embd` and `layers`. State: `davg` and `dstd`. The layers are vectors, not
tuples, so that the compiled code does not depend on the number of layers.
"""
struct DescrptBlockRepformers{F, E <: DPLayer, L <: AbstractVector}
    rcut::Float64
    rcut_smth::Float64
    nnei::Int
    protection::Float64
    direct_dist::Bool
    excluded::Matrix{Bool}
    activation::F
    g2_embd::E
    layers::L
end

# A dense layer on the first axis of an array of any rank.
dense(l::DPLayer, x::AbstractArray, p) = reshape(layer_forward(l, reshape(x, size(x, 1), :), p), :, Base.tail(size(x))...)

# The neighbors' atom features, ng × nnei × natoms.
neighbor_features(g, index) = reshape(g[:, vec(index)], size(g, 1), size(index)...)

# deepmd-kit's update styles; residuals pair with the updates by position.
function list_update(style::Symbol, updates::Tuple, residuals)
    u = first(updates)
    rest = Base.tail(updates)
    if style === :res_avg
        for x in rest
            u = u .+ x
        end
        return u ./ sqrt(eltype(u)(length(updates)))
    elseif style === :res_incr
        isempty(rest) && return u
        scale = 1 / sqrt(eltype(u)(length(rest)))
        for x in rest
            u = u .+ scale .* x
        end
        return u
    end
    for (r, x) in zip(residuals, rest)
        u = u .+ r .* x
    end
    return u
end

"""
    symmetrization(g, h, weights, scale, axis_neuron)

deepmd-kit's symmetrization operator: `hg = h (g ⊙ weights)ᵀ scale` (3 × ng per atom) and
then `hgᵀ hg[:, 1:axis_neuron] / 3`, flattened (ng × axis_neuron per atom). `weights` is
the mask, times the switch when smooth; `scale` a number or 1 × 1 × natoms.
"""
function symmetrization(g, h, weights, scale, axis_neuron)
    ng, nnei, nat = size(g)
    hg = batched_mul(h, batched_transpose(g .* reshape(weights, 1, nnei, nat))) .* scale
    return reshape(batched_mul(batched_transpose(hg), hg[:, 1:axis_neuron, :]) ./ 3, ng * axis_neuron, nat)
end

# 1 / count of real neighbors (or its square root), protected, 1 × 1 × natoms.
function inverse_count(mask::AbstractMatrix{T}, sqrt_nnei::Bool) where {T}
    n = sum(mask; dims=1)
    return reshape(1 ./ (T(1e-4) .+ (sqrt_nnei ? sqrt.(n) : n)), 1, 1, :)
end
ChainRulesCore.@non_differentiable inverse_count(::Any, ::Any)

# The symmetrization weights and scale of a repformer layer.
function symmetrization_weights(l::RepformerLayer, mask::AbstractMatrix{T}, sw) where {T}
    nnei = size(mask, 1)
    l.smooth || return mask, inverse_count(mask, l.sqrt_nnei)
    return mask .* sw, l.sqrt_nnei ? 1 / sqrt(T(nnei)) : 1 / T(nnei)
end

# Softmax over `dims` of logits shifted and scaled by the switch weights `s` (smooth), or
# with masked entries left out, then masked (and switched).
function smooth_softmax(logits::AbstractArray{T}, m, s, smooth::Bool, shift; dims) where {T}
    if smooth
        w = NNlib.softmax((logits .+ T(shift)) .* s .- T(shift); dims)
        return w .* m .* s
    end
    # deepmd-kit sets the masked logits to -Inf; a finite value keeps atoms without
    # neighbors free of NaN.
    return NNlib.softmax(logits .- (1 .- m) .* floatmax(T); dims) .* m
end

# Atten2Map: weights[k, j, h, i] of neighbor k for neighbor j of atom i in head h, times
# h2ⱼ ⋅ h2ₖ / √3.
function attention_map(l::RepformerLayer, g2::AbstractArray{T, 3}, h2, mask, sw, p) where {T}
    ng2, nnei, nat = size(g2)
    nd, nh = l.attn2_hidden, l.attn2_nhead
    qk = reshape(dense(l.layers.mapqk, g2, p.mapqk), 2nh, nd, nnei, nat)
    q = reshape(permutedims(qk[1:nh, :, :, :], (2, 3, 1, 4)), nd, nnei, nh * nat)
    k = reshape(permutedims(qk[(nh + 1):(2nh), :, :, :], (2, 3, 1, 4)), nd, nnei, nh * nat)
    logits = reshape(batched_mul(batched_transpose(k), q), nnei, nnei, nh, nat) ./ sqrt(T(nd))
    hh = reshape(batched_mul(batched_transpose(h2), h2), nnei, nnei, 1, nat)
    l.attn2_gate && (logits = logits .* hh)
    mk, mj = reshape(mask, nnei, 1, 1, nat), reshape(mask, 1, nnei, 1, nat)
    sk, sj = reshape(sw, nnei, 1, 1, nat), reshape(sw, 1, nnei, 1, nat)
    w = smooth_softmax(logits, mk, sk .* sj, l.smooth, l.attn2_shift; dims=1) .* mj
    return w .* hh ./ sqrt(T(3))
end

# Atten2MultiHeadApply and the layer norm: the attention-weighted g2 of each head, mixed.
function attention_g2(l::RepformerLayer, A, g2, p)
    ng2, nnei, nat = size(g2)
    nh = l.attn2_nhead
    v = permutedims(reshape(dense(l.layers.mapv, g2, p.mapv), nh, ng2, nnei, nat), (2, 3, 1, 4))
    o = batched_mul(reshape(v, ng2, nnei, nh * nat), reshape(A, nnei, nnei, nh * nat))
    o = permutedims(reshape(o, ng2, nnei, nh, nat), (3, 1, 2, 4))
    out = dense(l.layers.head_map2, reshape(o, nh * ng2, nnei, nat), p.head_map2)
    return reshape(layer_norm(reshape(out, ng2, :), p.ln_weight, p.ln_bias, l.ln_eps), ng2, nnei, nat)
end

# Atten2EquiVarApply: h2 weighted by the attention, the heads mixed.
function attention_h2(l::RepformerLayer, A, h2, p)
    nnei, nat = size(A, 1), size(A, 4)
    w = reshape(p.ev_head.weight, 1, 1, :, 1)
    return batched_mul(h2, reshape(sum(A .* w; dims=3), nnei, nnei, nat))
end

# The g2-weighted sum of the neighbors' features.
function g1_convolution(l::RepformerLayer, gg1, g2, mask::AbstractMatrix{T}, sw, p) where {T}
    nnei, nat = size(mask)
    m = reshape(mask, 1, nnei, nat)
    a, b = l.g1_out_conv ? (dense(l.layers.proj_g1g2, g2, p.proj_g1g2), gg1 .* m) :
                           (g2, dense(l.layers.proj_g1g2, gg1, p.proj_g1g2) .* m)
    l.smooth || return dropdims(sum(a .* b; dims=2); dims=2) .* reshape(inverse_count(mask, false), 1, nat)
    return dropdims(sum(a .* b .* reshape(sw, 1, nnei, nat); dims=2); dims=2) ./ T(nnei)
end

# LocalAtten: attention of each atom (query) over its neighbors (keys and values).
function local_attention(l::RepformerLayer, g1::AbstractMatrix{T}, gg1, mask, sw, p) where {T}
    ni, nat = size(g1)
    nnei = size(mask, 1)
    nd, nh = l.attn1_hidden, l.attn1_nhead
    q = reshape(dense(l.layers.mapq, g1, p.mapq), nh, nd, 1, nat)
    kv = reshape(dense(l.layers.mapkv, gg1, p.mapkv), nh, nd + ni, nnei, nat)
    logits = dropdims(sum(q .* kv[:, 1:nd, :, :]; dims=2); dims=2) ./ sqrt(T(nd))
    w = smooth_softmax(logits, reshape(mask, 1, nnei, nat), reshape(sw, 1, nnei, nat), l.smooth, l.attn1_shift;
                       dims=2)
    o = dropdims(sum(reshape(w, nh, 1, nnei, nat) .* kv[:, (nd + 1):end, :, :]; dims=3); dims=3)
    return dense(l.layers.head_map1, reshape(permutedims(o, (2, 1, 3)), ni * nh, nat), p.head_map1)
end

uses_neighbor_features(l::RepformerLayer) = l.g1_drrd || l.g1_conv || l.g1_attn || l.g2_g1g1

# Generic array code, differentiable by any backend.
function repformer_layer(l::RepformerLayer, g1, g2, h2, index, mask, sw, p)
    nnei, nat = size(mask)
    L = l.layers
    gg1 = uses_neighbor_features(l) ? neighbor_features(g1, index) : nothing
    g1_updates = l.g1_out_mlp ? (g1, dense(L.g1_self_mlp, g1, p.g1_self_mlp)) : (g1,)
    g1_mlp = l.g1_out_mlp ? () : (g1,)
    if l.update_chnnl_2
        g2_updates = (g2, dense(L.linear2, g2, p.linear2))
        h2_updates = (h2,)
        if l.g2_g1g1
            g1g1 = reshape(g1, :, 1, nat) .* gg1 .* reshape(l.smooth ? mask .* sw : mask, 1, nnei, nat)
            g2_updates = (g2_updates..., dense(L.proj_g1g1g2, g1g1, p.proj_g1g1g2))
        end
        if l.g2_attn || l.h2_update
            A = attention_map(l, g2, h2, mask, sw, p)
            l.g2_attn && (g2_updates = (g2_updates..., attention_g2(l, A, g2, p)))
            l.h2_update && (h2_updates = (h2_updates..., attention_h2(l, A, h2, p)))
        end
    end
    if l.g1_conv
        c = g1_convolution(l, gg1, g2, mask, sw, p)
        l.g1_out_conv ? (g1_updates = (g1_updates..., c)) : (g1_mlp = (g1_mlp..., c))
    end
    weights, scale = symmetrization_weights(l, mask, sw)
    l.g1_grrg && (g1_mlp = (g1_mlp..., symmetrization(g2, h2, weights, scale, l.axis_neuron)))
    l.g1_drrd && (g1_mlp = (g1_mlp..., symmetrization(gg1, h2, weights, scale, l.axis_neuron)))
    g1_updates = (g1_updates..., layer_forward(L.linear1, reduce(vcat, g1_mlp), p.linear1))
    l.g1_attn && (g1_updates = (g1_updates..., local_attention(l, g1, gg1, mask, sw, p)))
    g1_new = list_update(l.update_style, g1_updates, p.g1_residual)
    l.update_chnnl_2 || return g1_new, g2, h2
    return g1_new, list_update(l.update_style, g2_updates, p.g2_residual),
           list_update(l.update_style, h2_updates, p.h2_residual)
end

# The block's initial g2 and h2 (before g2_embd), from the normalized environment matrix
# or with direct_dist from the displacements.
function repformer_inputs(b::DescrptBlockRepformers, D::AbstractArray{T, 3}, mask, davg, dstd) where {T}
    if b.direct_dist
        m = reshape(mask, 1, size(mask)...)
        return slot_distances(D, m) .* m ./ T(b.rcut), D .* m ./ T(b.rcut)
    end
    R = (env_matrix(D, mask, b.rcut_smth, b.rcut; protection=b.protection) .- davg) ./ dstd
    return R[1:1, :, :], R[2:4, :, :]
end

# The block on atom features g1 (ng1 × natoms), with ctx for the block's slots (excluded
# neighbors already marked empty). Generic array code; davg and dstd are per atom here.
function repformers_forward(b::DescrptBlockRepformers, g1, D, ctx, ps, davg, dstd)
    sw = switch_weights(D, ctx.mask, b.rcut_smth, b.rcut)
    g2, h2 = repformer_inputs(b, D, ctx.mask, davg, dstd)
    g2 = dense(b.g2_embd, g2, ps.g2_embd)
    g1 = activate(b.activation, g1)
    for (l, p) in zip(b.layers, ps.layers)
        g1, g2, h2 = repformer_layer(l, g1, g2, h2, ctx.index, ctx.mask, sw, p)
    end
    return g1
end

# Construction. Dense layers that deepmd-kit follows by the block's activation take it.

function linear_layer(data, ::Type{T}; activation=identity) where {T}
    data === nothing && return nothing, nothing
    l, p = build_layer(data, T)
    (l.activation === identity && !l.use_timestep && residual_mode(l) == 0) ||
        throw(ArgumentError("expected a linear layer without residual or time step"))
    return DPLayer(l.in_dims, l.out_dims, activation, l.use_bias, false, false), p
end

function layer_norm_parameters(data, n, ::Type{T}) where {T}
    data === nothing && return T[], T[]
    w, b = data["@variables"]["w"], data["@variables"]["b"]
    return w === nothing ? ones(T, n) : Vector{T}(vec(w)), b === nothing ? zeros(T, n) : Vector{T}(vec(b))
end

const UPDATE_STYLES = Dict("res_avg" => :res_avg, "res_incr" => :res_incr, "res_residual" => :res_residual)

update_style(name) = get(UPDATE_STYLES, name) do
    throw(ArgumentError("unknown update style \"$name\""))
end

residual_vectors(vars, key, ::Type{T}) where {T} = [Vector{T}(vec(r)) for r in get(vars, key, [])]

function build_repformer_layer(data::AbstractDict, ::Type{T}) where {T}
    act = activation_function(data["activation_function"])
    get_layer(key; activation=identity) = linear_layer(get(data, key, nothing), T; activation)
    sub(key, name) = haskey(data, key) && data[key] !== nothing ? data[key][name] : nothing
    built = (; linear1=get_layer("linear1"; activation=act), linear2=get_layer("linear2"; activation=act),
               g1_self_mlp=get_layer("g1_self_mlp"; activation=act), proj_g1g2=get_layer("proj_g1g2"),
               proj_g1g1g2=get_layer("proj_g1g1g2"),
               mapqk=linear_layer(sub("attn2g_map", "mapqk"), T), mapv=linear_layer(sub("attn2_mh_apply", "mapv"), T),
               head_map2=linear_layer(sub("attn2_mh_apply", "head_map"), T),
               ev_head=linear_layer(sub("attn2_ev_apply", "head_map"), T),
               mapq=linear_layer(sub("loc_attn", "mapq"), T), mapkv=linear_layer(sub("loc_attn", "mapkv"), T),
               head_map1=linear_layer(sub("loc_attn", "head_map"), T))
    chnnl2 = Bool(data["update_chnnl_2"])
    g2_attn = chnnl2 && Bool(data["update_g2_has_attn"])
    h2_update = chnnl2 && Bool(data["update_h2"])
    shift(key) = haskey(data, key) && data[key] !== nothing ? Float64(get(data[key], "attnw_shift", 20.0)) : 20.0
    l = RepformerLayer(Int(data["axis_neuron"]), chnnl2, Bool(data["update_g1_has_conv"]),
                       Bool(data["update_g1_has_drrd"]), Bool(data["update_g1_has_grrg"]),
                       Bool(data["update_g1_has_attn"]), chnnl2 && Bool(data["update_g2_has_g1g1"]), g2_attn,
                       h2_update, Int(data["attn1_hidden"]), Int(data["attn1_nhead"]), Int(data["attn2_hidden"]),
                       Int(data["attn2_nhead"]), Bool(data["attn2_has_gate"]), shift("loc_attn"), shift("attn2g_map"),
                       act, update_style(data["update_style"]), Bool(data["smooth"]), Bool(data["use_sqrt_nnei"]),
                       Bool(data["g1_out_conv"]), Bool(data["g1_out_mlp"]), Float64(something(data["ln_eps"], 1e-5)),
                       map(first, built))
    vars = get(data, "@variables", Dict())
    ln_weight, ln_bias = layer_norm_parameters(g2_attn ? data["attn2_lm"] : nothing, Int(data["g2_dim"]), T)
    ps = (; map(last, built)..., ln_weight, ln_bias, g1_residual=residual_vectors(vars, "g1_residual", T),
            g2_residual=residual_vectors(vars, "g2_residual", T), h2_residual=residual_vectors(vars, "h2_residual", T))
    return l, ps
end

function build_repformers(args::AbstractDict, vars::AbstractDict, ntypes::Integer, excluded, protection,
                          ::Type{T}) where {T}
    args["update_style"] == "res_residual" || all(isempty, (get(get(l, "@variables", Dict()), "g1_residual", [])
                                                             for l in vars["repformer_layers"])) ||
        throw(ArgumentError("residual vectors without the res_residual update style"))
    built = [build_repformer_layer(l, T) for l in vars["repformer_layers"]]
    act = activation_function(args["activation_function"])
    g2_embd, g2_ps = linear_layer(vars["g2_embd"], T; activation=act)
    b = DescrptBlockRepformers(Float64(args["rcut"]), Float64(args["rcut_smth"]), Int(only(vcat(args["nsel"]))),
                               Float64(protection), Bool(args["direct_dist"]), excluded, act, g2_embd,
                               first.(built))
    st = (; davg=Array{T, 3}(vars["@variables"]["davg"]), dstd=Array{T, 3}(vars["@variables"]["dstd"]))
    size(st.davg) == (4, b.nnei, ntypes) || throw(ArgumentError("unexpected repformer davg shape $(size(st.davg))"))
    return b, (; g2_embd=g2_ps, layers=last.(built)), st
end

# Hand-written derivatives for CPU and device arrays, used for forces: Zygote's version of the
# generic code is slow, and fails on this package's code once Molly is loaded. The block
# runs each layer on chunks of atoms, on all threads, keeping only the layers' inputs; the
# pullback runs the layers backwards, recomputing each chunk with its pullback and
# sending the neighbors' parts of the gradient back to them. The helpers here also serve
# DPA-3's repflow block.

# A dense layer on the first axis, and its pullback Δy -> Δx.
function dense_pullback(l::DPLayer, x::AbstractArray{T}, p) where {T}
    sz = size(x)
    y, back = ChainRulesCore.rrule(layer_forward, l, reshape(x, sz[1], :), p)
    return reshape(y, :, Base.tail(sz)...), Δ -> reshape(back(reshape(Δ, size(y)))[3], sz)
end

# The gradient of update k (1 for the representation itself) of list_update.
function update_gradient(style::Symbol, k, n, residuals, Δ::AbstractArray{T}) where {T}
    style === :res_avg && return Δ ./ sqrt(T(n))
    k == 1 && return Δ
    style === :res_incr && return Δ ./ sqrt(T(n - 1))
    return residuals[k - 1] .* Δ
end

# smooth_softmax and its pullback Δ -> (Δlogits, Δs), Δs `nothing` unless smooth.
function smooth_softmax_pullback(logits::AbstractArray{T}, m, s, smooth::Bool, shift; dims) where {T}
    if smooth
        P = NNlib.softmax((logits .+ T(shift)) .* s .- T(shift); dims)
        function smooth_back(Δ)
            ΔP = Δ .* m .* s
            Δz = P .* (ΔP .- sum(P .* ΔP; dims))
            return Δz .* s, Δ .* P .* m .+ Δz .* (logits .+ T(shift))
        end
        return P .* m .* s, smooth_back
    end
    P = NNlib.softmax(logits .- (1 .- m) .* floatmax(T); dims)
    function masked_back(Δ)
        ΔP = Δ .* m
        return P .* (ΔP .- sum(P .* ΔP; dims)), nothing
    end
    return P .* m, masked_back
end

function layer_norm_pullback(x::AbstractMatrix{T}, w, b, eps) where {T}
    n = size(x, 1)
    xc = x .- sum(x; dims=1) ./ n
    sigma = sqrt.(sum(abs2, xc; dims=1) ./ n .+ T(eps))
    xhat = xc ./ sigma
    function layer_norm_back(ΔZ)
        Δxhat = ΔZ .* w
        return (Δxhat .- sum(Δxhat; dims=1) ./ n .- xhat .* (sum(Δxhat .* xhat; dims=1) ./ n)) ./ sigma
    end
    return xhat .* w .+ b, layer_norm_back
end

# symmetrization and its pullback Δ -> (Δg, Δh, Δweights).
function symmetrization_pullback(g::AbstractArray{T, 3}, h, weights, scale, axis_neuron) where {T}
    ng, nnei, nat = size(g)
    wr = reshape(weights, 1, nnei, nat)
    gw = g .* wr
    hg = batched_mul(h, batched_transpose(gw)) .* scale
    hga = hg[:, 1:axis_neuron, :]
    out = reshape(batched_mul(batched_transpose(hg), hga) ./ 3, ng * axis_neuron, nat)
    function symmetrization_back(Δ)
        ΔM = reshape(Δ, ng, axis_neuron, nat) ./ 3
        # M = hgᵀ hg[:, 1:axis] and hg = h (g ⊙ w)ᵀ scale.
        Δhg = batched_mul(hga, batched_transpose(ΔM))
        view(Δhg, :, 1:axis_neuron, :) .+= batched_mul(hg, ΔM)
        Δhg = Δhg .* scale
        Δgw = batched_mul(batched_transpose(Δhg), h)
        return Δgw .* wr, batched_mul(Δhg, gw), reshape(sum(Δgw .* g; dims=1), nnei, nat)
    end
    return out, symmetrization_back
end

# Δg[:, j] += Δgg[:, k, s] for each real neighbor j in slot k of atom s.
function scatter_neighbors!(Δg::Matrix{T}, Δgg::Array{T, 3}, index, mask) where {T}
    @inbounds for s in axes(index, 2), k in axes(index, 1)
        iszero(mask[k, s]) && continue
        j = index[k, s]
        @simd for a in axes(Δg, 1)
            Δg[a, j] += Δgg[a, k, s]
        end
    end
    return Δg
end

# On devices, with NNlib's scatter; empty slots add zeros to atom 1.
function scatter_neighbors!(Δg::AbstractMatrix{T}, Δgg::AbstractArray{T, 3}, index, mask) where {T}
    real = mask .> 0
    return NNlib.scatter!(+, Δg, Δgg .* reshape(real, 1, size(real)...), ifelse.(real, index, 1))
end

# Contiguous chunks of atoms for one message-passing layer, by its values per atom: small
# enough to stay in cache on the CPU, and large enough to fill a device.
function layer_chunks(nat, values; target_bytes=2^22)
    n = clamp(target_bytes ÷ (8 * values), 1, max(nat, 1))
    return [i:min(i + n - 1, nat) for i in 1:n:nat]
end
layer_chunks(nat, values, x::AbstractArray) = layer_chunks(nat, values; target_bytes=on_device(x) ? 2^28 : 2^22)

function chunk_worker(f, chunks, next::Threads.Atomic{Int})
    ws = Workspace()
    n = length(chunks)
    while true
        k = Threads.atomic_add!(next, 1)
        k > n && break
        with_workspace(() -> f(chunks[k]), ws)
    end
    return nothing
end

"""
    foreach_chunk(f, chunks, x)

`f(atoms)` for each chunk of atoms: on all threads for CPU arrays `x` (with BLAS on one
thread and one [`Workspace`](@ref) reused across the chunks of each worker task), one
after the other on devices, which run each chunk in parallel.
"""
function foreach_chunk(f, chunks, x::AbstractArray)
    if on_device(x)
        foreach(f, chunks)
    else
        with_one_blas_thread() do
            n = length(chunks)
            ntasks = min(Threads.nthreads(), n)
            if ntasks <= 1
                ws = Workspace()
                for atoms in chunks
                    with_workspace(() -> f(atoms), ws)
                end
            else
                next = Threads.Atomic{Int}(1)
                @sync for _ in 1:ntasks
                    Threads.@spawn chunk_worker(f, chunks, next)
                end
            end
        end
    end
    return nothing
end

"""
    chunked_pullback(d, D, ctx, ps, st) -> (desc, pullback)

A descriptor without message passing on chunks of atoms, on all threads: the descriptor
of every atom and a pullback `Δ -> ΔD` that recomputes each chunk with its derivative.
"""
function chunked_pullback(d, D::AbstractArray{T, 3}, ctx, ps, st) where {T}
    n = clamp((on_device(D) ? 2^28 : 2^20) ÷ (8 * values_per_atom(d)), 4, on_device(D) ? size(D, 3) : 1024)
    chunks = [r[i:min(i + n - 1, end)] for r in ctx.ranges for i in 1:n:length(r)]
    desc = zeros_like(D, T, output_dim(d), size(D, 3))
    foreach_chunk(chunks, D) do atoms
        desc[:, atoms] .= descriptor_forward(d, D[:, :, atoms], sub_context(ctx; atoms), ps, st)
    end
    function chunked_back(Δ)
        ΔD = zeros_like(D, T, size(D))
        foreach_chunk(chunks, D) do atoms
            _, back = descriptor_pullback(d, D[:, :, atoms], sub_context(ctx; atoms), ps, st)
            ΔD[:, :, atoms] .= back(Δ[:, atoms])
        end
        return ΔD
    end
    return desc, chunked_back
end

function attention_map_pullback(l::RepformerLayer, g2::AbstractArray{T, 3}, h2, mask, sw, p) where {T}
    ng2, nnei, nat = size(g2)
    nd, nh = l.attn2_hidden, l.attn2_nhead
    qk, qk_back = dense_pullback(l.layers.mapqk, g2, p.mapqk)
    qk4 = reshape(qk, 2nh, nd, nnei, nat)
    q = reshape(permutedims(qk4[1:nh, :, :, :], (2, 3, 1, 4)), nd, nnei, nh * nat)
    k = reshape(permutedims(qk4[(nh + 1):(2nh), :, :, :], (2, 3, 1, 4)), nd, nnei, nh * nat)
    c = 1 / sqrt(T(nd))
    Lg = reshape(batched_mul(batched_transpose(k), q), nnei, nnei, nh, nat) .* c
    hh = reshape(batched_mul(batched_transpose(h2), h2), nnei, nnei, 1, nat)
    mj = reshape(mask, 1, nnei, 1, nat)
    S = reshape(sw, nnei, 1, 1, nat) .* reshape(sw, 1, nnei, 1, nat)
    w, softmax_back = smooth_softmax_pullback(l.attn2_gate ? Lg .* hh : Lg, reshape(mask, nnei, 1, 1, nat), S,
                                              l.smooth, l.attn2_shift; dims=1)
    w = w .* mj
    r3 = 1 / sqrt(T(3))
    function map_back(ΔA)
        Δlogits, ΔS = softmax_back(ΔA .* hh .* r3 .* mj)
        Δhh = sum(ΔA .* w; dims=3) .* r3
        Δsw = zeros_like(sw, T, nnei, nat)
        if ΔS !== nothing
            # S[k, j] = sw[k] sw[j]
            Sh = reshape(sum(ΔS; dims=3), nnei, nnei, nat)
            Δsw .= reshape(sum(Sh .* reshape(sw, 1, nnei, nat); dims=2), nnei, nat) .+
                   reshape(sum(Sh .* reshape(sw, nnei, 1, nat); dims=1), nnei, nat)
        end
        if l.attn2_gate
            Δhh .+= sum(Δlogits .* Lg; dims=3)
            Δlogits = Δlogits .* hh
        end
        # L[k, j] = k_k ⋅ q_j c
        ΔL = reshape(Δlogits .* c, nnei, nnei, nh * nat)
        Δqk = similar(qk4)
        Δqk[1:nh, :, :, :] .= permutedims(reshape(batched_mul(k, ΔL), nd, nnei, nh, nat), (3, 1, 2, 4))
        Δqk[(nh + 1):(2nh), :, :, :] .= permutedims(reshape(batched_mul(q, batched_transpose(ΔL)), nd, nnei, nh, nat),
                                                     (3, 1, 2, 4))
        Δhh3 = reshape(Δhh, nnei, nnei, nat)
        return qk_back(reshape(Δqk, 2nh * nd, nnei, nat)), batched_mul(h2, Δhh3 .+ permutedims(Δhh3, (2, 1, 3))), Δsw
    end
    return w .* hh .* r3, map_back
end

function attention_g2_pullback(l::RepformerLayer, A, g2::AbstractArray{T, 3}, p) where {T}
    ng2, nnei, nat = size(g2)
    nh = l.attn2_nhead
    vv, v_back = dense_pullback(l.layers.mapv, g2, p.mapv)
    V = reshape(permutedims(reshape(vv, nh, ng2, nnei, nat), (2, 3, 1, 4)), ng2, nnei, nh * nat)
    A3 = reshape(A, nnei, nnei, nh * nat)
    o = permutedims(reshape(batched_mul(V, A3), ng2, nnei, nh, nat), (3, 1, 2, 4))
    out, head_back = dense_pullback(l.layers.head_map2, reshape(o, nh * ng2, nnei, nat), p.head_map2)
    y, ln_back = layer_norm_pullback(reshape(out, ng2, :), p.ln_weight, p.ln_bias, l.ln_eps)
    function g2_back(Δy)
        Δo = reshape(head_back(reshape(ln_back(reshape(Δy, ng2, :)), ng2, nnei, nat)), nh, ng2, nnei, nat)
        Δo = reshape(permutedims(Δo, (2, 3, 1, 4)), ng2, nnei, nh * nat)
        ΔA = reshape(batched_mul(batched_transpose(V), Δo), nnei, nnei, nh, nat)
        ΔV = permutedims(reshape(batched_mul(Δo, batched_transpose(A3)), ng2, nnei, nh, nat), (3, 1, 2, 4))
        return ΔA, v_back(reshape(ΔV, nh * ng2, nnei, nat))
    end
    return reshape(y, ng2, nnei, nat), g2_back
end

function attention_h2_pullback(l::RepformerLayer, A, h2, p)
    nnei, nh, nat = size(A, 1), size(A, 3), size(A, 4)
    wh = reshape(p.ev_head.weight, 1, 1, nh, 1)
    Aw = reshape(sum(A .* wh; dims=3), nnei, nnei, nat)
    function h2_back(Δ)
        return reshape(batched_mul(batched_transpose(h2), Δ), nnei, nnei, 1, nat) .* wh,
               batched_mul(Δ, batched_transpose(Aw))
    end
    return batched_mul(h2, Aw), h2_back
end

# g1_convolution and its pullback Δ -> (Δg2, Δgg1, Δsw or nothing).
function g1_convolution_pullback(l::RepformerLayer, gg1, g2::AbstractArray{T, 3}, mask, sw, p) where {T}
    nnei, nat = size(mask)
    m = reshape(mask, 1, nnei, nat)
    if l.g1_out_conv
        a, a_back = dense_pullback(l.layers.proj_g1g2, g2, p.proj_g1g2)
        b = gg1 .* m
    else
        bp, b_back = dense_pullback(l.layers.proj_g1g2, gg1, p.proj_g1g2)
        a, b = g2, bp .* m
    end
    cw = l.smooth ? reshape(sw, 1, nnei, nat) ./ T(nnei) : reshape(inverse_count(mask, false), 1, 1, nat)
    function conv_back(Δ)
        Δ3 = reshape(Δ, :, 1, nat)
        Δa, Δb = Δ3 .* cw .* b, Δ3 .* cw .* a
        Δsw = l.smooth ? reshape(sum(Δ3 .* a .* b; dims=1), nnei, nat) ./ T(nnei) : nothing
        l.g1_out_conv && return a_back(Δa), Δb .* m, Δsw
        return Δa, b_back(Δb .* m), Δsw
    end
    return reshape(sum(a .* b .* cw; dims=2), :, nat), conv_back
end

function local_attention_pullback(l::RepformerLayer, g1::AbstractMatrix{T}, gg1, mask, sw, p) where {T}
    ni, nat = size(g1)
    nnei = size(mask, 1)
    nd, nh = l.attn1_hidden, l.attn1_nhead
    qq, q_back = dense_pullback(l.layers.mapq, g1, p.mapq)
    q = reshape(qq, nh, nd, 1, nat)
    kvv, kv_back = dense_pullback(l.layers.mapkv, gg1, p.mapkv)
    kv = reshape(kvv, nh, nd + ni, nnei, nat)
    k, v = kv[:, 1:nd, :, :], kv[:, (nd + 1):end, :, :]
    c = 1 / sqrt(T(nd))
    w, softmax_back = smooth_softmax_pullback(reshape(sum(q .* k; dims=2), nh, nnei, nat) .* c,
                                              reshape(mask, 1, nnei, nat), reshape(sw, 1, nnei, nat), l.smooth,
                                              l.attn1_shift; dims=2)
    w4 = reshape(w, nh, 1, nnei, nat)
    o = reshape(sum(w4 .* v; dims=3), nh, ni, nat)
    out, head_back = dense_pullback(l.layers.head_map1, reshape(permutedims(o, (2, 1, 3)), ni * nh, nat), p.head_map1)
    function local_attention_back(Δ)
        Δo = reshape(permutedims(reshape(head_back(Δ), ni, nh, nat), (2, 1, 3)), nh, ni, 1, nat)
        Δlogits, Δs = softmax_back(reshape(sum(Δo .* v; dims=2), nh, nnei, nat))
        Δl = reshape(Δlogits .* c, nh, 1, nnei, nat)
        Δkv = cat(Δl .* q, Δo .* w4; dims=2)
        Δsw = Δs === nothing ? nothing : reshape(sum(Δs; dims=1), nnei, nat)
        return q_back(reshape(sum(Δl .* k; dims=3), nh * nd, nat)), kv_back(reshape(Δkv, nh * (nd + ni), nnei, nat)), Δsw
    end
    return out, local_attention_back
end

add_switch!(Δsw, ::Nothing) = Δsw
add_switch!(Δsw, Δ) = (Δsw .+= Δ)

"""
    repformer_layer_pullback(l, g1, gg1, g2, h2, mask, sw, p) -> ((g1, g2, h2), pullback)

One repformer layer on some atoms, given their neighbors' atom features `gg1`, and its
pullback `(Δg1, Δg2, Δh2) -> (Δg1, Δgg1, Δg2, Δh2, Δsw)`.
"""
function repformer_layer_pullback(l::RepformerLayer, g1::AbstractMatrix{T}, gg1, g2::AbstractArray{T, 3}, h2::AbstractArray{T, 3}, mask, sw,
                                  p) where {T}
    nnei, nat = size(mask)
    ng1 = size(g1, 1)
    L = l.layers
    style = l.update_style
    self_mlp, self_back = l.g1_out_mlp ? dense_pullback(L.g1_self_mlp, g1, p.g1_self_mlp) : (nothing, nothing)
    g2_updates, h2_updates = (g2,), (h2,)
    if l.update_chnnl_2
        lin2, lin2_back = dense_pullback(L.linear2, g2, p.linear2)
        g2_updates = (g2, lin2)
        if l.g2_g1g1
            wr = reshape(l.smooth ? mask .* sw : mask, 1, nnei, nat)
            g1r = reshape(g1, ng1, 1, nat)
            g1g1, g1g1_back = dense_pullback(L.proj_g1g1g2, g1r .* gg1 .* wr, p.proj_g1g1g2)
            g2_updates = (g2_updates..., g1g1)
        end
        if l.g2_attn || l.h2_update
            A, A_back = attention_map_pullback(l, g2, h2, mask, sw, p)
            if l.g2_attn
                ag2, ag2_back = attention_g2_pullback(l, A, g2, p)
                g2_updates = (g2_updates..., ag2)
            end
            if l.h2_update
                ah2, ah2_back = attention_h2_pullback(l, A, h2, p)
                h2_updates = (h2, ah2)
            end
        end
    end
    conv, conv_back = l.g1_conv ? g1_convolution_pullback(l, gg1, g2, mask, sw, p) : (nothing, nothing)
    weights, scale = symmetrization_weights(l, mask, sw)
    grrg, grrg_back = l.g1_grrg ? symmetrization_pullback(g2, h2, weights, scale, l.axis_neuron) : (nothing, nothing)
    drrd, drrd_back = l.g1_drrd ? symmetrization_pullback(gg1, h2, weights, scale, l.axis_neuron) : (nothing, nothing)
    mlp_in = (l.g1_out_mlp ? () : (g1,))..., (l.g1_conv && !l.g1_out_conv ? (conv,) : ())...,
             (l.g1_grrg ? (grrg,) : ())..., (l.g1_drrd ? (drrd,) : ())...
    lin1, lin1_back = dense_pullback(L.linear1, reduce(vcat, mlp_in), p.linear1)
    att1, att1_back = l.g1_attn ? local_attention_pullback(l, g1, gg1, mask, sw, p) : (nothing, nothing)
    g1_updates = (g1, (l.g1_out_mlp ? (self_mlp,) : ())..., (l.g1_conv && l.g1_out_conv ? (conv,) : ())..., lin1,
                  (l.g1_attn ? (att1,) : ())...)
    outputs = (list_update(style, g1_updates, p.g1_residual), list_update(style, g2_updates, p.g2_residual),
               list_update(style, h2_updates, p.h2_residual))

    function repformer_layer_back(Δg1n, Δg2n, Δh2n)
        Δg1 = zeros_like(g1, T, size(g1))
        Δgg1 = gg1 === nothing ? nothing : zeros_like(gg1, T, size(gg1))
        Δg2, Δh2, Δsw = zeros_like(g2, T, size(g2)), zeros_like(h2, T, size(h2)), zeros_like(g2, T, nnei, nat)
        n1 = length(g1_updates)
        grad1(k) = update_gradient(style, k, n1, p.g1_residual, Δg1n)
        Δg1 .+= grad1(1)
        k = 2
        l.g1_out_mlp && (Δg1 .+= self_back(grad1(k)); k += 1)
        function add_conv!(Δ)
            dg2, dgg1, dsw = conv_back(Δ)
            Δg2 .+= dg2
            Δgg1 .+= dgg1
            add_switch!(Δsw, dsw)
        end
        l.g1_conv && l.g1_out_conv && (add_conv!(grad1(k)); k += 1)
        Δin = lin1_back(grad1(k))
        k += 1
        if l.g1_attn
            dg1, dgg1, dsw = att1_back(grad1(k))
            Δg1 .+= dg1
            Δgg1 .+= dgg1
            add_switch!(Δsw, dsw)
        end
        # The concatenated MLP input.
        row = 0
        rows(n) = (r = (row + 1):(row + n); row += n; Δin[r, :])
        l.g1_out_mlp || (Δg1 .+= rows(ng1))
        l.g1_conv && !l.g1_out_conv && add_conv!(rows(size(conv, 1)))
        Δweights = zeros_like(mask, T, nnei, nat)
        if l.g1_grrg
            dg, dh, dw = grrg_back(rows(size(grrg, 1)))
            Δg2 .+= dg
            Δh2 .+= dh
            Δweights .+= dw
        end
        if l.g1_drrd
            dg, dh, dw = drrd_back(rows(size(drrd, 1)))
            Δgg1 .+= dg
            Δh2 .+= dh
            Δweights .+= dw
        end
        l.smooth && (Δsw .+= Δweights .* mask)
        if !l.update_chnnl_2
            Δg2 .+= Δg2n
            Δh2 .+= Δh2n
            return Δg1, Δgg1, Δg2, Δh2, Δsw
        end
        n2, nh2 = length(g2_updates), length(h2_updates)
        grad2(k) = update_gradient(style, k, n2, p.g2_residual, Δg2n)
        Δg2 .+= grad2(1) .+ lin2_back(grad2(2))
        k = 3
        if l.g2_g1g1
            Δx = g1g1_back(grad2(k))
            k += 1
            Δg1 .+= reshape(sum(Δx .* gg1 .* wr; dims=2), ng1, nat)
            Δgg1 .+= Δx .* g1r .* wr
            l.smooth && (Δsw .+= reshape(sum(Δx .* g1r .* gg1; dims=1), nnei, nat) .* mask)
        end
        Δh2 .+= update_gradient(style, 1, nh2, p.h2_residual, Δh2n)
        if l.g2_attn || l.h2_update
            ΔA = zeros_like(A, T, size(A))
            if l.g2_attn
                dA, dg2 = ag2_back(grad2(k))
                ΔA .+= dA
                Δg2 .+= dg2
            end
            if l.h2_update
                dA, dh2 = ah2_back(update_gradient(style, 2, nh2, p.h2_residual, Δh2n))
                ΔA .+= dA
                Δh2 .+= dh2
            end
            dg2, dh2, dsw = A_back(ΔA)
            Δg2 .+= dg2
            Δh2 .+= dh2
            Δsw .+= dsw
        end
        return Δg1, Δgg1, Δg2, Δh2, Δsw
    end
    return outputs, repformer_layer_back
end

# Values per atom in a layer's largest activations, for its chunk size.
function layer_values(b::DescrptBlockRepformers)
    l = first(b.layers)
    ng1 = l.layers.linear1.out_dims
    ng2 = b.g2_embd.out_dims
    n = b.nnei
    return n^2 * l.attn2_nhead * 6 + n * (6 * l.attn2_nhead * l.attn2_hidden + 4 * l.attn2_nhead * ng2 +
                                          3 * l.attn1_nhead * (l.attn1_hidden + ng1) + 8 * ng1 + 12 * ng2)
end

# The neighbors' atom features of the atoms in `atoms`, if the layer uses them.
chunk_neighbor_features(l::RepformerLayer, g1, index, atoms) =
    uses_neighbor_features(l) ? neighbor_features(g1, index[:, atoms]) : nothing

"""
    repformers_pullback(b, g1, D, ctx, ps, davg, dstd; gradient=true) -> (g1, pullback)

The repformer block and its pullback `Δ -> (Δg1, ΔD)`. With `gradient = false`, only the
output (and `nothing` for the pullback): the layers' outputs, which the pullback needs,
are dropped as soon as the next layer has used them.
"""
function repformers_pullback(b::DescrptBlockRepformers, g1_in::AbstractMatrix{T}, D::AbstractArray{T, 3}, ctx, ps, davg,
                             dstd; gradient::Bool=true) where {T}
    mask, index = ctx.mask, ctx.index
    nnei, nat = size(mask)
    sw = switch_weights(D, mask, b.rcut_smth, b.rcut)
    g2in, h2 = repformer_inputs(b, D, mask, davg, dstd)
    g2, g2_back = dense_pullback(b.g2_embd, g2in, ps.g2_embd)
    g1 = activate(b.activation, g1_in)
    chunks = layer_chunks(nat, layer_values(b), D)
    states = gradient ? Any[(g1, g2, h2)] : nothing
    for (k, (l, p)) in enumerate(zip(b.layers, ps.layers))
        g1n, g2n, h2n = similar(g1), similar(g2), similar(h2)
        foreach_chunk(chunks, D) do atoms
            (a, c, e), _ = repformer_layer_pullback(l, g1[:, atoms], chunk_neighbor_features(l, g1, index, atoms),
                                                    g2[:, :, atoms], h2[:, :, atoms], mask[:, atoms], sw[:, atoms], p)
            g1n[:, atoms] .= a
            g2n[:, :, atoms] .= c
            h2n[:, :, atoms] .= e
        end
        g1, g2, h2 = g1n, g2n, h2n
        gradient && k < length(b.layers) && push!(states, (g1, g2, h2))
    end
    gradient || return g1, nothing

    function repformers_back(Δ)
        Δg1 = copyto!(similar(g1), ChainRulesCore.unthunk(Δ))
        Δg2, Δh2, Δsw = zeros_like(g2, T, size(g2)), zeros_like(h2, T, size(h2)), zeros_like(g2, T, nnei, nat)
        for k in length(b.layers):-1:1
            l, p = b.layers[k], ps.layers[k]
            g1, g2, h2 = states[k]
            Δg1n, Δg2n, Δh2n = Δg1, Δg2, Δh2
            Δg1, Δg2, Δh2 = zeros_like(g1, T, size(g1)), zeros_like(g2, T, size(g2)), zeros_like(h2, T, size(h2))
            Δgg1 = uses_neighbor_features(l) ? zeros_like(g1, T, size(g1, 1), nnei, nat) : nothing
            foreach_chunk(chunks, D) do atoms
                _, back = repformer_layer_pullback(l, g1[:, atoms], chunk_neighbor_features(l, g1, index, atoms),
                                                   g2[:, :, atoms], h2[:, :, atoms], mask[:, atoms], sw[:, atoms], p)
                dg1, dgg1, dg2, dh2, dsw = back(Δg1n[:, atoms], Δg2n[:, :, atoms], Δh2n[:, :, atoms])
                Δg1[:, atoms] .= dg1
                Δgg1 === nothing || (Δgg1[:, :, atoms] .= dgg1)
                Δg2[:, :, atoms] .= dg2
                Δh2[:, :, atoms] .= dh2
                Δsw[:, atoms] .+= dsw
            end
            Δgg1 === nothing || scatter_neighbors!(Δg1, Δgg1, index, mask)
        end
        Δg1_in = Δg1 .* activation_derivative.(Ref(b.activation), g1_in, first(states)[1])
        Δg2in = g2_back(Δg2)
        if b.direct_dist
            m = reshape(mask, 1, nnei, nat)
            ΔD = (Δh2 .+ Δg2in .* D ./ slot_distances(D, m)) .* m ./ T(b.rcut)
        else
            ΔD = env_matrix_pullback(vcat(Δg2in, Δh2) ./ dstd, D, mask, b.rcut_smth, b.rcut; protection=b.protection)
        end
        return Δg1_in, switch_pullback!(ΔD, Δsw, D, mask, b.rcut_smth, b.rcut)
    end
    return g1, repformers_back
end
