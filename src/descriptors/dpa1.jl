# DPA-1 (se_atten) and se_atten_v2: the se_e2_a construction with type embeddings and
# gated self-attention over each atom's neighbors, matching deepmd-kit's DPA-1
# (deepmd/dpmodel/descriptor/dpa1.py). Neighbors are not split by type.

"""
    GatedAttention

One of DPA-1's attention layers, acting on the neighbor embeddings `G` (ng × nnei) of each
atom. A linear projection gives queries, keys and values (normalized per neighbor when
`normalize`); the attention weights are the softmax over keys of the scaled query-key
products, with padding keys masked (or, when `smooth`, all logits scaled by both
neighbors' switch values around a shift of -20), padding queries zeroed, and, when `dotr`,
each weight multiplied by the cosine between the two neighbors' directions. The output is
`LayerNorm(G + out_proj(weights × values))`. The normalization divides by
`sqrt(max(|x|², norm_floor))`: deepmd-kit's TensorFlow backend has a floor of 1e-12, the
others none.

Parameters: `in_proj` and `out_proj` (dense layers) and the layer norm's `ln_weight` and
`ln_bias`.
"""
struct GatedAttention{L <: DPLayer}
    hidden::Int
    scaling::Float64
    normalize::Bool
    dotr::Bool
    smooth::Bool
    ln_eps::Float64
    norm_floor::Float64
    in_proj::L
    out_proj::L
end

"""
    DescrptDPA1

The DPA-1 descriptor (deepmd-kit's `dpa1`, also called se_atten, and `se_atten_v2`). Each
neighbor slot's embedding `G` (ng per slot) is computed from the first row of the
normalized environment matrix `R` and the type embeddings of the neighbor and, unless
`type_one_side`, the center atom:

- `concat` mode (DPA-1's default): one network on `[s; t_neighbor; t_center]`;
- strip mode (se_atten_v2): `G = g(s) .* (1 .+ h)`, with `h` a second network on the type
  embeddings, scaled by the switch function when `smooth`. In compressed models (no
  attention layers), `g` is a [`TabulatedNet`](@ref).

The attention layers then update `G`, and as in se_e2_a, `T = G Rᵀ / original_nnei` gives
the descriptor `T[1:axis_neuron, :] Tᵀ`, followed by the atom's own type embedding when
`concat_output_tebd`. `original_nnei` is `nnei`, except in TensorFlow models whose `sel`
was changed after training.

Empty neighbor slots take part as in deepmd-kit: their `R` rows are `-davg ./ dstd`, and
they carry the type of the structure's first atom (`ctx.neighbor_types`), or with
`zero_padding` a zero type embedding, as in deepmd-kit's TensorFlow backend. The neighbor
directions in the attention are `v / sqrt(max(|v|², dir_floor))`, with `dir_floor` 1e-24
(TensorFlow: 1e-12).

Neighbors whose pair of types is `excluded` (deepmd-kit's `exclude_types`) count as empty
slots, except that their rows of `R` are zero.

Parameters: `type_embedding`, `embedding`, `embedding_strip` (`nothing` in concat mode) and
`attention` (one entry per layer). State: `davg` and `dstd` (4 × nnei × ntypes).
"""
struct DescrptDPA1{TE <: DPNet, E <: Union{DPNet, TabulatedNet}, S <: Union{Nothing, DPNet}, A <: GatedAttention} <:
       LuxCore.AbstractLuxLayer
    rcut::Float64
    rcut_smth::Float64
    nnei::Int
    original_nnei::Int
    axis_neuron::Int
    ntypes::Int
    concat::Bool
    type_one_side::Bool
    smooth::Bool
    concat_output_tebd::Bool
    protection::Float64
    zero_padding::Bool
    dir_floor::Float64
    excluded::Matrix{Bool}
    type_embedding::TE
    embedding::E
    embedding_strip::S
    attention::Vector{A}
end

neighbor_specs(d::DescrptDPA1) = (NeighborSpec(d.rcut, [d.nnei], true),)
tebd_dim(d::DescrptDPA1) = out_dims(d.type_embedding)
output_dim(d::DescrptDPA1) =
    out_dims(d.embedding) * d.axis_neuron + (d.concat_output_tebd ? tebd_dim(d) : 0)
# The attention weights (nnei × nnei per atom) are usually the largest activations.
# (A compressed model's table outputs are stored too.)
max_width(d::DescrptDPA1) =
    max(out_dims(d.embedding), max_width(d.embedding), d.nnei, maximum(a -> 3 * a.hidden, d.attention; init=0))

function LuxCore.initialparameters(rng::AbstractRNG, d::DescrptDPA1)
    attention = map(d.attention) do a
        (; in_proj=LuxCore.initialparameters(rng, a.in_proj),
           out_proj=LuxCore.initialparameters(rng, a.out_proj),
           ln_weight=ones(a.in_proj.in_dims), ln_bias=zeros(a.in_proj.in_dims))
    end
    strip = d.embedding_strip === nothing ? nothing : LuxCore.initialparameters(rng, d.embedding_strip)
    return (; type_embedding=LuxCore.initialparameters(rng, d.type_embedding),
              embedding=LuxCore.initialparameters(rng, d.embedding), embedding_strip=strip, attention)
end
LuxCore.initialstates(::AbstractRNG, d::DescrptDPA1) =
    (; davg=zeros(4, d.nnei, d.ntypes), dstd=ones(4, d.nnei, d.ntypes))

(d::DescrptDPA1)((D, ctx), ps, st) = (descriptor_forward(d, D, ctx, ps, st), st)

function descriptor_forward(d::DescrptDPA1, D, ctx, ps, st)
    return dpa1_forward(d, D, excluded_as_padding(d, ctx), ps, per_atom(st.davg, ctx.types),
                        per_atom(st.dstd, ctx.types))
end

device_pullback(::DescrptDPA1) = true

function descriptor_pullback(d::DescrptDPA1, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st)
    return dpa1_pullback(d, D, excluded_as_padding(d, ctx), ps, per_atom(st.davg, ctx.types),
                         per_atom(st.dstd, ctx.types))
end

# The context with excluded neighbors' slots marked empty, and `keep` (1 × nnei × natoms,
# or nothing without exclusions) to zero their rows of R. Also for se_e3_tebd.
function excluded_as_padding(d, ctx)
    any(d.excluded) || return with_context(ctx; keep=nothing)
    keep = pair_keep(d.excluded, ctx, eltype(ctx.mask))
    kept = dropdims(keep; dims=1) .> 0
    return with_context(ctx; mask=ctx.mask .* kept, neighbor_types=ifelse.(kept, ctx.neighbor_types, ctx.padding_type),
                        keep)
end
ChainRulesCore.@non_differentiable excluded_as_padding(::Any, ::Any)

normalized_dpa1_env(d, D, ctx, davg, dstd) =
    excluded_rows((env_matrix(D, ctx.mask, d.rcut_smth, d.rcut; protection=d.protection) .- davg) ./ dstd, ctx.keep)
excluded_rows(R, ::Nothing) = R
excluded_rows(R, keep) = R .* keep

# The type embedding of each type, tebd_dim × ntypes. Also for se_e3_tebd.
type_embeddings(d, ps, ::Type{T}) where {T} =
    first(d.type_embedding(on_device_of(first(ps.type_embedding).weight, one_hot_types(d.ntypes, T)),
                           ps.type_embedding, NamedTuple()))

one_hot_types(n, ::Type{T}) where {T} = T[i == j for i in 1:n, j in 1:n]
ChainRulesCore.@non_differentiable one_hot_types(::Any, ::Any)

# The smooth switch of each neighbor slot (nnei × natoms), zero for padding: the weight in
# env_matrix.
function switch_weights(D::AbstractArray{T, 3}, mask::AbstractMatrix, rcut_smth, rcut;
                        exp_switch::Bool=false) where {T}
    r = dropdims(slot_distances(D, reshape(mask, 1, size(mask)...)); dims=1)
    return switch_weight.(r, rcut_smth, rcut, exp_switch) .* mask
end

# Unit directions from the normalized environment matrix, zero for padding, with a floor
# on the squared norm (`dir_floor`). Taking the square root after the floor keeps the
# derivative finite at zero.
function slot_directions(R::AbstractArray{T, 3}, floor) where {T}
    v = R[2:4, :, :]
    return v ./ sqrt.(max.(sum(abs2, v; dims=1), T(floor)))
end

# Concat mode's embedding network input for each slot: [s; t_neighbor; t_center], with
# t_neighbor zero for empty slots when zero_padding.
function concat_input(d::DescrptDPA1, s, tebd, ctx)
    tn = tebd[:, vec(ctx.neighbor_types)]
    d.zero_padding && (tn = tn .* reshape(ctx.mask, 1, :))
    d.type_one_side && return vcat(s, tn)
    return vcat(s, tn, tebd[:, repeat(ctx.types; inner=size(ctx.neighbor_types, 1))])
end

# Strip mode's type part for each slot, before the switch: the strip network's output for
# each (neighbor, center) type pair, gathered.
function strip_types(d::DescrptDPA1, tebd, ctx, ps)
    if d.type_one_side
        table = first(d.embedding_strip(tebd, ps.embedding_strip, NamedTuple()))
        return table[:, vec(ctx.neighbor_types)]
    end
    nt = d.ntypes
    pairs = vcat(tebd[:, repeat(1:nt; outer=nt)], tebd[:, repeat(1:nt; inner=nt)])
    table = first(d.embedding_strip(pairs, ps.embedding_strip, NamedTuple()))
    centers = repeat(ctx.types; inner=size(ctx.neighbor_types, 1))
    return table[:, vec(ctx.neighbor_types) .+ nt .* (centers .- 1)]
end

# The neighbor embeddings before attention, ng × nnei × natoms.
function neighbor_embedding(d::DescrptDPA1, R, sw, tebd, ctx, ps)
    nnei, nat = size(R, 2), size(R, 3)
    s = reshape(R[1:1, :, :], 1, nnei * nat)
    if d.concat
        return reshape(first(d.embedding(concat_input(d, s, tebd, ctx), ps.embedding, NamedTuple())), :, nnei, nat)
    end
    g = first(d.embedding(s, ps.embedding, NamedTuple()))
    h = strip_types(d, tebd, ctx, ps)
    d.smooth && (h = h .* reshape(sw, 1, :))
    return reshape(g .* h .+ g, :, nnei, nat)
end

function layer_norm(x::AbstractMatrix{T}, w, b, eps) where {T}
    mu = sum(x; dims=1) ./ size(x, 1)
    xc = x .- mu
    var = sum(abs2, xc; dims=1) ./ size(x, 1)
    return xc ./ sqrt.(var .+ T(eps)) .* w .+ b
end

function attention_layer(a::GatedAttention, G::AbstractArray{T, 3}, mask, dirs, sw, p) where {T}
    ng, nnei, nat = size(G)
    h = a.hidden
    qkv = reshape(layer_forward(a.in_proj, reshape(G, ng, :), p.in_proj), :, nnei, nat)
    q, k, v = qkv[1:h, :, :], qkv[(h + 1):(2h), :, :], qkv[(2h + 1):(3h), :, :]
    if a.normalize
        floor = T(a.norm_floor)
        q = q ./ sqrt.(max.(sum(abs2, q; dims=1), floor))
        k = k ./ sqrt.(max.(sum(abs2, k; dims=1), floor))
        v = v ./ sqrt.(max.(sum(abs2, v; dims=1), floor))
    end
    # Logits with keys along the first axis and queries along the second.
    logits = batched_mul(batched_transpose(k), q .* T(a.scaling))
    key_mask, query_mask = reshape(mask, nnei, 1, nat), reshape(mask, 1, nnei, nat)
    if a.smooth
        sw_key, sw_query = reshape(sw, nnei, 1, nat), reshape(sw, 1, nnei, nat)
        logits = (logits .+ T(20)) .* sw_key .* sw_query .- T(20)
    else
        # Padding keys get weight 0 (deepmd-kit sets their logits to -Inf; a finite value
        # keeps atoms without neighbors free of NaN).
        logits = logits .- (1 .- key_mask) .* floatmax(T)
    end
    weights = NNlib.softmax(logits; dims=1) .* query_mask
    a.smooth && (weights = weights .* sw_key .* sw_query)
    a.dotr && (weights = weights .* batched_mul(batched_transpose(dirs), dirs))
    out = layer_forward(a.out_proj, reshape(batched_mul(v, weights), h, :), p.out_proj)
    return reshape(layer_norm(reshape(G, ng, :) .+ out, p.ln_weight, p.ln_bias, a.ln_eps), ng, nnei, nat)
end

# Generic array code, differentiable by any backend; davg and dstd are per atom here.
function dpa1_forward(d::DescrptDPA1, D::AbstractArray{T, 3}, ctx, ps, davg, dstd) where {T}
    nat = size(D, 3)
    R = normalized_dpa1_env(d, D, ctx, davg, dstd)
    sw = switch_weights(D, ctx.mask, d.rcut_smth, d.rcut)
    tebd = type_embeddings(d, ps, T)
    G = neighbor_embedding(d, R, sw, tebd, ctx, ps)
    if !isempty(d.attention)
        dirs = slot_directions(R, d.dir_floor)
        for (a, p) in zip(d.attention, ps.attention)
            G = attention_layer(a, G, ctx.mask, dirs, sw, p)
        end
    end
    gr = batched_mul(G, batched_transpose(R)) ./ d.original_nnei      # ng × 4 × natoms
    desc = reshape(batched_mul(gr[1:d.axis_neuron, :, :], batched_transpose(gr)), :, nat)
    d.concat_output_tebd || return desc
    return vcat(desc, tebd[:, ctx.types])
end

# Hand-written derivative with respect to D for CPU arrays, used for forces. Zygote's
# version of the generic code is slow, and fails on this package's code once Molly is
# loaded; parameter gradients still come from the generic code. The stages' pullbacks add
# into ΔR, Δsw and Δdirs, the gradients of the environment matrix, the switch and the
# directions, which several stages share.

function dpa1_pullback(d::DescrptDPA1, D::AbstractArray{T, 3}, ctx, ps, davg, dstd) where {T <: CPUFloat}
    nnei, nat = size(D, 2), size(D, 3)
    axis, ng = d.axis_neuron, out_dims(d.embedding)
    R = normalized_dpa1_env(d, D, ctx, davg, dstd)
    sw = switch_weights(D, ctx.mask, d.rcut_smth, d.rcut)
    tebd = type_embeddings(d, ps, T)
    G, embedding_back = neighbor_embedding_pullback(d, R, sw, tebd, ctx, ps)
    dirs = slot_directions(R, d.dir_floor)
    attention_backs = []
    for (a, p) in zip(d.attention, ps.attention)
        G, back = attention_pullback(a, G, ctx.mask, dirs, sw, p)
        push!(attention_backs, back)
    end
    gr = batched_mul(G, batched_transpose(R)) ./ d.original_nnei
    gr1 = gr[1:axis, :, :]
    desc = reshape(batched_mul(gr1, batched_transpose(gr)), axis * ng, nat)
    d.concat_output_tebd && (desc = vcat(desc, tebd[:, ctx.types]))

    function dpa1_back(Δ)
        # The type embedding part of the descriptor does not depend on D.
        Δout = reshape(ChainRulesCore.unthunk(Δ)[1:(axis * ng), :], axis, ng, nat)
        # desc = gr1 grᵀ and gr = G Rᵀ / original_nnei, as in se_e2_a.
        Δgr = batched_mul(batched_transpose(Δout), gr1)
        view(Δgr, 1:axis, :, :) .+= batched_mul(Δout, gr)
        Δgr ./= d.original_nnei
        ΔG = batched_mul(Δgr, R)
        ΔR = batched_mul(batched_transpose(Δgr), G)
        Δsw, Δdirs = zeros_like(D, T, nnei, nat), zeros_like(D, T, 3, nnei, nat)
        for back in Iterators.reverse(attention_backs)
            ΔG = back(ΔG, Δdirs, Δsw)
        end
        embedding_back(ΔG, ΔR, Δsw)
        slot_directions_pullback!(ΔR, Δdirs, R, d.dir_floor)
        ΔD = env_matrix_pullback(ΔR ./ dstd, D, ctx.mask, d.rcut_smth, d.rcut; protection=d.protection)
        return switch_pullback!(ΔD, Δsw, D, ctx.mask, d.rcut_smth, d.rcut)
    end
    return desc, dpa1_back
end

function neighbor_embedding_pullback(d::DescrptDPA1, R::AbstractArray{T, 3}, sw, tebd, ctx, ps) where {T}
    nnei, nat = size(R, 2), size(R, 3)
    s = reshape(R[1:1, :, :], 1, nnei * nat)
    if d.concat
        g, back = net_with_pullback(d.embedding, concat_input(d, s, tebd, ctx), ps.embedding)
        function concat_back(ΔG, ΔR, Δsw)
            Δinput, _ = back(reshape(ΔG, size(g, 1), :))
            view(ΔR, 1, :, :) .+= reshape(view(Δinput, 1, :), nnei, nat)
            return nothing
        end
        return reshape(g, :, nnei, nat), concat_back
    end
    g, back = net_with_pullback(d.embedding, s, ps.embedding)
    h = strip_types(d, tebd, ctx, ps)
    hs = d.smooth ? h .* reshape(sw, 1, :) : h
    function strip_back(ΔG, ΔR, Δsw)
        ΔG2 = reshape(ΔG, size(g, 1), :)
        Δs, _ = back(ΔG2 .* (hs .+ 1))
        view(ΔR, 1, :, :) .+= reshape(Δs, nnei, nat)
        d.smooth && (Δsw .+= reshape(sum(ΔG2 .* g .* h; dims=1), nnei, nat))
        return nothing
    end
    return reshape(g .* hs .+ g, :, nnei, nat), strip_back
end

function attention_pullback(a::GatedAttention, G::AbstractArray{T, 3}, mask, dirs, sw, p) where {T}
    ng, nnei, nat = size(G)
    h = a.hidden
    X = reshape(G, ng, :)
    qkv, in_back = ChainRulesCore.rrule(layer_forward, a.in_proj, X, p.in_proj)
    qkv3 = reshape(qkv, :, nnei, nat)
    q, k, v = qkv3[1:h, :, :], qkv3[(h + 1):(2h), :, :], qkv3[(2h + 1):(3h), :, :]
    if a.normalize
        # Norms after the floor, and whether each vector is above it.
        floor = T(a.norm_floor)
        (nq, pq), (nk, pk), (nv, pv) = map((q, k, v)) do x
            n2 = sum(abs2, x; dims=1)
            sqrt.(max.(n2, floor)), n2 .> floor
        end
        q, k, v = q ./ nq, k ./ nk, v ./ nv
    end
    scale = T(a.scaling)
    L = batched_mul(batched_transpose(k), q .* scale)      # keys × queries
    query_mask = reshape(mask, 1, nnei, nat)
    if a.smooth
        S = reshape(sw, nnei, 1, nat) .* reshape(sw, 1, nnei, nat)
        logits = (L .+ T(20)) .* S .- T(20)
    else
        logits = L .- (1 .- reshape(mask, nnei, 1, nat)) .* floatmax(T)
    end
    P = NNlib.softmax(logits; dims=1)
    weights = P .* query_mask
    a.smooth && (weights = weights .* S)
    a.dotr && (C = batched_mul(batched_transpose(dirs), dirs); weights = weights .* C)
    O = batched_mul(v, weights)
    out, out_back = ChainRulesCore.rrule(layer_forward, a.out_proj, reshape(O, h, :), p.out_proj)
    Y = X .+ out
    xc = Y .- sum(Y; dims=1) ./ ng
    sigma = sqrt.(sum(abs2, xc; dims=1) ./ ng .+ T(a.ln_eps))
    xhat = xc ./ sigma
    Z = xhat .* p.ln_weight .+ p.ln_bias

    function attention_back(ΔZ, Δdirs, Δsw)
        Δxhat = reshape(ΔZ, ng, :) .* p.ln_weight
        ΔY = (Δxhat .- sum(Δxhat; dims=1) ./ ng .- xhat .* (sum(Δxhat .* xhat; dims=1) ./ ng)) ./ sigma
        ΔO = reshape(out_back(ΔY)[3], h, nnei, nat)
        Δweights = batched_mul(batched_transpose(v), ΔO)
        Δv = batched_mul(ΔO, batched_transpose(weights))
        # weights = P .* query_mask (.* S) (.* C)
        ΔP = Δweights .* query_mask
        a.smooth && (ΔP = ΔP .* S)
        a.dotr && (ΔP = ΔP .* C)
        Δlogits = P .* (ΔP .- sum(P .* ΔP; dims=1))
        if a.smooth
            ΔS = Δweights .* P .* query_mask .* (a.dotr ? C : one(T)) .+ Δlogits .* (L .+ T(20))
            ΔL = Δlogits .* S
            # S[j, i] = sw[j] sw[i]
            Δsw .+= dropdims(sum(ΔS .* reshape(sw, 1, nnei, nat); dims=2); dims=2) .+
                    dropdims(sum(ΔS .* reshape(sw, nnei, 1, nat); dims=1); dims=1)
        else
            ΔL = Δlogits
        end
        if a.dotr
            ΔC = Δweights .* P .* query_mask .* (a.smooth ? S : one(T))
            Δdirs .+= batched_mul(dirs, ΔC .+ permutedims(ΔC, (2, 1, 3)))
        end
        Δq = batched_mul(k, ΔL) .* scale
        Δk = batched_mul(q .* scale, permutedims(ΔL, (2, 1, 3)))
        if a.normalize
            # Above the floor x / |x|, whose derivative projects out x's direction;
            # below it x / sqrt(floor).
            Δq = (Δq .- pq .* q .* sum(q .* Δq; dims=1)) ./ nq
            Δk = (Δk .- pk .* k .* sum(k .* Δk; dims=1)) ./ nk
            Δv = (Δv .- pv .* v .* sum(v .* Δv; dims=1)) ./ nv
        end
        Δqkv = zeros_like(qkv3, T, size(qkv3))
        Δqkv[1:h, :, :] .= Δq
        Δqkv[(h + 1):(2h), :, :] .= Δk
        Δqkv[(2h + 1):(3h), :, :] .= Δv
        ΔX = ΔY .+ in_back(reshape(Δqkv, :, nnei * nat))[3]
        return reshape(ΔX, ng, nnei, nat)
    end
    return reshape(Z, ng, nnei, nat), attention_back
end

# Adds the gradient through slot_directions to ΔR.
function slot_directions_pullback!(ΔR::Array{T, 3}, Δdirs::Array{T, 3}, R::Array{T, 3}, floor) where {T}
    floor, nmin = T(floor), sqrt(T(floor))
    @inbounds for i in axes(R, 3), k in axes(R, 2)
        x, y, z = R[2, k, i], R[3, k, i], R[4, k, i]
        gx, gy, gz = Δdirs[1, k, i], Δdirs[2, k, i], Δdirs[3, k, i]
        n2 = x^2 + y^2 + z^2
        if n2 > floor
            n = sqrt(n2)
            c = (x * gx + y * gy + z * gz) / n2
            ΔR[2, k, i] += (gx - x * c) / n
            ΔR[3, k, i] += (gy - y * c) / n
            ΔR[4, k, i] += (gz - z * c) / n
        else
            ΔR[2, k, i] += gx / nmin
            ΔR[3, k, i] += gy / nmin
            ΔR[4, k, i] += gz / nmin
        end
    end
    return ΔR
end

# Device arrays: the same as a broadcast.
function slot_directions_pullback!(ΔR::AbstractArray{T, 3}, Δdirs::AbstractArray{T, 3}, R::AbstractArray{T, 3},
                                   floor) where {T}
    u, g = R[2:4, :, :], Δdirs
    n2 = sum(abs2, u; dims=1)
    above = n2 .> T(floor)
    n = sqrt.(ifelse.(above, n2, T(floor)))
    c = ifelse.(above, sum(u .* g; dims=1) ./ n2, zero(T))
    view(ΔR, 2:4, :, :) .+= (g .- u .* c) ./ n
    return ΔR
end

# Adds the gradient through switch_weights to ΔD (for the slots of Δsw, the first of D's).
function switch_pullback!(ΔD::Array{T, 3}, Δsw::Matrix{T}, D::Array{T, 3}, mask, rcut_smth, rcut;
                         exp_switch::Bool=false) where {T}
    @inbounds for i in axes(Δsw, 2), k in axes(Δsw, 1)
        (iszero(mask[k, i]) || iszero(Δsw[k, i])) && continue
        x, y, z = D[1, k, i], D[2, k, i], D[3, k, i]
        r = sqrt(x^2 + y^2 + z^2)
        c = Δsw[k, i] * last(switch_weight_and_derivative(r, rcut_smth, rcut, exp_switch)) / r
        ΔD[1, k, i] += c * x
        ΔD[2, k, i] += c * y
        ΔD[3, k, i] += c * z
    end
    return ΔD
end

# Device arrays: the same as a broadcast, over the slots of Δsw (the first ones of D).
function switch_pullback!(ΔD::AbstractArray{T, 3}, Δsw::AbstractMatrix{T}, D::AbstractArray{T, 3}, mask, rcut_smth,
                          rcut; exp_switch::Bool=false) where {T}
    n = size(Δsw, 1)
    Dn = D[:, 1:n, :]
    r = sqrt.(sum(abs2, Dn; dims=1))
    c = reshape(Δsw .* (mask .> 0), 1, size(Δsw)...) .* last.(switch_weight_and_derivative.(r, rcut_smth, rcut, exp_switch))
    view(ΔD, :, 1:n, :) .+= ifelse.(r .> 0, c ./ r, zero(T)) .* Dn
    return ΔD
end

function build_attention_layer(data::AbstractDict, ::Type{T}; norm_floor=0.0) where {T}
    layer = data["attention_layer"]
    get(layer, "num_heads", 1) == 1 ||
        throw(ArgumentError("DPA-1 attention with more than one head is not supported"))
    in_proj, in_ps = build_layer(layer["in_proj"], T)
    out_proj, out_ps = build_layer(layer["out_proj"], T)
    (in_proj.activation === identity && out_proj.activation === identity) ||
        throw(ArgumentError("DPA-1 attention projections must be linear"))
    hidden = Int(layer["hidden_dim"])
    in_proj.out_dims >= 3 * hidden ||
        throw(ArgumentError("attention input projection is narrower than 3 × hidden_dim"))
    temperature = layer["temperature"]
    scaling = temperature === nothing ? (hidden * layer["scaling_factor"])^(-0.5) : Float64(temperature)
    norm = data["attn_layer_norm"]
    ng = in_proj.in_dims
    w, b = norm["@variables"]["w"], norm["@variables"]["b"]
    a = GatedAttention(hidden, scaling, Bool(layer["normalize"]), Bool(layer["dotr"]),
                       Bool(layer["smooth"]), Float64(norm["eps"]), Float64(norm_floor), in_proj, out_proj)
    ps = (; in_proj=in_ps, out_proj=out_ps,
            ln_weight=w === nothing ? ones(T, ng) : Vector{T}(vec(w)),
            ln_bias=b === nothing ? zeros(T, ng) : Vector{T}(vec(b)))
    return a, ps
end

function single_network(data::AbstractDict, ::Type{T}) where {T}
    nets, ps = build_collection(data, T)
    length(nets) == 1 || throw(ArgumentError("expected one embedding network, found $(length(nets))"))
    return only(nets), only(ps)
end

# deepmd-kit's TensorFlow se_atten, whose tree from read_pb has `"tensorflow" => true`, gives
# empty neighbor slots a zero type embedding and floors squared norms at 1e-12. (Its
# neighbors, of mixed types, are selected as in the other backends.)
function build_dpa1(data::AbstractDict, ntypes::Integer, ::Type{T}; tensorflow::Bool=false) where {T}
    kind = data["type"]
    tf = tensorflow || Bool(get(data, "tensorflow", false))
    tf && !isempty(data["exclude_types"]) &&
        throw(ArgumentError("TensorFlow $kind models with exclude_types are not supported yet"))
    data["spin"] === nothing || throw(ArgumentError("spin models are not supported"))
    get(data["env_mat"], "use_exp_switch", false) &&
        throw(ArgumentError("the exponential switch function is not supported yet"))
    get(data, "use_econf_tebd", false) &&
        throw(ArgumentError("type embeddings from electronic configurations (use_econf_tebd) are not supported yet"))
    get(data, "lmax", 1) == 1 || throw(ArgumentError("DPA-1 with lmax > 1 is not supported yet"))
    mode = get(data, "tebd_input_mode", kind == "se_atten_v2" ? "strip" : "concat")
    mode in ("concat", "strip") || throw(ArgumentError("unknown tebd_input_mode \"$mode\""))
    tf && mode == "strip" && throw(ArgumentError("TensorFlow $kind models in strip mode are not supported yet"))
    tebd_net, tebd_ps = build_net(data["type_embedding"]["embedding"], T)
    net, net_ps = single_network(tabulated_collection(data["embeddings"], get(data, "compress", nothing)), T)
    strip, strip_ps = mode == "strip" ? single_network(data["embeddings_strip"], T) : (nothing, nothing)
    built = [build_attention_layer(l, T; norm_floor=tf ? 1e-12 : 0.0)
             for l in data["attention_layers"]["attention_layers"]]
    attention = isempty(built) ? GatedAttention{DPLayer{typeof(identity)}}[] : map(first, built)
    sel = Vector{Int}(data["sel"])
    length(sel) == 1 || throw(ArgumentError("$kind expects a single sel value, got $sel"))
    d = DescrptDPA1(Float64(data["rcut"]), Float64(data["rcut_smth"]), only(sel),
                    original_nnei(data, sel), Int(data["axis_neuron"]), Int(ntypes), mode == "concat",
                    Bool(data["type_one_side"]), Bool(get(data, "smooth_type_embedding", kind == "se_atten_v2")),
                    Bool(data["concat_output_tebd"]), Float64(data["env_protection"]),
                    tf, tf ? 1e-12 : 1e-24, exclusion_matrix(data["exclude_types"], ntypes),
                    tebd_net, net, strip, attention)
    first(tebd_net.layers).in_dims == ntypes ||
        throw(ArgumentError("the type embedding takes $(first(tebd_net.layers).in_dims) types, not $ntypes"))
    vars = data["@variables"]
    st = (; davg=Array{T, 3}(vars["davg"]), dstd=Array{T, 3}(vars["dstd"]))
    size(st.davg) == (4, d.nnei, ntypes) ||
        throw(ArgumentError("unexpected davg shape $(size(st.davg))"))
    ps = (; type_embedding=tebd_ps, embedding=net_ps, embedding_strip=strip_ps,
            attention=isempty(built) ? NamedTuple[] : map(last, built))
    return d, ps, st
end
