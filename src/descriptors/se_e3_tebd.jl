# se_e3_tebd: the three-body embedding descriptor with type embeddings, matching
# deepmd-kit's se_e3_tebd (deepmd/dpmodel/descriptor/se_t_tebd.py).

"""
    DescrptSeTTebd

The se_e3_tebd descriptor. As in se_e3, each pair of neighbor slots `(j, k)` has the
angular value `θⱼₖ = r[j] ⋅ r[k]` from the last three components of the normalized
environment matrix `R` (4 × nnei, neighbors of mixed types), and the descriptor is
`Σⱼₖ θⱼₖ g(θⱼₖ) / nnei²`, followed by the atom's own type embedding when
`concat_output_tebd`. One network embeds every pair:

- `concat` mode: `g` is the network on `[θ; t_j; t_k]`, with `t` the neighbors' type
  embeddings;
- strip mode: `g = g_s(θ) .* (1 .+ h)`, with `h` a second network on `[t_j; t_k]`,
  multiplied by both neighbors' switch weights when `smooth`.

Empty neighbor slots take part as in deepmd-kit: their `R` rows are `-davg ./ dstd`,
and they carry the type of the structure's first atom (`ctx.neighbor_types`). Neighbors
whose pair of types is `excluded` count as empty, except that their rows of `R` are zero.

Parameters: `type_embedding`, `embedding` and `embedding_strip` (`nothing` in concat
mode). State: `davg` and `dstd` (4 × nnei × ntypes).
"""
struct DescrptSeTTebd{TE <: DPNet, E <: DPNet, S <: Union{Nothing, DPNet}} <: LuxCore.AbstractLuxLayer
    rcut::Float64
    rcut_smth::Float64
    nnei::Int
    ntypes::Int
    concat::Bool
    smooth::Bool
    concat_output_tebd::Bool
    protection::Float64
    excluded::Matrix{Bool}
    type_embedding::TE
    embedding::E
    embedding_strip::S
end

neighbor_specs(d::DescrptSeTTebd) = (NeighborSpec(d.rcut, [d.nnei], true),)
tebd_dim(d::DescrptSeTTebd) = out_dims(d.type_embedding)
output_dim(d::DescrptSeTTebd) = out_dims(d.embedding) + (d.concat_output_tebd ? tebd_dim(d) : 0)
max_width(d::DescrptSeTTebd) = max(max_width(d.embedding), 1 + 2 * tebd_dim(d))
values_per_atom(d::DescrptSeTTebd) = d.nnei^2 * max_width(d)

function LuxCore.initialparameters(rng::AbstractRNG, d::DescrptSeTTebd)
    init(net) = net === nothing ? nothing : LuxCore.initialparameters(rng, net)
    return (; type_embedding=init(d.type_embedding), embedding=init(d.embedding),
              embedding_strip=init(d.embedding_strip))
end
LuxCore.initialstates(::AbstractRNG, d::DescrptSeTTebd) =
    (; davg=zeros(4, d.nnei, d.ntypes), dstd=ones(4, d.nnei, d.ntypes))

(d::DescrptSeTTebd)((D, ctx), ps, st) = (descriptor_forward(d, D, ctx, ps, st), st)

function descriptor_forward(d::DescrptSeTTebd, D, ctx, ps, st)
    return se_t_tebd_forward(d, D, excluded_as_padding(d, ctx), ps, per_atom(st.davg, ctx.types),
                             per_atom(st.dstd, ctx.types))
end

device_pullback(::DescrptSeTTebd) = true

function descriptor_pullback(d::DescrptSeTTebd, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st)
    return se_t_tebd_pullback(d, D, excluded_as_padding(d, ctx), ps, per_atom(st.davg, ctx.types),
                              per_atom(st.dstd, ctx.types))
end

# The networks' type inputs for every pair of slots (j, k): in concat mode
# [t_j; t_k] (2 tebd_dim × nnei² × natoms), in strip mode h(t_j, t_k) (ng × nnei² × natoms).
function pair_type_inputs(d::DescrptSeTTebd, tebd, ctx, ps)
    nnei, nat = size(ctx.mask)
    tj = repeat(reshape(ctx.neighbor_types, nnei, 1, nat), 1, nnei, 1)
    tk = repeat(reshape(ctx.neighbor_types, 1, nnei, nat), nnei, 1, 1)
    d.concat && return vcat(tebd[:, vec(tj)], tebd[:, vec(tk)])
    nt = d.ntypes
    pairs = vcat(tebd[:, repeat(1:nt; outer=nt)], tebd[:, repeat(1:nt; inner=nt)])
    table = first(d.embedding_strip(pairs, ps.embedding_strip, NamedTuple()))   # (ti, tj) at ti + nt (tj - 1)
    return table[:, vec(tj) .+ nt .* (vec(tk) .- 1)]
end

# Generic array code, differentiable by any backend; davg and dstd are per atom here.
function se_t_tebd_forward(d::DescrptSeTTebd, D::AbstractArray{T, 3}, ctx, ps, davg, dstd) where {T}
    nnei, nat = size(D, 2), size(D, 3)
    R = normalized_dpa1_env(d, D, ctx, davg, dstd)
    tebd = type_embeddings(d, ps, T)
    θ = angles(R, 1:nnei, 1:nnei)                          # nnei × nnei × natoms
    s = reshape(θ, 1, :)
    types = pair_type_inputs(d, tebd, ctx, ps)
    if d.concat
        g = first(d.embedding(vcat(s, types), ps.embedding, NamedTuple()))
    else
        gs = first(d.embedding(s, ps.embedding, NamedTuple()))
        if d.smooth
            sw = switch_weights(D, ctx.mask, d.rcut_smth, d.rcut)
            types = types .* reshape(reshape(sw, nnei, 1, nat) .* reshape(sw, 1, nnei, nat), 1, :)
        end
        g = gs .* types .+ gs
    end
    ng = size(g, 1)
    desc = reshape(batched_mul(reshape(g, ng, nnei^2, nat), reshape(θ, nnei^2, 1, nat)), ng, nat) ./ nnei^2
    d.concat_output_tebd || return desc
    return vcat(desc, tebd[:, ctx.types])
end

# Hand-written derivative with respect to D for CPU and device arrays, used for forces.
function se_t_tebd_pullback(d::DescrptSeTTebd, D::AbstractArray{T, 3}, ctx, ps, davg, dstd) where {T <: CPUFloat}
    nnei, nat = size(D, 2), size(D, 3)
    npair = nnei^2
    R = normalized_dpa1_env(d, D, ctx, davg, dstd)
    tebd = type_embeddings(d, ps, T)
    r = R[2:4, :, :]
    θ = batched_mul(batched_transpose(r), r)
    θq = reshape(θ, npair, 1, nat)
    types = pair_type_inputs(d, tebd, ctx, ps)
    sw = switch_weights(D, ctx.mask, d.rcut_smth, d.rcut)
    if d.concat
        g, back = net_with_pullback(d.embedding, vcat(reshape(θ, 1, :), types), ps.embedding)
        gs = h = nothing
    else
        gs, back = net_with_pullback(d.embedding, reshape(θ, 1, :), ps.embedding)
        h = d.smooth ? types .* reshape(reshape(sw, nnei, 1, nat) .* reshape(sw, 1, nnei, nat), 1, :) : types
        g = gs .* h .+ gs
    end
    ng = size(g, 1)
    g3 = reshape(g, ng, npair, nat)
    desc = reshape(batched_mul(g3, θq), ng, nat) ./ npair
    d.concat_output_tebd && (desc = vcat(desc, tebd[:, ctx.types]))

    function se_t_tebd_back(Δ)
        # The type embedding part of the descriptor does not depend on D.
        Δo = reshape(ChainRulesCore.unthunk(Δ)[1:ng, :] ./ npair, ng, 1, nat)
        # Σ θ g: Δg = Δo θᵀ, and Δθ = Δoᵀ g plus the network input's gradient.
        Δg = reshape(batched_mul(Δo, batched_transpose(θq)), ng, :)
        Δθ = vec(batched_mul(batched_transpose(Δo), g3))
        Δsw = zeros_like(D, T, nnei, nat)
        if d.concat
            Δθ .+= view(first(back(Δg)), 1, :)
        else
            # g = gs (1 + h): Δgs = Δg (1 + h), Δh = Δg gs.
            Δθ .+= vec(first(back(Δg .* (1 .+ h))))
            if d.smooth
                # h = types sw_j sw_k
                Δt = reshape(sum(Δg .* gs .* types; dims=1), nnei, nnei, nat)
                Δsw .= dropdims(sum(Δt .* reshape(sw, 1, nnei, nat); dims=2); dims=2) .+
                       dropdims(sum(Δt .* reshape(sw, nnei, 1, nat); dims=1); dims=1)
            end
        end
        # θ = rᵀ r: Δr = r (Δθ + Δθᵀ).
        Δθ3 = reshape(Δθ, nnei, nnei, nat)
        ΔR = zeros_like(D, T, 4, nnei, nat)
        ΔR[2:4, :, :] .= batched_mul(r, Δθ3 .+ permutedims(Δθ3, (2, 1, 3)))
        ΔD = env_matrix_pullback(excluded_rows(ΔR, ctx.keep) ./ dstd, D, ctx.mask, d.rcut_smth, d.rcut;
                                 protection=d.protection)
        return switch_pullback!(ΔD, Δsw, D, ctx.mask, d.rcut_smth, d.rcut)
    end
    return desc, se_t_tebd_back
end

function build_se_e3_tebd(data::AbstractDict, ntypes::Integer, ::Type{T}; tensorflow::Bool=false) where {T}
    get(data, "use_econf_tebd", false) &&
        throw(ArgumentError("type embeddings from electronic configurations (use_econf_tebd) are not supported yet"))
    get(data, "compress", nothing) === nothing ||
        throw(ArgumentError("compressed se_e3_tebd models are not supported yet"))
    get(get(data, "env_mat", Dict()), "use_exp_switch", false) &&
        throw(ArgumentError("the exponential switch function is not supported yet"))
    mode = get(data, "tebd_input_mode", "concat")
    mode in ("concat", "strip") || throw(ArgumentError("unknown tebd_input_mode \"$mode\""))
    tebd_net, tebd_ps = build_net(data["type_embedding"]["embedding"], T)
    first(tebd_net.layers).in_dims == ntypes ||
        throw(ArgumentError("the type embedding takes $(first(tebd_net.layers).in_dims) types, not $ntypes"))
    net, net_ps = single_network(data["embeddings"], T)
    strip, strip_ps = mode == "strip" ? single_network(data["embeddings_strip"], T) : (nothing, nothing)
    sel = vcat(data["sel"])
    length(sel) == 1 || throw(ArgumentError("se_e3_tebd expects a single sel value, got $sel"))
    d = DescrptSeTTebd(Float64(data["rcut"]), Float64(data["rcut_smth"]), Int(only(sel)), Int(ntypes),
                       mode == "concat", Bool(get(data, "smooth", true)), Bool(get(data, "concat_output_tebd", true)),
                       Float64(data["env_protection"]), exclusion_matrix(data["exclude_types"], ntypes),
                       tebd_net, net, strip)
    first(net.layers).in_dims == (d.concat ? 1 + 2 * tebd_dim(d) : 1) ||
        throw(ArgumentError("the se_e3_tebd embedding network takes $(first(net.layers).in_dims) inputs"))
    vars = data["@variables"]
    st = (; davg=Array{T, 3}(vars["davg"]), dstd=Array{T, 3}(vars["dstd"]))
    size(st.davg) == (4, d.nnei, ntypes) || throw(ArgumentError("unexpected davg shape $(size(st.davg))"))
    return d, (; type_embedding=tebd_ps, embedding=net_ps, embedding_strip=strip_ps), st
end
