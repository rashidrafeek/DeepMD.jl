# DPA-2: a DPA-1 block without attention (repinit), optionally a three-body block, and a
# repformer block passing messages between neighbors, matching deepmd-kit's DPA-2
# (deepmd/dpmodel/descriptor/dpa2.py).

"""
    DescrptDPA2

The DPA-2 descriptor. Its blocks share one type embedding and take their neighbors from
one list (cutoff `rcut`, `nnei` slots, mixed types): each block keeps the first slots of
it, up to its own `sel`, and of those the neighbors within its own cutoff.

- `repinit`: a [`DescrptDPA1`](@ref) without attention layers, and `three_body`, a
  [`DescrptSeTTebd`](@ref) (or `nothing`), whose outputs are concatenated;
- `g1_shape_transform`: a linear layer to the repformer width (`nothing` if the widths
  agree), plus, with `tebd_transform`, a linear map of the atom's type embedding;
- `repformers`: a [`DescrptBlockRepformers`](@ref), whose atom features are the descriptor,
  followed by the atom's type embedding when `concat_output_tebd`.

Each atom's descriptor depends on its neighbors' features, so the model is evaluated on
the whole structure (see [`message_passing`](@ref)).

Parameters: `type_embedding`, `repinit`, `three_body`, `g1_shape_transform`,
`tebd_transform` and `repformers`. State: the blocks' statistics.
"""
struct DescrptDPA2{TE <: DPNet, RI <: DescrptDPA1, TB, GT, TT, RF <: DescrptBlockRepformers} <:
       LuxCore.AbstractLuxLayer
    rcut::Float64
    nnei::Int
    ntypes::Int
    g1_dim::Int
    concat_output_tebd::Bool
    type_embedding::TE
    repinit::RI
    three_body::TB
    g1_shape_transform::GT
    tebd_transform::TT
    repformers::RF
end

neighbor_specs(d::DescrptDPA2) = (NeighborSpec(d.rcut, [d.nnei], true),)
message_passing(::DescrptDPA2) = true
device_pullback(::DescrptDPA2) = true
tebd_dim(d::DescrptDPA2) = out_dims(d.type_embedding)
output_dim(d::DescrptDPA2) = d.g1_dim + (d.concat_output_tebd ? tebd_dim(d) : 0)

(d::DescrptDPA2)((D, ctx), ps, st) = (descriptor_forward(d, D, ctx, ps, st), st)

"""
    sub_list(D, ctx, nsel, rcut) -> (D, ctx)

The first `nsel` slots of a list sorted by distance, keeping the neighbors within `rcut`:
deepmd-kit's nested neighbor lists (`build_multiple_neighbor_list`).
"""
function sub_list(D, ctx, nsel::Integer, rcut)
    slots = 1:nsel
    mask = nested_mask(D, ctx.mask, nsel, rcut)
    return D[:, slots, :], nested_context(ctx, slots, mask)
end

function nested_mask(D::AbstractArray{T, 3}, mask, nsel, rcut) where {T}
    m = mask[1:nsel, :]
    r2 = dropdims(sum(abs2, D[:, 1:nsel, :]; dims=1); dims=1)
    return m .* (r2 .<= T(rcut)^2)
end
ChainRulesCore.@non_differentiable nested_mask(::Any, ::Any, ::Any, ::Any)

function nested_context(ctx, slots, mask)
    c = sub_context(ctx; slots)
    return with_context(c; mask, neighbor_types=ifelse.(mask .> 0, c.neighbor_types, c.padding_type))
end
ChainRulesCore.@non_differentiable nested_context(::Any, ::Any, ::Any)

# The blocks' parameters with the shared type embedding.
with_type_embedding(p, ps) = (; p..., type_embedding=ps.type_embedding)

# Generic array code, differentiable by any backend.
function descriptor_forward(d::DescrptDPA2, D::AbstractArray{T, 3}, ctx, ps, st) where {T}
    g1 = descriptor_forward(d.repinit, D, ctx, with_type_embedding(ps.repinit, ps), st.repinit)
    if d.three_body !== nothing
        D3, ctx3 = sub_list(D, ctx, d.three_body.nnei, d.three_body.rcut)
        g1 = vcat(g1, descriptor_forward(d.three_body, D3, ctx3, with_type_embedding(ps.three_body, ps), st.three_body))
    end
    d.g1_shape_transform === nothing || (g1 = layer_forward(d.g1_shape_transform, g1, ps.g1_shape_transform))
    tebd = type_embeddings(d, ps, T)[:, ctx.types]
    d.tebd_transform === nothing || (g1 = g1 .+ layer_forward(d.tebd_transform, tebd, ps.tebd_transform))
    b = d.repformers
    Dr, ctxr = sub_list(D, ctx, b.nnei, b.rcut)
    ctxr = excluded_as_padding(b, ctxr)
    g1 = repformers_forward(b, g1, Dr, ctxr, ps.repformers, per_atom(st.repformers.davg, ctx.types),
                            per_atom(st.repformers.dstd, ctx.types))
    d.concat_output_tebd || return g1
    return vcat(g1, tebd)
end

function build_dpa2(data::AbstractDict, ntypes::Integer, ::Type{T}; tensorflow::Bool=false) where {T}
    tensorflow && throw(ArgumentError("TensorFlow DPA-2 models are not supported"))
    get(data, "use_econf_tebd", false) &&
        throw(ArgumentError("type embeddings from electronic configurations (use_econf_tebd) are not supported yet"))
    get(get(data, "repinit_variable", Dict()), "compress", nothing) === nothing ||
        throw(ArgumentError("compressed DPA-2 models are not supported yet"))
    data["@version"] < 3 && throw(ArgumentError("DPA-2 models before version 3 are not supported"))
    ri, rf = data["repinit_args"], data["repformer_args"]
    for (key, block) in (("repinit_variable", ri), ("repformers_variable", rf))
        get(data[key]["env_mat"], "use_exp_switch", false) &&
            throw(ArgumentError("the exponential switch function is not supported yet"))
    end
    excluded = exclusion_matrix(data["exclude_types"], ntypes)
    protection = Float64(data["env_protection"])
    smooth = Bool(data["smooth"])
    mode = ri["tebd_input_mode"]
    mode in ("concat", "strip") || throw(ArgumentError("unknown tebd_input_mode \"$mode\""))
    tebd_net, tebd_ps = build_net(data["type_embedding"]["embedding"], T)
    first(tebd_net.layers).in_dims == ntypes ||
        throw(ArgumentError("the type embedding takes $(first(tebd_net.layers).in_dims) types, not $ntypes"))
    statistics(vars, nnei) = begin
        st = (; davg=Array{T, 3}(vars["@variables"]["davg"]), dstd=Array{T, 3}(vars["@variables"]["dstd"]))
        size(st.davg) == (4, nnei, ntypes) || throw(ArgumentError("unexpected davg shape $(size(st.davg))"))
        st
    end
    strip_network(vars) = mode == "strip" ? single_network(vars["embeddings_strip"], T) : (nothing, nothing)

    vars = data["repinit_variable"]
    nnei = Int(ri["nsel"])
    net, net_ps = single_network(vars["embeddings"], T)
    strip, strip_ps = strip_network(vars)
    repinit = DescrptDPA1(Float64(ri["rcut"]), Float64(ri["rcut_smth"]), nnei, nnei, Int(ri["axis_neuron"]),
                          Int(ntypes), mode == "concat", Bool(ri["type_one_side"]), smooth, false, protection,
                          false, 1e-24, excluded, tebd_net, net, strip, GatedAttention{DPLayer{typeof(identity)}}[])
    repinit_ps = (; embedding=net_ps, embedding_strip=strip_ps, attention=NamedTuple[])
    repinit_st = statistics(vars, nnei)

    three_body, three_ps, three_st = nothing, nothing, nothing
    if Bool(ri["use_three_body"])
        vars = data["repinit_three_body_variable"]
        nsel3 = Int(ri["three_body_sel"])
        net, net_ps = single_network(vars["embeddings"], T)
        strip, strip_ps = strip_network(vars)
        three_body = DescrptSeTTebd(Float64(ri["three_body_rcut"]), Float64(ri["three_body_rcut_smth"]), nsel3,
                                    Int(ntypes), mode == "concat", smooth, false, protection, excluded, tebd_net,
                                    net, strip)
        three_ps = (; embedding=net_ps, embedding_strip=strip_ps)
        three_st = statistics(vars, nsel3)
    end
    repformers, rf_ps, rf_st = build_repformers(rf, data["repformers_variable"], ntypes, excluded, protection, T)
    width = output_dim(repinit) + (three_body === nothing ? 0 : output_dim(three_body))
    g1 = Int(rf["g1_dim"])
    shape, shape_ps = width == g1 ? (nothing, nothing) : linear_layer(data["g1_shape_tranform"], T)
    tebd_transform, tt_ps = Bool(data["add_tebd_to_repinit_out"]) ? linear_layer(data["tebd_transform"], T) :
                            (nothing, nothing)
    d = DescrptDPA2(repinit.rcut, nnei, Int(ntypes), g1, Bool(data["concat_output_tebd"]), tebd_net, repinit,
                    three_body, shape, tebd_transform, repformers)
    (repformers.rcut <= repinit.rcut && repformers.nnei <= nnei &&
     (three_body === nothing || (three_body.rcut <= repinit.rcut && three_body.nnei <= nnei))) ||
        throw(ArgumentError("the repformer and three-body neighbors must be among repinit's"))
    ps = (; type_embedding=tebd_ps, repinit=repinit_ps, three_body=three_ps, g1_shape_transform=shape_ps,
            tebd_transform=tt_ps, repformers=rf_ps)
    return d, ps, (; repinit=repinit_st, three_body=three_st, repformers=rf_st)
end

# Hand-written derivative with respect to D for CPU and device arrays, used for forces.
# With `gradient = false`, the descriptor alone (see `descriptor_values`).
function descriptor_pullback(d::DescrptDPA2, D::AbstractArray{T, 3}, ctx, ps, st;
                             gradient::Bool=true) where {T <: CPUFloat}
    g1, repinit_back = chunked_pullback(d.repinit, D, ctx, with_type_embedding(ps.repinit, ps), st.repinit)
    nrep = size(g1, 1)
    if d.three_body !== nothing
        D3, ctx3 = sub_list(D, ctx, d.three_body.nnei, d.three_body.rcut)
        g3, three_back = chunked_pullback(d.three_body, D3, ctx3, with_type_embedding(ps.three_body, ps), st.three_body)
        g1 = vcat(g1, g3)
    end
    shape_back = nothing
    d.g1_shape_transform === nothing ||
        ((g1, shape_back) = ChainRulesCore.rrule(layer_forward, d.g1_shape_transform, g1, ps.g1_shape_transform))
    tebd = type_embeddings(d, ps, T)[:, ctx.types]
    d.tebd_transform === nothing || (g1 = g1 .+ layer_forward(d.tebd_transform, tebd, ps.tebd_transform))
    b = d.repformers
    Dr, ctxr = sub_list(D, ctx, b.nnei, b.rcut)
    g1, repformers_back = repformers_pullback(b, g1, Dr, excluded_as_padding(b, ctxr), ps.repformers,
                                              per_atom(st.repformers.davg, ctx.types),
                                              per_atom(st.repformers.dstd, ctx.types); gradient)
    desc = d.concat_output_tebd ? vcat(g1, tebd) : g1
    gradient || return desc, nothing
    function dpa2_back(Δ)
        Δg1, ΔDr = repformers_back(ChainRulesCore.unthunk(Δ)[1:d.g1_dim, :])
        shape_back === nothing || (Δg1 = shape_back(Δg1)[3])
        ΔD = repinit_back(Δg1[1:nrep, :])
        d.three_body === nothing || (view(ΔD, :, 1:d.three_body.nnei, :) .+= three_back(Δg1[(nrep + 1):end, :]))
        view(ΔD, :, 1:b.nnei, :) .+= ΔDr
        return ΔD
    end
    return desc, dpa2_back
end

descriptor_values(d::DescrptDPA2, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st) =
    first(descriptor_pullback(d, D, ctx, ps, st; gradient=false))
