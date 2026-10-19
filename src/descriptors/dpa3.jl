# DPA-3: a repflow block on type embeddings, matching deepmd-kit's DPA-3
# (deepmd/dpmodel/descriptor/dpa3.py).

"""
    DescrptDPA3

The DPA-3 descriptor: the [`DescrptBlockRepflows`](@ref) block's node features, starting
from the type embedding, followed by the atom's type embedding when
`concat_output_tebd`. Its neighbors (cutoff `rcut`, `nnei` slots) have mixed types.

Each atom's descriptor depends on its neighbors' features, so the model is evaluated on
the whole structure (see [`message_passing`](@ref)).

Parameters: `type_embedding` and `repflows`. State: the block's statistics.
"""
struct DescrptDPA3{TE <: DPNet, RF <: DescrptBlockRepflows} <: LuxCore.AbstractLuxLayer
    rcut::Float64
    nnei::Int
    ntypes::Int
    n_dim::Int
    concat_output_tebd::Bool
    type_embedding::TE
    repflows::RF
end

neighbor_specs(d::DescrptDPA3) = (NeighborSpec(d.rcut, [d.nnei], true),)
message_passing(::DescrptDPA3) = true
tebd_dim(d::DescrptDPA3) = out_dims(d.type_embedding)
output_dim(d::DescrptDPA3) = d.n_dim + (d.concat_output_tebd ? tebd_dim(d) : 0)

(d::DescrptDPA3)((D, ctx), ps, st) = (descriptor_forward(d, D, ctx, ps, st), st)

# Generic array code, differentiable by any backend.
function descriptor_forward(d::DescrptDPA3, D::AbstractArray{T, 3}, ctx, ps, st) where {T}
    tebd = type_embeddings(d, ps, T)[:, ctx.types]
    b = d.repflows
    node = repflows_forward(b, tebd, D, excluded_as_padding(b, ctx), ps.repflows, per_atom(st.repflows.davg, ctx.types),
                            per_atom(st.repflows.dstd, ctx.types))
    d.concat_output_tebd || return node
    return vcat(node, tebd)
end

function build_dpa3(data::AbstractDict, ntypes::Integer, ::Type{T}; tensorflow::Bool=false) where {T}
    tensorflow && throw(ArgumentError("TensorFlow DPA-3 models are not supported"))
    get(data, "use_econf_tebd", false) &&
        throw(ArgumentError("type embeddings from electronic configurations (use_econf_tebd) are not supported yet"))
    get(data, "add_chg_spin_ebd", false) &&
        throw(ArgumentError("DPA-3 models with charge and spin embeddings are not supported yet"))
    args = data["repflow_args"]
    tebd_net, tebd_ps = build_net(data["type_embedding"]["embedding"], T)
    first(tebd_net.layers).in_dims == ntypes ||
        throw(ArgumentError("the type embedding takes $(first(tebd_net.layers).in_dims) types, not $ntypes"))
    act = activation_function(data["activation_function"])
    b, b_ps, b_st = build_repflows(args, data["repflow_variable"], ntypes, exclusion_matrix(data["exclude_types"], ntypes),
                                   data["env_protection"], act, T)
    n_dim = Int(args["n_dim"])
    out_dims(tebd_net) == n_dim || throw(ArgumentError("the type embedding width must be n_dim"))
    d = DescrptDPA3(b.rcut, b.nnei, Int(ntypes), n_dim, Bool(data["concat_output_tebd"]), tebd_net, b)
    return d, (; type_embedding=tebd_ps, repflows=b_ps), (; repflows=b_st)
end

# Hand-written derivative with respect to D for CPU arrays, used for forces.
function descriptor_pullback(d::DescrptDPA3, D::Array{T, 3}, ctx, ps, st) where {T <: CPUFloat}
    tebd = type_embeddings(d, ps, T)[:, ctx.types]
    b = d.repflows
    node, back = repflows_pullback(b, tebd, D, excluded_as_padding(b, ctx), ps.repflows,
                                   per_atom(st.repflows.davg, ctx.types), per_atom(st.repflows.dstd, ctx.types))
    desc = d.concat_output_tebd ? vcat(node, tebd) : node
    return desc, Δ -> back(ChainRulesCore.unthunk(Δ)[1:d.n_dim, :])
end
