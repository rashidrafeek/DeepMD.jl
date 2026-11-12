# DPA-3: a repflow block on type embeddings, matching deepmd-kit's DPA-3
# (deepmd/dpmodel/descriptor/dpa3.py).

"""
    DescrptDPA3

The DPA-3 descriptor: the [`DescrptBlockRepflows`](@ref) block's node features, starting
from the type embedding (plus, with `charge_spin`, the structure's charge and spin
embedding), followed by those initial features when `concat_output_tebd`. Its neighbors
(cutoff `rcut`, `nnei` slots) have mixed types.

Each atom's descriptor depends on its neighbors' features, so the model is evaluated on
the whole structure (see [`message_passing`](@ref)).

Parameters: `type_embedding`, `repflows` and `charge_spin`. State: the block's statistics.
"""
struct DescrptDPA3{TE <: DPNet, RF <: DescrptBlockRepflows, CS} <: LuxCore.AbstractLuxLayer
    rcut::Float64
    nnei::Int
    ntypes::Int
    n_dim::Int
    concat_output_tebd::Bool
    type_embedding::TE
    repflows::RF
    charge_spin::CS
end

"""
    ChargeSpinEmbedding

DPA-3's embedding of a structure's total charge and spin multiplicity
(`add_chg_spin_ebd`), added to every atom's type embedding: the embeddings of the charge
and of the multiplicity, each a row of a table, concatenated and passed through a linear
layer with the descriptor's activation. The charge table's rows are the charges from
-rows/2; the multiplicity table's start from 0. `default` is the model's
`default_chg_spin`, used when a call gives none.
"""
struct ChargeSpinEmbedding{C <: DPNet, S <: DPNet, L <: DPLayer}
    charge::C
    spin::S
    mix::L
    default::Union{Nothing, Tuple{Int, Int}}
end

table_rows(net::DPNet) = first(net.layers).in_dims

# The (charge, multiplicity) of a call, or the model's default, checked against the tables.
function charge_spin_input(c::ChargeSpinEmbedding, charge_spin)
    cs = charge_spin === nothing ? c.default : charge_spin
    cs === nothing && throw(ArgumentError("the model takes the total charge and spin multiplicity; " *
                                          "pass charge_spin = (charge, multiplicity)"))
    length(cs) == 2 || throw(DimensionMismatch("charge_spin must be (charge, multiplicity), not $(length(cs)) values"))
    q, m = cs
    lo, hi = -(table_rows(c.charge) ÷ 2), table_rows(c.charge) - table_rows(c.charge) ÷ 2
    isinteger(q) && lo <= q < hi || throw(ArgumentError("the charge must be an integer in [$lo, $hi), not $q"))
    isinteger(m) && 0 <= m < table_rows(c.spin) ||
        throw(ArgumentError("the multiplicity must be an integer in [0, $(table_rows(c.spin))), not $m"))
    return (Int(q), Int(m))
end
charge_spin_input(::Nothing, charge_spin) =
    charge_spin === nothing ? nothing : throw(ArgumentError("the model takes no charge and spin"))
ChainRulesCore.@non_differentiable charge_spin_input(::Any, ::Any)

one_hot(k, n, ::Type{T}) where {T} = T[i == k for i in 1:n, _ in 1:1]
ChainRulesCore.@non_differentiable one_hot(::Any, ::Any, ::Any)

# The embedding added to every atom's type embedding (a column).
function charge_spin_features(c::ChargeSpinEmbedding, (q, m), ps, ::Type{T}) where {T}
    w = first(ps.charge).weight
    charge = first(c.charge(on_device_of(w, one_hot(q + table_rows(c.charge) ÷ 2 + 1, table_rows(c.charge), T)),
                            ps.charge, NamedTuple()))
    spin = first(c.spin(on_device_of(w, one_hot(m + 1, table_rows(c.spin), T)), ps.spin, NamedTuple()))
    return dense(c.mix, vcat(charge, spin), ps.mix)
end

function build_charge_spin(data::AbstractDict, act, ::Type{T}) where {T}
    get(data, "add_chg_spin_ebd", false) || return nothing, nothing
    charge, charge_ps = build_net(data["chg_embedding"]["embedding"], T)
    spin, spin_ps = build_net(data["spin_embedding"]["embedding"], T)
    mix, mix_ps = linear_layer(data["mix_cs_mlp"], T; activation=act)
    default = get(data, "default_chg_spin", nothing)
    c = ChargeSpinEmbedding(charge, spin, mix, default === nothing ? nothing : Tuple(Int.(default)))
    return c, (; charge=charge_ps, spin=spin_ps, mix=mix_ps)
end

charge_spin_embedding(d::DescrptDPA3) = d.charge_spin

neighbor_specs(d::DescrptDPA3) = (NeighborSpec(d.rcut, [d.nnei], true),)
message_passing(::DescrptDPA3) = true
device_pullback(::DescrptDPA3) = true
tebd_dim(d::DescrptDPA3) = out_dims(d.type_embedding)
output_dim(d::DescrptDPA3) = d.n_dim + (d.concat_output_tebd ? tebd_dim(d) : 0)

(d::DescrptDPA3)((D, ctx), ps, st) = (descriptor_forward(d, D, ctx, ps, st), st)

# The nodes' initial features: their type embeddings, plus the charge and spin embedding.
function initial_nodes(d::DescrptDPA3, ctx, ps, ::Type{T}) where {T}
    tebd = type_embeddings(d, ps, T)[:, ctx.types]
    d.charge_spin === nothing && return tebd
    cs = charge_spin_input(d.charge_spin, ctx.charge_spin)
    return tebd .+ charge_spin_features(d.charge_spin, cs, ps.charge_spin, T)
end

# Generic array code, differentiable by any backend.
function descriptor_forward(d::DescrptDPA3, D::AbstractArray{T, 3}, ctx, ps, st) where {T}
    tebd = initial_nodes(d, ctx, ps, T)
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
    args = data["repflow_args"]
    tebd_net, tebd_ps = build_net(data["type_embedding"]["embedding"], T)
    first(tebd_net.layers).in_dims == ntypes ||
        throw(ArgumentError("the type embedding takes $(first(tebd_net.layers).in_dims) types, not $ntypes"))
    act = activation_function(data["activation_function"])
    b, b_ps, b_st = build_repflows(args, data["repflow_variable"], ntypes, exclusion_matrix(data["exclude_types"], ntypes),
                                   data["env_protection"], act, T)
    n_dim = Int(args["n_dim"])
    out_dims(tebd_net) == n_dim || throw(ArgumentError("the type embedding width must be n_dim"))
    cs, cs_ps = build_charge_spin(data, act, T)
    d = DescrptDPA3(b.rcut, b.nnei, Int(ntypes), n_dim, Bool(data["concat_output_tebd"]), tebd_net, b, cs)
    return d, (; type_embedding=tebd_ps, repflows=b_ps, charge_spin=cs_ps), (; repflows=b_st)
end

# Hand-written derivative with respect to D for CPU and device arrays, used for forces.
# With `gradient = false`, the descriptor alone (see `descriptor_values`).
function descriptor_pullback(d::DescrptDPA3, D::AbstractArray{T, 3}, ctx, ps, st;
                             gradient::Bool=true) where {T <: CPUFloat}
    tebd = initial_nodes(d, ctx, ps, T)
    b = d.repflows
    node, back = repflows_pullback(b, tebd, D, excluded_as_padding(b, ctx), ps.repflows,
                                   per_atom(st.repflows.davg, ctx.types), per_atom(st.repflows.dstd, ctx.types);
                                   gradient)
    desc = d.concat_output_tebd ? vcat(node, tebd) : node
    gradient || return desc, nothing
    return desc, Δ -> back(ChainRulesCore.unthunk(Δ)[1:d.n_dim, :])
end

descriptor_values(d::DescrptDPA3, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st) =
    first(descriptor_pullback(d, D, ctx, ps, st; gradient=false))
