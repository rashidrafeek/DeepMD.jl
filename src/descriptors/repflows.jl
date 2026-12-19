# DPA-3's repflow block: layers that update node (atom), edge (pair) and angle (triplet)
# features from each other, passing node features between neighboring atoms, matching
# deepmd-kit's DescrptBlockRepflows (deepmd/dpmodel/descriptor/repflows.py).
#
# Arrays have features first: nodes are n_dim × natoms, edges e_dim × nnei × natoms and
# angles a_dim × a_sel × a_sel × natoms, for the pair of the atom's first a_sel neighbor
# slots (k, j) in that order; h2 (3 × nnei × natoms) is the normalized environment matrix
# without its first row.

"""
    RepFlowLayer

One repflow layer, as deepmd-kit's `RepFlowLayer`, with `act` deepmd-kit's activation:

- nodes from a self MLP, the symmetrized products of the edges and of the neighbors' nodes
  with h2, and the switched sum over neighbors of `act(W [nᵢ; nⱼ; eᵢⱼ])` (split into
  `n_multi_edge_message` updates);
- edges from `act(W [nᵢ; nⱼ; eᵢⱼ])` and, with `update_angle`, the switched sum over k of
  `act(W [aₖⱼ; nᵢ; eᵢₖ; eᵢⱼ])` (node and edge features compressed when
  `a_compress_rate > 0`);
- angles from `act(W [aₖⱼ; nᵢ; eᵢₖ; eᵢⱼ])`.

Each representation combines its updates by `update_style` (see [`RepformerLayer`](@ref)),
or with `sequential_update` the edges, angles and nodes are updated in turn, each from the
others' latest values. Sums over neighbors are scaled by `e_scale` (division), `sym_scale`
and `a_scale` (division): deepmd-kit's numbers of slots, or with `use_dynamic_sel` those
over `sel_reduce_factor`. The layer takes as many neighbor and angle slots as its inputs
have (see [`trim_slots`](@ref)).
"""
struct RepFlowLayer{F, NT <: NamedTuple}
    axis_neuron::Int
    update_angle::Bool
    n_multi_edge_message::Int
    a_compress::Int
    a_compress_split::Bool
    n_angle_dim::Int
    e_angle_dim::Int
    smooth_edge_update::Bool
    sequential_update::Bool
    update_style::Symbol
    e_scale::Float64
    sym_scale::Float64
    a_scale::Float64
    activation::F
    layers::NT
end

"""
    DescrptBlockRepflows

The repflow block. Edges start from the normalized environment matrix's first row (or with
`edge_init_use_dist` the distance), through `edge_embd`; angles from the cosines between
the first `a_sel` neighbors within `a_rcut`, through `angle_embd`; nodes from the type
embedding through the activation. The output is the last layer's nodes. With
`exp_switch`, the switch function is deepmd-kit's exponential one.

Neighbors whose pair of types is `excluded` count as empty slots.

Parameters: `edge_embd`, `angle_embd` and `layers`. State: `davg` and `dstd`. The layers are
vectors, not tuples, so that the compiled code does not depend on the number of layers.
"""
struct DescrptBlockRepflows{F, EE <: DPLayer, AE <: DPLayer, L <: AbstractVector}
    rcut::Float64
    rcut_smth::Float64
    nnei::Int
    a_rcut::Float64
    a_rcut_smth::Float64
    a_sel::Int
    protection::Float64
    exp_switch::Bool
    edge_init_use_dist::Bool
    excluded::Matrix{Bool}
    activation::F
    edge_embd::EE
    angle_embd::AE
    layers::L
end

# act(W [nᵢ; nⱼ; e] + b) for every edge, from the layer's blocks of columns; nⱼ is gathered
# after its product.
function edge_linear(l::DPLayer, p, node, edge, index)
    nn, ne = size(node, 1), size(edge, 1)
    nnei, nat = size(index)
    W = p.weight
    own = l.use_bias ? W[:, 1:nn] * node .+ p.bias : W[:, 1:nn] * node
    z = reshape(W[:, (2nn + 1):(2nn + ne)] * reshape(edge, ne, :), :, nnei, nat) .+ reshape(own, :, 1, nat) .+
        neighbor_features(W[:, (nn + 1):(2nn)] * node, index)
    return activate(l.activation, z)
end

# act(W [aₖⱼ; nᵢ; eᵢₖ; eᵢⱼ] + b) for every angle.
function angle_linear(l::DPLayer, p, angle, node, edge)
    na, nn, ne = size(angle, 1), size(node, 1), size(edge, 1)
    nsel, nat = size(edge, 2), size(edge, 3)
    W = p.weight
    own = l.use_bias ? W[:, (na + 1):(na + nn)] * node .+ p.bias : W[:, (na + 1):(na + nn)] * node
    z = reshape(W[:, 1:na] * reshape(angle, na, :), :, nsel, nsel, nat) .+ reshape(own, :, 1, 1, nat) .+
        reshape(W[:, (na + nn + 1):(na + nn + ne)] * reshape(edge, ne, :), :, nsel, 1, nat) .+
        reshape(W[:, (na + nn + ne + 1):end] * reshape(edge, ne, :), :, 1, nsel, nat)
    return activate(l.activation, z)
end

# The node and edge features the angle updates take: compressed, and only the angle slots'
# edges, zero beyond a_rcut.
function angle_inputs(l::RepFlowLayer, node, edge, a_mask, p)
    if l.a_compress > 0 && l.a_compress_split
        node, edge = node[1:l.n_angle_dim, :], edge[1:l.e_angle_dim, :, :]
    elseif l.a_compress > 0
        node, edge = dense(l.layers.a_compress_n, node, p.a_compress_n), dense(l.layers.a_compress_e, edge, p.a_compress_e)
    end
    return node, edge[:, 1:size(a_mask, 1), :] .* reshape(a_mask, 1, size(a_mask)...)
end

# The edges' update from the angles, switched and summed over k, then through
# edge_angle_linear2; edges beyond the angle slots get zero, or without
# smooth_edge_update (and for edges beyond a_rcut) their current features.
function edge_angle_update(l::RepFlowLayer, upd::AbstractArray{T}, edge, a_mask, a_sw, p) where {T}
    ne, nnei, nat = size(edge)
    a = size(a_mask, 1)
    # w[k, j] = a_sw[k] a_sw[j]; the sum over k as a product for each (j, atom).
    w = reshape(a_sw, a, 1, nat) .* reshape(a_sw, 1, a, nat)
    upd3 = reshape(upd, ne, a, a * nat)
    reduced = reshape(batched_mul(upd3, reshape(w, a, 1, a * nat)), ne, a, nat) ./ T(l.a_scale)
    padded = a == nnei ? reduced : cat(reduced, zeros_like(reduced, T, ne, nnei - a, nat); dims=2)
    if !l.smooth_edge_update
        m = reshape(a == nnei ? a_mask : vcat(a_mask, zeros_like(a_mask, T, nnei - a, nat)), 1, nnei, nat)
        padded = padded .* m .+ edge .* (1 .- m)
    end
    return dense(l.layers.edge_angle_linear2, padded, p.edge_angle_linear2)
end

# The node updates from the edges: symmetrized products and the edge messages.
function node_updates(l::RepFlowLayer{F}, node::AbstractMatrix{T}, nei_node, edge, h2, index, mask, sw, p) where {F, T}
    L = l.layers
    weights = mask .* sw
    sym = vcat(symmetrization(edge, h2, weights, T(l.sym_scale), l.axis_neuron),
               symmetrization(nei_node, h2, weights, T(l.sym_scale), l.axis_neuron))
    msg = edge_linear(L.node_edge, p.node_edge, node, edge, index) .* reshape(sw, 1, size(sw)...)
    msg = reshape(sum(msg; dims=2), :, size(node, 2)) ./ T(l.e_scale)
    nd = size(node, 1)
    heads = Tuple(msg[((h - 1) * nd + 1):(h * nd), :] for h in 1:l.n_multi_edge_message)
    return (dense(L.node_self_mlp, node, p.node_self_mlp), layer_forward(L.node_sym, sym, p.node_sym), heads...)
end

# Generic array code, differentiable by any backend.
function repflow_layer(l::RepFlowLayer, node, edge, h2, angle, index, mask, sw, a_mask, a_sw, p)
    L = l.layers
    nei_node = neighbor_features(node, index)
    if l.sequential_update
        e1 = edge .+ p.e_residual[1] .* edge_linear(L.edge_self, p.edge_self, node, edge, index)
        node_a, edge_a = angle_inputs(l, node, e1, a_mask, p)
        a_new = angle .+ p.a_residual[1] .* angle_linear(L.angle_self, p.angle_self, angle, node_a, edge_a)
        upd = angle_linear(L.edge_angle_linear1, p.edge_angle_linear1, a_new, node_a, edge_a)
        e_new = e1 .+ p.e_residual[2] .* edge_angle_update(l, upd, e1, a_mask, a_sw, p)
        n_new = list_update(l.update_style, (node, node_updates(l, node, nei_node, e_new, h2, index, mask, sw, p)...),
                            p.n_residual)
        return n_new, e_new, a_new
    end
    n_new = list_update(l.update_style, (node, node_updates(l, node, nei_node, edge, h2, index, mask, sw, p)...),
                        p.n_residual)
    e_self = edge_linear(L.edge_self, p.edge_self, node, edge, index)
    l.update_angle || return n_new, list_update(l.update_style, (edge, e_self), p.e_residual), angle
    node_a, edge_a = angle_inputs(l, node, edge, a_mask, p)
    upd = angle_linear(L.edge_angle_linear1, p.edge_angle_linear1, angle, node_a, edge_a)
    e_new = list_update(l.update_style, (edge, e_self, edge_angle_update(l, upd, edge, a_mask, a_sw, p)), p.e_residual)
    a_new = list_update(l.update_style, (angle, angle_linear(L.angle_self, p.angle_self, angle, node_a, edge_a)),
                        p.a_residual)
    return n_new, e_new, a_new
end

# The angle slots: the first a_sel neighbors, within a_rcut.
function angle_mask(D::AbstractArray{T, 3}, mask, a_sel, a_rcut) where {T}
    r2 = dropdims(sum(abs2, D[:, 1:a_sel, :]; dims=1); dims=1)
    return mask[1:a_sel, :] .* (r2 .< T(a_rcut)^2)
end
ChainRulesCore.@non_differentiable angle_mask(::Any, ::Any, ::Any, ::Any)

# The last slot of any atom with a neighbor (at least 1).
last_slot(mask::Array) = max(1, maximum((k for i in axes(mask, 2) for k in axes(mask, 1) if mask[k, i] > 0); init=0))
last_slot(mask) = max(1, maximum(axes(mask, 1) .* (mask .> 0); init=0))
ChainRulesCore.@non_differentiable last_slot(::Any)

"""
    trim_slots(b, D, ctx, davg, dstd) -> (D, ctx, davg, dstd, a)

The neighbor slots up to the last neighbor of any atom, and the number of angle slots up
to the last angle neighbor. DPA-3's results do not depend on the empty slots after them:
its sums over neighbors are weighted by the switch, which is zero for empty slots, with
scales fixed by `sel`. So a large `sel`, as dynamic selection allows, costs nothing.
(DPA-2's attention counts every slot in its softmax, so its slots stay.)
"""
function trim_slots(b::DescrptBlockRepflows, D, ctx, davg, dstd)
    slots = 1:last_slot(ctx.mask)
    a = last_slot(angle_mask(D, ctx.mask, min(b.a_sel, length(slots)), b.a_rcut))
    return D[:, slots, :], sub_context(ctx; slots), davg[:, slots, :], dstd[:, slots, :], a
end

# The initial edge input, h2, the angle input (cosines / √π), the switch weights and the
# mask and switch weights of the `a` angle slots.
function repflow_inputs(b::DescrptBlockRepflows, D::AbstractArray{T, 3}, mask, davg, dstd, a) where {T}
    nat = size(D, 3)
    R = (env_matrix(D, mask, b.rcut_smth, b.rcut; protection=b.protection, exp_switch=b.exp_switch) .- davg) ./ dstd
    sw = switch_weights(D, mask, b.rcut_smth, b.rcut; exp_switch=b.exp_switch)
    m = reshape(mask, 1, size(mask)...)
    edge_input = b.edge_init_use_dist ? slot_distances(D, m) .* m : R[1:1, :, :]
    a_mask = angle_mask(D, mask, a, b.a_rcut)
    am = reshape(a_mask, 1, a, nat)
    Da = D[:, 1:a, :] .* am
    a_sw = switch_weights(Da, a_mask, b.a_rcut_smth, b.a_rcut; exp_switch=b.exp_switch)
    u = Da ./ (slot_distances(Da, am) .* am .+ T(1e-6))
    cosines = batched_mul(batched_transpose(u), u) .* (1 - T(1e-6))
    return edge_input, R[2:4, :, :], reshape(cosines, 1, a, a, nat) ./ sqrt(T(π)), sw, a_mask, a_sw
end

# The block on the nodes' type embeddings (n_dim × natoms), with ctx for its slots
# (excluded neighbors already marked empty). Generic array code; davg and dstd per atom.
function repflows_forward(b::DescrptBlockRepflows, node, D, ctx, ps, davg, dstd)
    D, ctx, davg, dstd, a = trim_slots(b, D, ctx, davg, dstd)
    edge_input, h2, angle_input, sw, a_mask, a_sw = repflow_inputs(b, D, ctx.mask, davg, dstd, a)
    edge = dense(b.edge_embd, edge_input, ps.edge_embd)
    angle = dense(b.angle_embd, angle_input, ps.angle_embd)
    node = activate(b.activation, node)
    for (l, p) in zip(b.layers, ps.layers)
        node, edge, angle = repflow_layer(l, node, edge, h2, angle, ctx.index, ctx.mask, sw, a_mask, a_sw, p)
    end
    return node
end

function build_repflow_layer(data::AbstractDict, ::Type{T}) where {T}
    act = activation_function(data["activation_function"])
    get_layer(key; activation=act) = linear_layer(get(data, key, nothing), T; activation)
    built = (; node_self_mlp=get_layer("node_self_mlp"), node_sym=get_layer("node_sym_linear"),
               node_edge=get_layer("node_edge_linear"), edge_self=get_layer("edge_self_linear"),
               edge_angle_linear1=get_layer("edge_angle_linear1"), edge_angle_linear2=get_layer("edge_angle_linear2"),
               angle_self=get_layer("angle_self_linear"),
               a_compress_n=get_layer("a_compress_n_linear"; activation=identity),
               a_compress_e=get_layer("a_compress_e_linear"; activation=identity))
    nnei, a_sel = Int(only(vcat(data["e_sel"]))), Int(data["a_sel"])
    n_dim, e_dim, a_dim = Int(data["n_dim"]), Int(data["e_dim"]), Int(data["a_dim"])
    rate, e_rate = Int(data["a_compress_rate"]), Int(data["a_compress_e_rate"])
    n_angle, e_angle = rate == 0 ? (n_dim, e_dim) : (a_dim ÷ rate, a_dim ÷ (2rate) * e_rate)
    dynamic = Bool(data["use_dynamic_sel"])
    factor = dynamic ? Float64(data["sel_reduce_factor"]) : 1.0
    update = Bool(data["update_angle"])
    l = RepFlowLayer(Int(data["axis_neuron"]), update, Int(data["n_multi_edge_message"]), rate,
                     Bool(data["a_compress_use_split"]), n_angle, e_angle,
                     Bool(data["smooth_edge_update"]), Bool(data["sequential_update"]),
                     update_style(data["update_style"]), nnei / factor, (nnei / factor)^(-0.5),
                     sqrt(a_sel / factor), act, map(first, built))
    l.sequential_update && !(update && l.update_style === :res_residual) &&
        throw(ArgumentError("sequential updates need update_angle and res_residual"))
    update && built.angle_self[1].in_dims != a_dim + n_angle + 2e_angle &&
        throw(ArgumentError("unexpected width of the angle update"))
    vars = get(data, "@variables", Dict())
    ps = (; map(last, built)..., n_residual=residual_vectors(vars, "n_residual", T),
            e_residual=residual_vectors(vars, "e_residual", T), a_residual=residual_vectors(vars, "a_residual", T))
    return l, ps
end

function build_repflows(args::AbstractDict, vars::AbstractDict, ntypes::Integer, excluded, protection, act,
                        ::Type{T}) where {T}
    built = [build_repflow_layer(l, T) for l in vars["repflow_layers"]]
    edge_embd, edge_ps = linear_layer(vars["edge_embd"], T; activation=Bool(args["edge_init_use_dist"]) ? identity : act)
    angle_embd, angle_ps = linear_layer(vars["angle_embd"], T)
    b = DescrptBlockRepflows(Float64(args["e_rcut"]), Float64(args["e_rcut_smth"]), Int(args["e_sel"]),
                             Float64(args["a_rcut"]), Float64(args["a_rcut_smth"]), Int(args["a_sel"]),
                             Float64(protection), Bool(args["use_exp_switch"]), Bool(args["edge_init_use_dist"]),
                             excluded, act, edge_embd, angle_embd, first.(built))
    (b.a_rcut <= b.rcut && b.a_sel <= b.nnei) || throw(ArgumentError("the angle neighbors must be among the edges'"))
    # The exponential switch divides by the smoothing radius.
    b.exp_switch && !(b.rcut_smth > 0 && b.a_rcut_smth > 0) &&
        throw(ArgumentError("use_exp_switch needs positive e_rcut_smth and a_rcut_smth"))
    st = (; davg=Array{T, 3}(vars["@variables"]["davg"]), dstd=Array{T, 3}(vars["@variables"]["dstd"]))
    size(st.davg) == (4, b.nnei, ntypes) || throw(ArgumentError("unexpected repflow davg shape $(size(st.davg))"))
    return b, (; edge_embd=edge_ps, angle_embd=angle_ps, layers=last.(built)), st
end

# Hand-written derivatives for CPU and device arrays, as for the repformer block (see
# repformers.jl). The neighbors' nodes enter the layers directly and through the
# neighbor columns of node_edge_linear and edge_self_linear, so the layers gather the
# rows of `[n; W_ne n; W_es n]` (see neighbor_rows) and send their gradients back.

function edge_linear_pullback(l::DPLayer, p, node, edge::AbstractArray{T, 3}, Pj) where {T}
    nn, ne = size(node, 1), size(edge, 1)
    nnei, nat = size(edge, 2), size(edge, 3)
    Wn, We = p.weight[:, 1:nn], p.weight[:, (2nn + 1):(2nn + ne)]
    own = l.use_bias ? Wn * node .+ p.bias : Wn * node
    z = reshape(We * reshape(edge, ne, :), :, nnei, nat)
    z .+= reshape(own, :, 1, nat) .+ Pj
    y, dy = activate_with_derivative(l.activation, z)
    function edge_linear_back(Δy)
        Δz = Δy .* dy
        return Wn' * reshape(sum(Δz; dims=2), :, nat), reshape(We' * reshape(Δz, :, nnei * nat), ne, nnei, nat), Δz
    end
    return y, edge_linear_back
end

function angle_linear_pullback(l::DPLayer, p, angle::AbstractArray{T, 4}, node, edge) where {T}
    na, nn, ne = size(angle, 1), size(node, 1), size(edge, 1)
    nsel, nat = size(edge, 2), size(edge, 3)
    W = p.weight
    Wa, Wn = W[:, 1:na], W[:, (na + 1):(na + nn)]
    Wk, Wj = W[:, (na + nn + 1):(na + nn + ne)], W[:, (na + nn + ne + 1):end]
    own = l.use_bias ? Wn * node .+ p.bias : Wn * node
    e2 = reshape(edge, ne, :)
    z = reshape(Wa * reshape(angle, na, :), :, nsel, nsel, nat)
    z .+= reshape(own, :, 1, 1, nat) .+ reshape(Wk * e2, :, nsel, 1, nat) .+ reshape(Wj * e2, :, 1, nsel, nat)
    y, dy = activate_with_derivative(l.activation, z)
    function angle_linear_back(Δy)
        Δz = Δy .* dy
        nout = size(Δz, 1)
        Δedge = reshape(Wk' * reshape(sum(Δz; dims=3), nout, :) .+ Wj' * reshape(sum(Δz; dims=2), nout, :), ne, nsel, nat)
        return reshape(Wa' * reshape(Δz, nout, :), size(angle)), Wn' * reshape(sum(Δz; dims=(2, 3)), nout, nat), Δedge
    end
    return y, angle_linear_back
end

function angle_inputs_pullback(l::RepFlowLayer, node::AbstractMatrix{T}, edge::AbstractArray{T, 3}, a_mask, p) where {T}
    a, nat = size(a_mask, 1), size(node, 2)
    am = reshape(a_mask, 1, a, nat)
    split = l.a_compress > 0 && l.a_compress_split
    if split
        node_c, edge_c = node[1:l.n_angle_dim, :], edge[1:l.e_angle_dim, :, :]
    elseif l.a_compress > 0
        node_c, n_back = dense_pullback(l.layers.a_compress_n, node, p.a_compress_n)
        edge_c, e_back = dense_pullback(l.layers.a_compress_e, edge, p.a_compress_e)
    else
        node_c, edge_c = node, edge
    end
    function angle_inputs_back(Δnode_a, Δedge_a)
        Δedge_c = zeros_like(edge_c, T, size(edge_c))
        Δedge_c[:, 1:a, :] .= Δedge_a .* am
        l.a_compress == 0 && return Δnode_a, Δedge_c
        split || return n_back(Δnode_a), e_back(Δedge_c)
        Δnode, Δedge = zeros_like(node, T, size(node)), zeros_like(edge, T, size(edge))
        Δnode[1:l.n_angle_dim, :] .= Δnode_a
        Δedge[1:l.e_angle_dim, :, :] .= Δedge_c
        return Δnode, Δedge
    end
    return (node_c, edge_c[:, 1:a, :] .* am), angle_inputs_back
end

# edge_angle_update and its pullback Δ -> (Δupd, Δedge or nothing, Δa_sw).
function edge_angle_update_pullback(l::RepFlowLayer, upd::AbstractArray{T, 4}, edge, a_mask, a_sw, p) where {T}
    ne, nnei, nat = size(edge)
    a = size(a_mask, 1)
    # w[k, j] = a_sw[k] a_sw[j]; the sum over k as a product for each (j, atom).
    w = reshape(a_sw, a, 1, nat) .* reshape(a_sw, 1, a, nat)
    upd3 = reshape(upd, ne, a, a * nat)
    reduced = reshape(batched_mul(upd3, reshape(w, a, 1, a * nat)), ne, a, nat) ./ T(l.a_scale)
    padded = a == nnei ? reduced : cat(reduced, zeros_like(reduced, T, ne, nnei - a, nat); dims=2)
    if !l.smooth_edge_update
        m = reshape(a == nnei ? a_mask : vcat(a_mask, zeros_like(a_mask, T, nnei - a, nat)), 1, nnei, nat)
        padded = padded .* m .+ edge .* (1 .- m)
    end
    y, y_back = dense_pullback(l.layers.edge_angle_linear2, padded, p.edge_angle_linear2)
    function edge_angle_back(Δy)
        Δp = y_back(Δy)
        Δedge = l.smooth_edge_update ? nothing : Δp .* (1 .- m)
        l.smooth_edge_update || (Δp = Δp .* m)
        Δr = reshape(Δp[:, 1:a, :] ./ T(l.a_scale), ne, 1, a * nat)
        Δw = reshape(batched_mul(batched_transpose(upd3), Δr), a, a, nat)
        Δa_sw = reshape(sum(Δw .* reshape(a_sw, 1, a, nat); dims=2), a, nat) .+
                reshape(sum(Δw .* reshape(a_sw, a, 1, nat); dims=1), a, nat)
        return reshape(Δr, ne, 1, a, nat) .* reshape(w, 1, a, a, nat), Δedge, Δa_sw
    end
    return y, edge_angle_back
end

# node_updates and its pullback Δupdates -> (Δnode, Δnei_node, Δedge, Δh2, ΔPne, Δsw).
function node_updates_pullback(l::RepFlowLayer, node::AbstractMatrix{T}, nei_node, edge, h2, Pne, mask, sw, p) where {T}
    L = l.layers
    nnei, nat = size(mask)
    self, self_back = dense_pullback(L.node_self_mlp, node, p.node_self_mlp)
    weights = mask .* sw
    s1, s1_back = symmetrization_pullback(edge, h2, weights, T(l.sym_scale), l.axis_neuron)
    s2, s2_back = symmetrization_pullback(nei_node, h2, weights, T(l.sym_scale), l.axis_neuron)
    sym, sym_back = dense_pullback(L.node_sym, vcat(s1, s2), p.node_sym)
    y, y_back = edge_linear_pullback(L.node_edge, p.node_edge, node, edge, Pne)
    swr = reshape(sw, 1, nnei, nat)
    msg = reshape(sum(y .* swr; dims=2), :, nat) ./ T(l.e_scale)
    nd = size(node, 1)
    heads = Tuple(msg[((h - 1) * nd + 1):(h * nd), :] for h in 1:l.n_multi_edge_message)
    function node_updates_back(Δ)
        Δnode = self_back(Δ[1])
        Δs = sym_back(Δ[2])
        n1 = size(s1, 1)
        Δedge, Δh2, Δweights = s1_back(Δs[1:n1, :])
        Δnei, dh, dw = s2_back(Δs[(n1 + 1):end, :])
        Δh2 .+= dh
        Δweights .+= dw
        Δm = reshape(reduce(vcat, Δ[3:end]), :, 1, nat) ./ T(l.e_scale)
        Δsw = Δweights .* mask .+ reshape(sum(Δm .* y; dims=1), nnei, nat)
        dn, de, ΔP = y_back(Δm .* swr)
        return Δnode .+ dn, Δnei, Δedge .+ de, Δh2, ΔP, Δsw
    end
    return (self, sym, heads...), node_updates_back
end

# The rows each layer gathers from the neighbors: [n; W_ne n; W_es n], with W the
# neighbor columns of node_edge_linear and edge_self_linear.
function neighbor_rows(p, node)
    nn = size(node, 1)
    return vcat(node, p.node_edge.weight[:, (nn + 1):(2nn)] * node, p.edge_self.weight[:, (nn + 1):(2nn)] * node)
end

function neighbor_rows_back(p, ΔY, nn)
    n1 = size(p.node_edge.weight, 1)
    return ΔY[1:nn, :] .+ p.node_edge.weight[:, (nn + 1):(2nn)]' * ΔY[(nn + 1):(nn + n1), :] .+
           p.edge_self.weight[:, (nn + 1):(2nn)]' * ΔY[(nn + n1 + 1):end, :]
end

"""
    repflow_layer_pullback(l, node, Yg, edge, h2, angle, mask, sw, a_mask, a_sw, p)
        -> ((node, edge, angle), pullback)

One repflow layer on some atoms, given the rows `Yg` gathered from their neighbors (see
neighbor_rows), and its pullback
`(Δnode, Δedge, Δangle) -> (Δnode, ΔYg, Δedge, Δh2, Δangle, Δsw, Δa_sw)`.
"""
function repflow_layer_pullback(l::RepFlowLayer, node::AbstractMatrix{T}, Yg, edge::AbstractArray{T, 3}, h2, angle, mask, sw,
                                a_mask, a_sw, p) where {T}
    L = l.layers
    style = l.update_style
    nn = size(node, 1)
    n1 = size(p.node_edge.weight, 1)
    nei_node, Pne, Pes = Yg[1:nn, :, :], Yg[(nn + 1):(nn + n1), :, :], Yg[(nn + n1 + 1):end, :, :]
    l.sequential_update && return sequential_layer_pullback(l, node, nei_node, Pne, Pes, edge, h2, angle, mask, sw,
                                                            a_mask, a_sw, p)
    nu, nu_back = node_updates_pullback(l, node, nei_node, edge, h2, Pne, mask, sw, p)
    n_new = list_update(style, (node, nu...), p.n_residual)
    es, es_back = edge_linear_pullback(L.edge_self, p.edge_self, node, edge, Pes)
    if l.update_angle
        (node_a, edge_a), inputs_back = angle_inputs_pullback(l, node, edge, a_mask, p)
        upd, upd_back = angle_linear_pullback(L.edge_angle_linear1, p.edge_angle_linear1, angle, node_a, edge_a)
        ea, ea_back = edge_angle_update_pullback(l, upd, edge, a_mask, a_sw, p)
        as, as_back = angle_linear_pullback(L.angle_self, p.angle_self, angle, node_a, edge_a)
        outputs = (n_new, list_update(style, (edge, es, ea), p.e_residual), list_update(style, (angle, as), p.a_residual))
    else
        outputs = (n_new, list_update(style, (edge, es), p.e_residual), angle)
    end
    function repflow_layer_back(Δn, Δe, Δa)
        nnu = 1 + length(nu)
        Δnode = update_gradient(style, 1, nnu, p.n_residual, Δn)
        dn, dnei, Δedge, Δh2, dPne, Δsw = nu_back(Tuple(update_gradient(style, k, nnu, p.n_residual, Δn) for k in 2:nnu))
        Δnode = Δnode .+ dn
        ne = l.update_angle ? 3 : 2
        Δedge .+= update_gradient(style, 1, ne, p.e_residual, Δe)
        dn, de, dPes = es_back(update_gradient(style, 2, ne, p.e_residual, Δe))
        Δnode .+= dn
        Δedge .+= de
        ΔYg = cat(dnei, dPne, dPes; dims=1)
        l.update_angle || return Δnode, ΔYg, Δedge, Δh2, Δa, Δsw, zeros_like(a_sw, T, size(a_sw))
        Δupd, de, Δa_sw = ea_back(update_gradient(style, 3, ne, p.e_residual, Δe))
        de === nothing || (Δedge .+= de)
        dang1, dna1, dea1 = upd_back(Δupd)
        dang2, dna2, dea2 = as_back(update_gradient(style, 2, 2, p.a_residual, Δa))
        Δangle = update_gradient(style, 1, 2, p.a_residual, Δa) .+ dang1 .+ dang2
        dn, de = inputs_back(dna1 .+ dna2, dea1 .+ dea2)
        return Δnode .+ dn, ΔYg, Δedge .+ de, Δh2, Δangle, Δsw, Δa_sw
    end
    return outputs, repflow_layer_back
end

function sequential_layer_pullback(l::RepFlowLayer, node::AbstractMatrix{T}, nei_node, Pne, Pes, edge, h2, angle, mask, sw,
                                   a_mask, a_sw, p) where {T}
    L = l.layers
    re1, re2, ra = p.e_residual[1], p.e_residual[2], p.a_residual[1]
    es, es_back = edge_linear_pullback(L.edge_self, p.edge_self, node, edge, Pes)
    e1 = edge .+ re1 .* es
    (node_a, edge_a), inputs_back = angle_inputs_pullback(l, node, e1, a_mask, p)
    as, as_back = angle_linear_pullback(L.angle_self, p.angle_self, angle, node_a, edge_a)
    a_new = angle .+ ra .* as
    upd, upd_back = angle_linear_pullback(L.edge_angle_linear1, p.edge_angle_linear1, a_new, node_a, edge_a)
    ea, ea_back = edge_angle_update_pullback(l, upd, e1, a_mask, a_sw, p)
    e_new = e1 .+ re2 .* ea
    nu, nu_back = node_updates_pullback(l, node, nei_node, e_new, h2, Pne, mask, sw, p)
    n_new = list_update(l.update_style, (node, nu...), p.n_residual)
    function sequential_back(Δn, Δe, Δa)
        nnu = 1 + length(nu)
        Δnode = update_gradient(l.update_style, 1, nnu, p.n_residual, Δn)
        dn, dnei, de, Δh2, dPne, Δsw = nu_back(Tuple(update_gradient(l.update_style, k, nnu, p.n_residual, Δn)
                                                    for k in 2:nnu))
        Δnode = Δnode .+ dn
        Δe1 = Δe .+ de
        Δupd, de, Δa_sw = ea_back(re2 .* Δe1)
        de === nothing || (Δe1 = Δe1 .+ de)
        dang, Δna, Δea = upd_back(Δupd)
        Δangle = Δa .+ dang
        dang, dna, dea = as_back(ra .* Δangle)
        Δangle = Δangle .+ dang
        dn, de = inputs_back(Δna .+ dna, Δea .+ dea)
        Δnode = Δnode .+ dn
        Δe1 = Δe1 .+ de
        dn, Δedge, dPes = es_back(re1 .* Δe1)
        return Δnode .+ dn, cat(dnei, dPne, dPes; dims=1), Δe1 .+ Δedge, Δh2, Δangle, Δsw, Δa_sw
    end
    return (n_new, e_new, a_new), sequential_back
end

# repflow_inputs and its pullback (Δedge_input, Δh2, Δangle_input, Δsw, Δa_sw) -> ΔD.
function repflow_inputs_pullback(b::DescrptBlockRepflows, D::AbstractArray{T, 3}, mask, davg, dstd, a) where {T}
    nnei, nat = size(mask)
    R = (env_matrix(D, mask, b.rcut_smth, b.rcut; protection=b.protection, exp_switch=b.exp_switch) .- davg) ./ dstd
    sw = switch_weights(D, mask, b.rcut_smth, b.rcut; exp_switch=b.exp_switch)
    m = reshape(mask, 1, nnei, nat)
    r = slot_distances(D, m)
    a_mask = angle_mask(D, mask, a, b.a_rcut)
    am = reshape(a_mask, 1, a, nat)
    Da = D[:, 1:a, :] .* am
    a_sw = switch_weights(Da, a_mask, b.a_rcut_smth, b.a_rcut; exp_switch=b.exp_switch)
    na = slot_distances(Da, am) .* am
    u = Da ./ (na .+ T(1e-6))
    cosines = batched_mul(batched_transpose(u), u) .* (1 - T(1e-6))
    edge_input = b.edge_init_use_dist ? r .* m : R[1:1, :, :]
    function inputs_back(Δedge_input, Δh2, Δangle_input, Δsw, Δa_sw)
        ΔR = zeros_like(D, T, 4, nnei, nat)
        ΔR[2:4, :, :] .= Δh2
        b.edge_init_use_dist || (ΔR[1:1, :, :] .= Δedge_input)
        ΔD = env_matrix_pullback(ΔR ./ dstd, D, mask, b.rcut_smth, b.rcut; protection=b.protection,
                                 exp_switch=b.exp_switch)
        b.edge_init_use_dist && (ΔD .+= Δedge_input .* m .* D ./ r)
        switch_pullback!(ΔD, Δsw, D, mask, b.rcut_smth, b.rcut; exp_switch=b.exp_switch)
        # cosines[k, j] = u[k] ⋅ u[j], u = Da / (|Da| + ε)
        Δc = reshape(Δangle_input, a, a, nat) .* ((1 - T(1e-6)) / sqrt(T(π)))
        Δu = batched_mul(u, Δc .+ permutedims(Δc, (2, 1, 3)))
        dot = sum(Da .* Δu; dims=1)
        ΔDa = ifelse.(am .> 0, Δu ./ (na .+ T(1e-6)) .- Da .* dot ./ (na .* (na .+ T(1e-6)) .^ 2), zero(T))
        view(ΔD, :, 1:a, :) .+= ΔDa
        return switch_pullback!(ΔD, Δa_sw, D, a_mask, b.a_rcut_smth, b.a_rcut; exp_switch=b.exp_switch)
    end
    return (edge_input, R[2:4, :, :], reshape(cosines, 1, a, a, nat) ./ sqrt(T(π)), sw, a_mask, a_sw), inputs_back
end

# Values per atom in a layer's largest activations, with nnei slots and a angle slots.
function layer_values(b::DescrptBlockRepflows, nnei, a)
    l = first(b.layers)
    nn, ne, na = l.layers.node_self_mlp.out_dims, b.edge_embd.out_dims, b.angle_embd.out_dims
    return a^2 * 5 * (na + ne) + nnei * (6nn * (1 + l.n_multi_edge_message) + 10ne)
end

"""
    repflows_pullback(b, node, D, ctx, ps, davg, dstd; gradient=true) -> (node, pullback)

The repflow block and its pullback `Δ -> ΔD` (the initial nodes, type
embeddings, do not depend on D). With `gradient = false`, only the output (and `nothing`
for the pullback), without keeping each layer's outputs for the pullback.
"""
function repflows_pullback(b::DescrptBlockRepflows, node_in::AbstractMatrix{T}, D_all::AbstractArray{T, 3}, ctx, ps, davg,
                           dstd; gradient::Bool=true) where {T}
    D, ctx, davg, dstd, nangle = trim_slots(b, D_all, ctx, davg, dstd)
    mask, index = ctx.mask, ctx.index
    nnei, nat = size(mask)
    (edge_input, h2, angle_input, sw, a_mask, a_sw), inputs_back =
        repflow_inputs_pullback(b, D, mask, davg, dstd, nangle)
    edge, edge_back = dense_pullback(b.edge_embd, edge_input, ps.edge_embd)
    angle, angle_back = dense_pullback(b.angle_embd, angle_input, ps.angle_embd)
    node = activate(b.activation, node_in)
    chunks = layer_chunks(nat, layer_values(b, nnei, nangle), D)
    states = gradient ? Any[(node, edge, angle)] : nothing
    layer_args(l, p, node, edge, angle, Y, atoms) =
        (l, node[:, atoms], neighbor_features(Y, index[:, atoms]), edge[:, :, atoms], h2[:, :, atoms],
         angle[:, :, :, atoms], mask[:, atoms], sw[:, atoms], a_mask[:, atoms], a_sw[:, atoms], p)
    for (k, (l, p)) in enumerate(zip(b.layers, ps.layers))
        Y = neighbor_rows(p, node)
        nodes, edges, angles = similar(node), similar(edge), similar(angle)
        foreach_chunk(chunks, D) do atoms
            (n, e, ang), _ = repflow_layer_pullback(layer_args(l, p, node, edge, angle, Y, atoms)...)
            nodes[:, atoms] .= n
            edges[:, :, atoms] .= e
            angles[:, :, :, atoms] .= ang
        end
        node, edge, angle = nodes, edges, angles
        gradient && k < length(b.layers) && push!(states, (node, edge, angle))
    end
    gradient || return node, nothing

    function repflows_back(Δ)
        Δnode = copyto!(similar(node), ChainRulesCore.unthunk(Δ))
        Δedge, Δangle = zeros_like(edge, T, size(edge)), zeros_like(angle, T, size(angle))
        Δh2, Δsw, Δa_sw = zeros_like(h2, T, size(h2)), zeros_like(sw, T, nnei, nat), zeros_like(a_sw, T, size(a_sw))
        for k in length(b.layers):-1:1
            l, p = b.layers[k], ps.layers[k]
            node_k, edge_k, angle_k = states[k]
            Y = neighbor_rows(p, node_k)
            Δn_out, Δe_out, Δa_out = Δnode, Δedge, Δangle
            Δnode, Δedge, Δangle = zeros_like(node_k, T, size(node_k)), zeros_like(edge_k, T, size(edge_k)), zeros_like(angle_k, T, size(angle_k))
            ΔYg = zeros_like(Y, T, size(Y, 1), nnei, nat)
            foreach_chunk(chunks, D) do atoms
                _, back = repflow_layer_pullback(layer_args(l, p, node_k, edge_k, angle_k, Y, atoms)...)
                dn, dY, de, dh, da, dsw, dasw = back(Δn_out[:, atoms], Δe_out[:, :, atoms], Δa_out[:, :, :, atoms])
                Δnode[:, atoms] .= dn
                ΔYg[:, :, atoms] .= dY
                Δedge[:, :, atoms] .= de
                Δangle[:, :, :, atoms] .= da
                Δh2[:, :, atoms] .+= dh
                Δsw[:, atoms] .+= dsw
                Δa_sw[:, atoms] .+= dasw
            end
            Δnode .+= neighbor_rows_back(p, scatter_neighbors!(zeros_like(Y, T, size(Y)), ΔYg, index, mask), size(node_k, 1))
        end
        ΔD = zeros_like(D_all, T, size(D_all))
        ΔD[:, 1:nnei, :] .= inputs_back(edge_back(Δedge), Δh2, angle_back(Δangle), Δsw, Δa_sw)
        return ΔD
    end
    return node, repflows_back
end
