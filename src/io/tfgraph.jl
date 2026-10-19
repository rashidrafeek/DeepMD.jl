# Reader for deepmd-kit's TensorFlow frozen models (`.pb`): a protobuf-encoded GraphDef
# whose constants hold the model's parameters, with the training input stored as JSON in
# the `train_attr/training_script` constant. Only constants are read; no graph is run.
# The model is returned as the serialized tree a `.dp` file gives, so the same builders
# apply.

# A minimal protobuf decoder for the messages involved: GraphDef, NodeDef, AttrValue,
# TensorProto and TensorShapeProto.

function read_varint(buf::Vector{UInt8}, pos::Int)
    x, shift = UInt64(0), 0
    while true
        pos <= length(buf) || throw(ArgumentError("malformed protobuf message"))
        b = buf[pos]
        pos += 1
        x |= UInt64(b & 0x7f) << shift
        b < 0x80 && return x, pos
        shift += 7
        shift > 63 && throw(ArgumentError("malformed protobuf varint"))
    end
end

"""
    foreach_field(f, buf, range)

Call `f(field, value)` for each field of the protobuf message in `buf[range]`. `value` is
the integer for varint fields and the byte range otherwise.
"""
function foreach_field(f::F, buf::Vector{UInt8}, range::UnitRange{Int}) where {F}
    pos = first(range)
    while pos <= last(range)
        key, pos = read_varint(buf, pos)
        field, wire = Int(key >> 3), Int(key & 0x7)
        if wire == 0
            value, pos = read_varint(buf, pos)
            f(field, value)
        elseif wire == 1 || wire == 5 || wire == 2
            n = wire == 1 ? 8 : wire == 5 ? 4 : begin
                len, pos = read_varint(buf, pos)
                len < typemax(Int) ? Int(len) : -1
            end
            0 <= n <= last(range) - pos + 1 || throw(ArgumentError("malformed protobuf message"))
            f(field, pos:(pos + n - 1))
            pos += n
        else
            throw(ArgumentError("unsupported protobuf wire type $wire"))
        end
    end
end

struct TFNode
    op::String
    inputs::Vector{String}
    tensor::UnitRange{Int}   # bytes of the `value` attribute's TensorProto (constants)
end

function parse_node(buf::Vector{UInt8}, range::UnitRange{Int})
    name, op, inputs, tensor = "", "", String[], 1:0
    foreach_field(buf, range) do field, v
        v isa UnitRange || return
        if field == 1
            name = String(buf[v])
        elseif field == 2
            op = String(buf[v])
        elseif field == 3
            push!(inputs, replace(String(buf[v]), r":\d+$" => ""))
        elseif field == 5   # attr map entry: key = 1, value = 2 (AttrValue)
            key, value = "", 1:0
            foreach_field(buf, v) do f, w
                w isa UnitRange || return
                f == 1 && (key = String(buf[w]))
                f == 2 && (value = w)
            end
            key == "value" && foreach_field(buf, value) do f, w
                f == 8 && w isa UnitRange && (tensor = w)   # AttrValue.tensor
            end
        end
    end
    return name, TFNode(op, inputs, tensor)
end

const TF_DTYPES = Dict(1 => Float32, 2 => Float64, 3 => Int32, 7 => String, 9 => Int64, 10 => Bool)

# Repeated numeric fields come packed (one byte range) or one value per field.
function packed_values!(out::Vector, ::Type{T}, buf::Vector{UInt8}, v) where {T}
    if v isa Integer                                   # one varint
        push!(out, reinterpret(Int64, v))
    elseif T <: AbstractFloat                          # packed or single fixed-width values
        append!(out, reinterpret(T, buf[v]))
    else                                               # packed varints
        pos = first(v)
        while pos <= last(v)
            x, pos = read_varint(buf, pos)
            push!(out, reinterpret(Int64, x))
        end
    end
    return out
end

"""
    parse_tensor(buf, range)

Decode a TensorProto. Arrays come with their axes reversed, as HDF5.jl reads `.dp`
files, and scalars as scalars.
"""
function parse_tensor(buf::Vector{UInt8}, range::UnitRange{Int})
    dtype, dims, content = 0, Int[], 1:0
    floats, doubles, ints, strings = Float32[], Float64[], Int64[], String[]
    foreach_field(buf, range) do field, v
        if field == 1
            dtype = Int(v)
        elseif field == 2   # TensorShapeProto: dim = 2, Dim.size = 1
            foreach_field(buf, v) do f, dim
                f == 2 && foreach_field(buf, dim) do g, size
                    g == 1 && push!(dims, Int(reinterpret(Int64, size)))
                end
            end
        elseif field == 4
            content = v
        elseif field == 5
            packed_values!(floats, Float32, buf, v)
        elseif field == 6
            packed_values!(doubles, Float64, buf, v)
        elseif field in (7, 10, 11)   # int_val, int64_val, bool_val
            packed_values!(ints, Int64, buf, v)
        elseif field == 8
            push!(strings, String(buf[v]))
        end
    end
    haskey(TF_DTYPES, dtype) || throw(ArgumentError("unsupported TensorFlow dtype $dtype"))
    T = TF_DTYPES[dtype]
    n = prod(dims)
    values = if T === String
        strings
    elseif !isempty(content)
        T === Bool ? Bool.(buf[content]) : collect(reinterpret(T, buf[content]))
    else
        T.(T <: AbstractFloat ? (T === Float32 ? floats : doubles) : (T === Bool ? ints .!= 0 : ints))
    end
    isempty(values) && n > 0 && (values = T === String ? fill("", n) : zeros(T, n))   # no values: zeros
    length(values) == 1 && n > 1 && (values = fill(only(values), n))   # a splatted value
    length(values) == n ||
        throw(ArgumentError("TensorFlow constant has $(length(values)) values for shape $dims"))
    return isempty(dims) ? only(values) : reshape(values, reverse(dims)...)
end

"""
    TFGraph

The nodes of a frozen TensorFlow graph, with constants decoded on demand.
"""
struct TFGraph
    buf::Vector{UInt8}
    nodes::Dict{String, TFNode}
end

function TFGraph(path::AbstractString)
    buf = read(path)
    nodes = Dict{String, TFNode}()
    foreach_field(buf, 1:length(buf)) do field, v
        field == 1 && v isa UnitRange || return   # GraphDef.node
        name, node = parse_node(buf, v)
        nodes[name] = node
    end
    isempty(nodes) && throw(ArgumentError("$path is not a TensorFlow graph"))
    return TFGraph(buf, nodes)
end

hasconstant(g::TFGraph, name) = haskey(g.nodes, name) && g.nodes[name].op == "Const"

function constant(g::TFGraph, name::AbstractString)
    hasconstant(g, name) || throw(ArgumentError("the TensorFlow graph has no constant \"$name\""))
    return parse_tensor(g.buf, g.nodes[name].tensor)
end

"""
    read_pb(path) -> Dict{String, Any}

Read a deepmd-kit TensorFlow frozen model (`.pb`) into the serialized model tree that
[`read_dp`](@ref) gives for a `.dp` file. Energy models with these descriptors are
supported:

- `se_e2_a`, `se_e2_r` and `se_e3`, including compressed models (`dp compress`), whose
  embedding networks are tables, and with `exclude_types` (except `se_e3`);
- `hybrid` combinations of those;
- `se_atten` (DPA-1) with `tebd_input_mode = "concat"`, without `smooth_type_embedding`,
  `attn_mask` or `exclude_types`, and not compressed.

Models may have frame and atomic parameters, and DP+ZBL models (`use_srtab`) are read as
deepmd-kit's other backends represent them, a linear model of the network and the pair
table.

The graph must hold its training input, as models frozen by deepmd-kit 2.2 and 3.x do.

An uncompressed se_e2_a model's tree can be saved with [`write_dp`](@ref) and used by
deepmd-kit. As a `.dp` file, its neighbors are selected as deepmd-kit's other backends
select them (see [`NeighborSpec`](@ref)), which differs from TensorFlow for atoms with
more neighbors of one type than `sel` allows. A compressed model's tree holds the tables
in a form only DeepMDMolly reads.
So does an se_atten model's: TensorFlow's se_atten differs slightly from deepmd-kit's
other backends (it gives empty neighbor slots a zero type embedding, and floors squared
norms at 1e-12 when normalizing), which the tree marks with `"tensorflow" => true`. So
does the tree of a model whose `sel` was changed after training (`dp train
--init-frz-model` with another `sel`): it keeps the `original_sel` that deepmd-kit still
divides the descriptor by. Also DeepMDMolly's own: the trees of se_e2_r models with one
network per pair of types (`type_one_side = false`), which deepmd-kit's PyTorch backend
evaluates differently (it has one network per neighbor type only), and of DP+ZBL models, whose pair table
takes the descriptor's neighbors, selected per type.
"""
function read_pb(path::AbstractString)
    g = TFGraph(path)
    hasconstant(g, "train_attr/training_script") ||
        throw(ArgumentError("$path has no training script (train_attr/training_script); " *
                            "freeze it with a recent deepmd-kit"))
    script = JSON.parse(constant(g, "train_attr/training_script"); dicttype=Dict{String, Any})
    tree = Dict{String, Any}("model" => tf_model_tree(g, script["model"]),
                             "model_def_script" => script["model"])
    # The closest neighbor distance in the training data, which dp compress uses.
    hasconstant(g, "train_attr/min_nbor_dist") &&
        (tree["@variables"] = Dict{String, Any}("min_nbor_dist" => constant(g, "train_attr/min_nbor_dist")))
    return tree
end

function tf_model_tree(g::TFGraph, model::AbstractDict)
    kind = hasconstant(g, "model_attr/model_type") ? constant(g, "model_attr/model_type") : "?"
    kind == "ener" || throw(ArgumentError("TensorFlow model type \"$kind\" is not supported; only energy models are"))
    for key in ("spin", "modifier")
        get(model, key, nothing) === nothing ||
            throw(ArgumentError("TensorFlow models with $key are not supported"))
    end
    type_map = String.(split(constant(g, "model_attr/tmap")))
    ntypes = Int(constant(g, "descrpt_attr/ntypes"))
    length(type_map) == ntypes || throw(ArgumentError("type map $type_map does not have $ntypes types"))
    d = model["descriptor"]
    descriptor = tf_descriptor_tree(g, d, get(model, "type_embedding", Dict{String, Any}()), ntypes, "")
    # se_atten has one fitting network for all types, on the descriptor and the atom's type
    # embedding.
    fitting = tf_energy_fitting_tree(g, model["fitting_net"], ntypes, get(d, "type", "?") in ("se_atten", "dpa1"))
    set_type_map!(descriptor, type_map)
    fitting["type_map"] = type_map
    # deepmd-kit 3 graphs add an output bias, and scale by out_std, after the fitting (in
    # the scope model_attr/model_attr).
    bias_name, std_name = "model_attr/model_attr/t_out_bias", "model_attr/model_attr/t_out_std"
    out_bias = hasconstant(g, bias_name) ? constant(g, bias_name) : zeros(1, ntypes, 1)
    hasconstant(g, std_name) && any(!=(1), constant(g, std_name)) &&
        throw(ArgumentError("TensorFlow models with out_std other than 1 are not supported"))
    standard = Dict{String, Any}(
        "@class" => "Model", "type" => "standard", "@version" => 2, "type_map" => type_map,
        "atom_exclude_types" => Any[], "pair_exclude_types" => Any[], "rcond" => nothing,
        "preset_out_bias" => nothing, "descriptor" => descriptor, "fitting" => fitting,
        "@variables" => Dict{String, Any}("out_bias" => reshape(out_bias, 1, ntypes, 1), "out_std" => ones(1, ntypes, 1)))
    get(model, "use_srtab", nothing) === nothing && return standard
    return tf_zbl_tree(g, model, standard)
end

# DP+ZBL (use_srtab): the pair table t_tab_info and t_tab_data, evaluated on the
# descriptor's neighbor list, with the fitting's bias_atom_e added unless srtab_add_bias
# is false. As in deepmd-kit's other backends, the energy is (1 - w) E_DP + w E_table;
# TensorFlow's switch takes sw_rmin, sw_rmax and smin_alpha in single precision.
function tf_zbl_tree(g::TFGraph, model::AbstractDict, standard::AbstractDict)
    descriptor = standard["descriptor"]
    descriptor["type"] in ("se_e2_a", "se_r", "se_e3") ||
        throw(ArgumentError("TensorFlow DP+ZBL models with a $(descriptor["type"]) descriptor are not supported"))
    type_map = standard["type_map"]
    ntypes = length(type_map)
    bias = get(model, "srtab_add_bias", true) ? standard["fitting"]["@variables"]["bias_atom_e"] : zeros(1, ntypes)
    zeros_bias = Dict{String, Any}("out_bias" => zeros(1, ntypes, 1), "out_std" => ones(1, ntypes, 1))
    pairtab = Dict{String, Any}(
        "@class" => "Model", "type" => "pairtab", "tensorflow" => true, "type_map" => type_map,
        "rcut" => descriptor["rcut"], "sel" => descriptor["sel"],
        "tab" => Dict{String, Any}("@variables" => Dict{String, Any}(
            "tab_info" => constant(g, "model_attr/t_tab_info"), "tab_data" => constant(g, "model_attr/t_tab_data"))),
        "@variables" => Dict{String, Any}("out_bias" => reshape(bias, 1, ntypes, 1), "out_std" => ones(1, ntypes, 1)))
    return Dict{String, Any}(
        "@class" => "Model", "type" => "zbl", "tensorflow" => true, "type_map" => type_map,
        "models" => Any[standard, pairtab], "sw_rmin" => Float64(Float32(model["sw_rmin"])),
        "sw_rmax" => Float64(Float32(model["sw_rmax"])), "smin_alpha" => Float64(Float32(model["smin_alpha"])),
        "@variables" => zeros_bias)
end

# The trees below carry the metadata of deepmd-kit's own serialization, which its
# deserializers require, so that deepmd-kit reads them as written by write_dp.

precision_name(::Type{Float64}) = "float64"
precision_name(::Type{Float32}) = "float32"

# A layer with weight w (out × in), bias b and time step idt (both optional). With
# `resnet`, it adds its input when the widths match (or twice the input when its output is
# twice as wide).
function tf_layer_tree(w, b, idt, activation, resnet)
    vars = Dict{String, Any}("w" => w, "b" => b === nothing ? nothing : vec(b),
                             "idt" => idt === nothing ? nothing : vec(idt))
    return Dict{String, Any}("@class" => "Layer", "@version" => 2, "bias" => b !== nothing,
                             "use_timestep" => idt !== nothing, "activation_function" => activation,
                             "resnet" => resnet, "precision" => precision_name(eltype(w)),
                             "trainable" => true, "@variables" => vars)
end

out_width(layer) = size(layer["@variables"]["w"], 1)
tf_network_tree(layers, activation, resnet_dt) = Dict{String, Any}(
    "in_dim" => size(first(layers)["@variables"]["w"], 2), "activation_function" => activation,
    "resnet_dt" => resnet_dt, "precision" => first(layers)["precision"], "layers" => layers)

tf_embedding_net_tree(layers, activation, resnet_dt) = merge!(
    tf_network_tree(layers, activation, resnet_dt),
    Dict{String, Any}("@class" => "EmbeddingNetwork", "@version" => 2,
                      "neuron" => map(out_width, layers), "bias" => all(l -> l["bias"], layers)))

# The last layer is the linear output layer.
tf_fitting_net_tree(layers, activation, resnet_dt) = merge!(
    tf_network_tree(layers, activation, resnet_dt),
    Dict{String, Any}("@class" => "FittingNetwork", "@version" => 1,
                      "neuron" => map(out_width, layers[1:(end - 1)]),
                      "out_dim" => out_width(last(layers)), "bias_out" => true))

# Networks indexed by `ndim` types (none, the neighbor's, or the center's and the neighbor's).
tf_collection(networks, ndim, ntypes, network_type) = Dict{String, Any}(
    "@class" => "NetworkCollection", "@version" => 1, "ndim" => ndim, "ntypes" => ntypes,
    "network_type" => network_type, "networks" => networks)

optional_constant(g::TFGraph, name) = hasconstant(g, name) ? constant(g, name) : nothing

function set_type_map!(descriptor, type_map)
    descriptor["type_map"] = type_map
    foreach(sub -> set_type_map!(sub, type_map), get(descriptor, "list", ()))
    return descriptor
end

const TF_DESCRIPTORS = "se_e2_a, se_e2_r, se_e3, se_atten, and hybrids of the first three"

# A descriptor's tree. Within a hybrid, descriptor k's variables have the suffix _k (from 0):
# descrpt_attr_k/..., filter_type_all_k/...
function tf_descriptor_tree(g::TFGraph, d::AbstractDict, te::AbstractDict, ntypes::Integer, suffix::AbstractString)
    kind = get(d, "type", "?")
    kind in ("se_e2_a", "se_a") && return tf_se_e2_a_tree(g, d, ntypes, suffix)
    kind in ("se_e2_r", "se_r") && return tf_se_e2_r_tree(g, d, ntypes, suffix)
    kind in ("se_e3", "se_at", "se_a_3be") && return tf_se_e3_tree(g, d, ntypes, suffix)
    if isempty(suffix)
        kind in ("se_atten", "dpa1") && return tf_se_atten_tree(g, d, te, ntypes)
        kind == "hybrid" && return Dict{String, Any}(
            "@class" => "Descriptor", "type" => "hybrid", "@version" => 1,
            "list" => Any[tf_descriptor_tree(g, sub, te, ntypes, "_$(k - 1)") for (k, sub) in enumerate(d["list"])])
    end
    throw(ArgumentError("descriptor \"$kind\" in TensorFlow models$(isempty(suffix) ? "" : " (in a hybrid)") " *
                        "is not supported yet; supported: $TF_DESCRIPTORS"))
end

# deepmd-kit records the sel a model was trained with as original_sel. When sel is changed
# afterwards (dp train --init-frz-model with another sel), T is still divided by the
# original number of slots, so the tree keeps original_sel; deepmd-kit's other backends
# have no such models.
function tf_original_sel(g::TFGraph, sel, suffix="")
    original = optional_constant(g, "descrpt_attr$suffix/original_sel")
    (original === nothing || sum(original) == sum(sel)) && return Dict{String, Any}()
    return Dict{String, Any}("original_sel" => Vector{Int}(vec(original)))
end

# A descriptor's sel and rcut. se_e2_a graphs record them as descrpt_attr/sel and rcut; the
# others, and descriptors in a hybrid (rcut), only in the training input.
function tf_sel_rcut(g::TFGraph, d::AbstractDict, suffix)
    sel_name, rcut_name = "descrpt_attr$suffix/sel", "descrpt_attr$suffix/rcut"
    sel = hasconstant(g, sel_name) ? vec(constant(g, sel_name)) : get(d, "sel", nothing)
    sel isa AbstractVector && all(n -> n isa Integer, sel) ||
        throw(ArgumentError("the graph does not record the descriptor's sel, and its training input gives $(repr(sel))"))
    rcut = hasconstant(g, rcut_name) ? constant(g, rcut_name) : d["rcut"]
    return Vector{Int}(sel), Float64(rcut)
end

# Pairs of 0-based types (center, neighbor) excluded in either order.
tf_excluded_pairs(d::AbstractDict) =
    Set(Iterators.flatten(((p[1], p[2]), (p[2], p[1])) for p in get(d, "exclude_types", Any[])))

tf_env_mat(rcut, rcut_smth) = Dict{String, Any}("rcut" => rcut, "rcut_smth" => rcut_smth, "protection" => 0.0,
                                                "use_exp_switch" => false)

function tf_network_precision(networks)
    net = first(n for n in networks if n !== nothing)
    return haskey(net, "layers") ? first(net["layers"])["precision"] :
                                   precision_name(eltype(net["@variables"]["coefficients"]))
end

# se_e2_a and se_e2_r: the embedding networks and the descriptor's common entries.
function tf_two_body_tree(g::TFGraph, d::AbstractDict, ntypes::Integer, suffix, op::AbstractString, ncomp::Integer)
    sel, rcut = tf_sel_rcut(g, d, suffix)
    nnei = sum(sel)
    one_side = get(d, "type_one_side", false)
    excluded = one_side ? Set{Tuple{Int, Int}}() : tf_excluded_pairs(d)
    tables = filter(((name, node),) -> node.op == op, g.nodes)
    networks = if isempty(tables)
        tf_embedding_networks(g, d, ntypes, one_side, suffix, excluded)
    else
        tf_tabulated_networks(g, tables, ntypes, one_side, suffix, op, excluded, last(d["neuron"]))
    end
    rcut_smth = get(d, "rcut_smth", 0.5)
    return Dict{String, Any}(
        "@class" => "Descriptor", "@version" => 2, "rcut" => rcut, "rcut_smth" => rcut_smth, "sel" => sel,
        "neuron" => d["neuron"], "resnet_dt" => get(d, "resnet_dt", false),
        "trainable" => get(d, "trainable", true), "type_one_side" => one_side, "env_protection" => 0.0,
        "exclude_types" => get(d, "exclude_types", Any[]), "set_davg_zero" => get(d, "set_davg_zero", false),
        "activation_function" => get(d, "activation_function", "tanh"),
        "precision" => tf_network_precision(networks), "spin" => nothing, "env_mat" => tf_env_mat(rcut, rcut_smth),
        "embeddings" => tf_collection(networks, one_side ? 1 : 2, ntypes, "embedding_network"),
        "@variables" => Dict{String, Any}(
            "davg" => reshape(constant(g, "descrpt_attr$suffix/t_avg"), ncomp, nnei, ntypes),
            "dstd" => reshape(constant(g, "descrpt_attr$suffix/t_std"), ncomp, nnei, ntypes)))
end

function tf_se_e2_a_tree(g::TFGraph, d::AbstractDict, ntypes::Integer, suffix="")
    tree = tf_two_body_tree(g, d, ntypes, suffix, "TabulateFusionSeA", 4)
    tree["type"] = "se_e2_a"
    tree["axis_neuron"] = get(d, "axis_neuron", 4)
    return merge!(tree, tf_original_sel(g, tree["sel"], suffix))
end

# deepmd-kit's se_e2_r in TensorFlow also has one network per pair of types unless
# type_one_side, which its other backends lack.
function tf_se_e2_r_tree(g::TFGraph, d::AbstractDict, ntypes::Integer, suffix="")
    tree = tf_two_body_tree(g, d, ntypes, suffix, "TabulateFusionSeR", 1)
    tree["type"] = "se_r"
    return tree
end

# Network (ti, tj) for ti ≤ tj (0-based neighbor types) in scope filter_type_all, with
# variables matrix_l_ti_tj, bias_l_ti_tj and idt_l_ti_tj; or, compressed, the k-th
# TabulateFusionSeT op there for the k-th such pair. Networks with ti > tj are unused;
# as in deepmd-kit's conversion, they get zero weights.
function tf_se_e3_tree(g::TFGraph, d::AbstractDict, ntypes::Integer, suffix="")
    isempty(get(d, "exclude_types", Any[])) ||
        throw(ArgumentError("TensorFlow se_e3 models with exclude_types are not supported"))
    sel, rcut = tf_sel_rcut(g, d, suffix)
    nnei = sum(sel)
    scope = "filter_type_all$suffix"
    used = [(ti, tj) for ti in 0:(ntypes - 1) for tj in ti:(ntypes - 1)]
    tables = filter(((name, node),) -> node.op == "TabulateFusionSeT", g.nodes)
    activation = get(d, "activation_function", "tanh")
    networks = Vector{Any}(nothing, ntypes^2)
    if isempty(tables)
        for (ti, tj) in used
            networks[ti + 1 + tj * ntypes] = tf_layered_net(g, l -> "$scope/$(l)_$(ti)_$(tj)", d)
        end
        for ti in 0:(ntypes - 1), tj in 0:(ti - 1)
            networks[ti + 1 + tj * ntypes] = tf_zero_net(d, first(networks[1]["layers"])["@variables"]["w"])
        end
    else
        for (name, node) in tables
            m = match(Regex("^$scope/TabulateFusionSeT(?:_(\\d+))?\$"), name)
            m === nothing && throw(ArgumentError("unexpected tabulation op \"$name\""))
            ti, tj = used[(m[1] === nothing ? 0 : parse(Int, m[1])) + 1]
            networks[ti + 1 + tj * ntypes] = tf_table_tree(g, node)
        end
        all(networks[ti + 1 + tj * ntypes] !== nothing for (ti, tj) in used) ||
            throw(ArgumentError("compressed graph lacks some embedding tables"))
    end
    rcut_smth = get(d, "rcut_smth", 0.5)
    return Dict{String, Any}(
        "@class" => "Descriptor", "type" => "se_e3", "@version" => 2, "rcut" => rcut, "rcut_smth" => rcut_smth,
        "sel" => sel, "neuron" => d["neuron"], "resnet_dt" => get(d, "resnet_dt", false),
        "set_davg_zero" => get(d, "set_davg_zero", false), "activation_function" => activation,
        "precision" => tf_network_precision(networks), "trainable" => get(d, "trainable", true),
        "exclude_types" => Any[], "env_protection" => 0.0, "env_mat" => tf_env_mat(rcut, rcut_smth),
        "embeddings" => tf_collection(networks, 2, ntypes, "embedding_network"),
        "@variables" => Dict{String, Any}(
            "davg" => reshape(constant(g, "descrpt_attr$suffix/t_avg"), 4, nnei, ntypes),
            "dstd" => reshape(constant(g, "descrpt_attr$suffix/t_std"), 4, nnei, ntypes)))
end

# An embedding network with layers l = 1, 2, ... whose variables are var_l plus a suffix;
# `name(l)` gives the variable for "var_l" with that suffix, e.g. scope/matrix_1_0.
function tf_layered_net(g::TFGraph, name, d::AbstractDict)
    activation = get(d, "activation_function", "tanh")
    layers = Any[]
    for l in 1:length(d["neuron"])
        var(v) = name("$(v)_$l")
        hasconstant(g, var("matrix")) || throw(ArgumentError("embedding network variable $(var("matrix")) not found"))
        push!(layers, tf_layer_tree(constant(g, var("matrix")), constant(g, var("bias")),
                                    optional_constant(g, var("idt")), activation, true))
    end
    return tf_embedding_net_tree(layers, activation, get(d, "resnet_dt", false))
end

# A network with zero weights, whose outputs are zero: deepmd-kit's conversion of networks
# a TensorFlow graph leaves out. `w` is any weight of the model, for the precision.
function tf_zero_net(d::AbstractDict, w)
    activation = get(d, "activation_function", "tanh")
    resnet_dt = get(d, "resnet_dt", false)
    widths = [1; Vector{Int}(d["neuron"])]
    layers = map(1:(length(widths) - 1)) do l
        n_in, n_out = widths[l], widths[l + 1]
        idt = resnet_dt && n_out in (n_in, 2n_in) ? zeros(eltype(w), n_out) : nothing
        tf_layer_tree(zeros(eltype(w), n_out, n_in), zeros(eltype(w), n_out), idt, activation, true)
    end
    return tf_embedding_net_tree(layers, activation, resnet_dt)
end

# Network (ti, tj) (center type ti, neighbor type tj, 0-based) is in scope
# filter_type_ti, or filter_type_all with type_one_side, with variables named
# matrix_l_tj, bias_l_tj and idt_l_tj for layers l = 1, 2, ... Networks of `excluded`
# pairs are left out of the graph and get zero weights.
function tf_embedding_networks(g::TFGraph, d::AbstractDict, ntypes::Integer, one_side::Bool, suffix="",
                               excluded=Set{Tuple{Int, Int}}())
    net(scope, tj) = tf_layered_net(g, v -> "$scope/$(v)_$(tj)", d)
    one_side && return Any[net("filter_type_all$suffix", tj) for tj in 0:(ntypes - 1)]
    networks = Any[(ti, tj) in excluded ? nothing : net("filter_type_$ti$suffix", tj)
                   for tj in 0:(ntypes - 1) for ti in 0:(ntypes - 1)]
    any(isnothing, networks) || return networks
    all(isnothing, networks) && throw(ArgumentError("every pair of types is excluded"))
    w = first(first(n for n in networks if n !== nothing)["layers"])["@variables"]["w"]
    return Any[n === nothing ? tf_zero_net(d, w) : n for n in networks]
end

# A TabulateFusionSe* op's table, with its range and strides from the op's second input.
# se_e3's tables (TabulateFusionSeT) also extend below `lower`, symmetrically to the
# extrapolation range above `upper`.
function tf_table_tree(g::TFGraph, node)
    info = constant(g, node.inputs[2])   # lower, upper, extrapolation end, stride0, stride1, check
    return Dict{String, Any}(
        "@class" => "TabulatedEmbedding", "lower" => info[1], "upper" => info[2], "xmax" => info[3],
        "xmin" => node.op == "TabulateFusionSeT" ? -info[3] : info[1], "stride0" => info[4],
        "stride1" => info[5], "@variables" => Dict{String, Any}("coefficients" => constant(g, node.inputs[1])))
end

# A table of zeros, for the networks of excluded pairs.
tf_zero_table(width, ::Type{T}) where {T} = Dict{String, Any}(
    "@class" => "TabulatedEmbedding", "lower" => 0.0, "upper" => 1.0, "xmax" => 1.0, "xmin" => 0.0, "stride0" => 1.0,
    "stride1" => 1.0, "@variables" => Dict{String, Any}("coefficients" => zeros(T, 6 * width, 1)))

# A compressed graph evaluates network (ti, tj) with an `op` (TabulateFusionSeA or SeR) in
# scope filter_type_ti, or filter_type_all: the k-th op there (suffixes none, _1, _2, ...)
# is for the k-th neighbor type tj whose pair with ti is not excluded.
function tf_tabulated_networks(g::TFGraph, tables, ntypes::Integer, one_side::Bool, suffix, op, excluded, width)
    networks = Vector{Any}(nothing, one_side ? ntypes : ntypes^2)
    pattern = Regex("^filter_type_(\\d+|all)$suffix/$op(?:_(\\d+))?\$")
    T = Float64
    for (name, node) in tables
        m = match(pattern, name)
        m === nothing && continue   # another descriptor's, in a hybrid
        (m[1] == "all") == one_side || throw(ArgumentError("tabulation op \"$name\" does not match type_one_side = $one_side"))
        ti = one_side ? -1 : parse(Int, m[1])
        tjs = [tj for tj in 0:(ntypes - 1) if (ti, tj) ∉ excluded]
        tj = tjs[(m[2] === nothing ? 0 : parse(Int, m[2])) + 1]
        networks[one_side ? tj + 1 : ti + 1 + tj * ntypes] = tf_table_tree(g, node)
        T = eltype(networks[one_side ? tj + 1 : ti + 1 + tj * ntypes]["@variables"]["coefficients"])
    end
    for ti in 0:(ntypes - 1), tj in 0:(ntypes - 1)
        !one_side && (ti, tj) in excluded && (networks[ti + 1 + tj * ntypes] = tf_zero_table(width, T))
    end
    any(isnothing, networks) && throw(ArgumentError("compressed graph lacks some embedding tables"))
    return networks
end

# An embedding network in `scope`, with variables matrix_l, bias_l and idt_l for layers
# l = 1, 2, ... (bias and idt optional).
function tf_scope_net(g::TFGraph, scope::AbstractString, activation, resnet_dt::Bool)
    layers = Any[]
    while hasconstant(g, "$scope/matrix_$(length(layers) + 1)")
        name(var) = "$scope/$(var)_$(length(layers) + 1)"
        push!(layers, tf_layer_tree(constant(g, name("matrix")), optional_constant(g, name("bias")),
                                    optional_constant(g, name("idt")), activation, true))
    end
    isempty(layers) && throw(ArgumentError("network variables $scope/matrix_1 not found"))
    return tf_embedding_net_tree(layers, activation, resnet_dt)
end

# se_atten (DPA-1) as deepmd-kit's TensorFlow backend builds it, in concat mode: the type
# embedding network type_embed_net on the one-hot types, the embedding network
# filter_type_all, and attention layers attention_layer_i with separate query, key and
# value projections (c_query, c_key, c_value), c_out and a layer norm.
function tf_se_atten_tree(g::TFGraph, d::AbstractDict, te::AbstractDict, ntypes::Integer)
    kind = d["type"]
    for key in ("stripped_type_embedding", "smooth_type_embedding", "attn_mask")
        get(d, key, false) == true && throw(ArgumentError("TensorFlow $kind models with $key are not supported yet"))
    end
    get(d, "tebd_input_mode", "concat") == "concat" ||
        throw(ArgumentError("TensorFlow $kind models in strip mode are not supported yet"))
    isempty(get(d, "exclude_types", Any[])) ||
        throw(ArgumentError("TensorFlow $kind models with exclude_types are not supported yet"))
    get(te, "use_econf_tebd", false) == true &&
        throw(ArgumentError("type embeddings from electronic configurations (use_econf_tebd) are not supported yet"))
    get(d, "lmax", 1) == 1 || throw(ArgumentError("TensorFlow $kind models with lmax > 1 are not supported yet"))
    any(n -> n.op == "TabulateFusionSeAtten", values(g.nodes)) &&
        throw(ArgumentError("compressed TensorFlow $kind models are not supported yet"))
    sel = Vector{Int}(vec(constant(g, "descrpt_attr/sel")))
    nnei = sum(sel)
    activation = get(d, "activation_function", "tanh")
    embedding = tf_scope_net(g, "filter_type_all", activation, get(d, "resnet_dt", false))
    length(embedding["layers"]) == length(d["neuron"]) ||
        throw(ArgumentError("expected $(length(d["neuron"])) embedding layers, found $(length(embedding["layers"]))"))
    tebd = tf_scope_net(g, "type_embed_net", get(te, "activation_function", "tanh"), get(te, "resnet_dt", false))
    eps = something(get(d, "ln_eps", nothing), 1e-3)   # TensorFlow's default
    linear(w, b) = tf_layer_tree(w, b, nothing, "none", false)
    attention = map(0:(get(d, "attn_layer", 2) - 1)) do i
        scope = "attention_layer_$i"
        q, k, v, o = ([constant(g, "$scope/$p/$var") for var in ("matrix", "bias")]
                      for p in ("c_query", "c_key", "c_value", "c_out"))
        # Keras names the layer norms layer_normalization, layer_normalization_1, ...
        norm = only(filter(n -> occursin(Regex("^$scope/layer_normalization(_\\d+)?/gamma\$"), n), keys(g.nodes)))
        Dict{String, Any}(
            "attention_layer" => Dict{String, Any}(
                "num_heads" => 1, "hidden_dim" => size(q[1], 1), "temperature" => 1.0,
                "scaling_factor" => 1.0, "normalize" => true, "smooth" => false,
                "dotr" => get(d, "attn_dotr", true),
                "in_proj" => linear(vcat(q[1], k[1], v[1]), vcat(q[2], k[2], v[2])),
                "out_proj" => linear(o...)),
            "attn_layer_norm" => Dict{String, Any}(
                "eps" => eps, "@variables" => Dict{String, Any}(
                    "w" => constant(g, norm), "b" => constant(g, replace(norm, r"gamma$" => "beta")))))
    end
    tree = Dict{String, Any}(
        "type" => kind, "tensorflow" => true, "rcut" => constant(g, "descrpt_attr/rcut"),
        "rcut_smth" => get(d, "rcut_smth", 0.5), "sel" => sel,
        "axis_neuron" => get(d, "axis_neuron", 4), "type_one_side" => get(d, "type_one_side", false),
        "tebd_input_mode" => "concat", "smooth_type_embedding" => false, "concat_output_tebd" => true,
        "env_protection" => get(d, "env_protection", 0.0), "exclude_types" => Any[],
        "spin" => nothing, "env_mat" => Dict{String, Any}(),
        "type_embedding" => Dict{String, Any}("embedding" => tebd),
        "embeddings" => tf_collection(Any[embedding], 0, ntypes, "embedding_network"),
        "attention_layers" => Dict{String, Any}("attention_layers" => attention),
        "@variables" => Dict{String, Any}(
            "davg" => reshape(constant(g, "descrpt_attr/t_avg"), 4, nnei, ntypes),
            "dstd" => reshape(constant(g, "descrpt_attr/t_std"), 4, nnei, ntypes)))
    return merge!(tree, tf_original_sel(g, sel))
end

# Fitting network t: layer_k_type_t/{matrix, bias, idt} for k = 0, 1, ... and
# final_layer_type_t, or with `mixed` one network, layer_k and final_layer. Hidden layers
# after the first add their input when the widths match. (deepmd-kit's own conversion to
# .dp marks the first layer too, though TensorFlow never adds its input; deepmd-kit follows
# each layer's flag.) The per-type energy bias
# t_bias_atom_e is added after the final layer; graphs without it get zero.
function tf_energy_fitting_tree(g::TFGraph, f::AbstractDict, ntypes::Integer, mixed::Bool)
    get(f, "type", "ener") == "ener" ||
        throw(ArgumentError("TensorFlow fitting \"$(f["type"])\" is not supported; only \"ener\" is"))
    nfp, nap = (hasconstant(g, "fitting_attr/$key") ? Int(constant(g, "fitting_attr/$key")) : 0
                for key in ("dfparam", "daparam"))
    get(f, "use_aparam_as_mask", false) == true &&
        throw(ArgumentError("TensorFlow models with use_aparam_as_mask are not supported"))
    any(!isnothing, something(get(f, "atom_ener", nothing), Any[])) &&
        throw(ArgumentError("TensorFlow models with atom_ener are not supported yet"))
    reject_tot_ener_zero(f)
    activation = get(f, "activation_function", "tanh")
    suffix(t) = mixed ? "" : "_type_$t"
    first_layer = "layer_0$(suffix(0))/matrix"
    hasconstant(g, first_layer) || throw(ArgumentError("fitting network variable $first_layer not found"))
    # The input width, the descriptor's and the parameters', checked against the
    # descriptor's when the model is built.
    n_in = size(constant(g, first_layer), 2)
    dim_descrpt = n_in - nfp - nap
    widths = [n_in; Vector{Int}(f["neuron"])]
    resnet_dt = get(f, "resnet_dt", true)
    function net(t)
        layers = Any[]
        for k in 0:(length(widths) - 2)
            name(var) = "layer_$(k)$(suffix(t))/$var"
            hasconstant(g, name("matrix")) ||
                throw(ArgumentError("fitting network variable $(name("matrix")) not found"))
            residual = k >= 1 && widths[k + 2] == widths[k + 1]
            push!(layers, tf_layer_tree(constant(g, name("matrix")), constant(g, name("bias")),
                                        optional_constant(g, name("idt")), activation, residual))
        end
        push!(layers, tf_layer_tree(constant(g, "final_layer$(suffix(t))/matrix"),
                                    constant(g, "final_layer$(suffix(t))/bias"), nothing, "none", false))
        return tf_fitting_net_tree(layers, activation, resnet_dt)
    end
    bias = hasconstant(g, "fitting_attr/t_bias_atom_e") ? vec(constant(g, "fitting_attr/t_bias_atom_e")) :
                                                          zeros(ntypes)
    networks = mixed ? Any[net(0)] : Any[net(t) for t in 0:(ntypes - 1)]
    trainable = get(f, "trainable", true)
    return Dict{String, Any}(
        "@class" => "Fitting", "type" => "ener", "@version" => 4, "var_name" => "energy",
        "ntypes" => ntypes, "dim_descrpt" => dim_descrpt, "mixed_types" => mixed, "dim_out" => 1,
        "neuron" => f["neuron"], "resnet_dt" => resnet_dt, "numb_fparam" => nfp, "numb_aparam" => nap,
        "dim_case_embd" => 0, "default_fparam" => nothing, "rcond" => get(f, "rcond", nothing),
        "tot_ener_zero" => false,
        "trainable" => trainable isa Bool ? fill(trainable, length(widths)) : trainable,
        "atom_ener" => something(get(f, "atom_ener", nothing), Any[]), "activation_function" => activation,
        "precision" => first(first(networks)["layers"])["precision"], "layer_name" => nothing,
        "use_aparam_as_mask" => false, "spin" => nothing, "exclude_types" => Any[],
        "nets" => tf_collection(networks, mixed ? 0 : 1, ntypes, "fitting_network"),
        "@variables" => Dict{String, Any}(
            "bias_atom_e" => reshape(bias, 1, ntypes),
            "fparam_avg" => nfp == 0 ? nothing : vec(constant(g, "fitting_attr/t_fparam_avg")),
            "fparam_inv_std" => nfp == 0 ? nothing : vec(constant(g, "fitting_attr/t_fparam_istd")),
            "aparam_avg" => nap == 0 ? nothing : vec(constant(g, "fitting_attr/t_aparam_avg")),
            "aparam_inv_std" => nap == 0 ? nothing : vec(constant(g, "fitting_attr/t_aparam_istd")),
            "case_embd" => nothing))
end
