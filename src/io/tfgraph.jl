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
[`read_dp`](@ref) gives for a `.dp` file. Energy models with the `se_e2_a` descriptor are
supported, including compressed ones (`dp compress`), whose embedding networks are
tables. The graph must hold its training input, as models frozen by recent deepmd-kit
versions do.

An uncompressed model's tree can be saved with [`write_dp`](@ref) and used by deepmd-kit.
A compressed model's tree holds the tables in a form only DeepMDMolly reads.
"""
function read_pb(path::AbstractString)
    g = TFGraph(path)
    hasconstant(g, "train_attr/training_script") ||
        throw(ArgumentError("$path has no training script (train_attr/training_script); " *
                            "freeze it with a recent deepmd-kit"))
    script = JSON.parse(constant(g, "train_attr/training_script"); dicttype=Dict{String, Any})
    return Dict{String, Any}("model" => tf_model_tree(g, script["model"]))
end

function tf_model_tree(g::TFGraph, model::AbstractDict)
    kind = hasconstant(g, "model_attr/model_type") ? constant(g, "model_attr/model_type") : "?"
    kind == "ener" || throw(ArgumentError("TensorFlow model type \"$kind\" is not supported; only energy models are"))
    for key in ("use_srtab", "spin", "modifier")
        get(model, key, nothing) === nothing ||
            throw(ArgumentError("TensorFlow models with $key are not supported"))
    end
    type_map = String.(split(constant(g, "model_attr/tmap")))
    ntypes = Int(constant(g, "descrpt_attr/ntypes"))
    length(type_map) == ntypes || throw(ArgumentError("type map $type_map does not have $ntypes types"))
    descriptor = tf_se_e2_a_tree(g, model["descriptor"], ntypes)
    ng = model["descriptor"]["neuron"][end]
    fitting = tf_energy_fitting_tree(g, model["fitting_net"], ntypes,
                                     ng * get(model["descriptor"], "axis_neuron", 4))
    return Dict{String, Any}(
        "@class" => "Model", "type" => "standard", "type_map" => type_map,
        "atom_exclude_types" => Any[], "pair_exclude_types" => Any[],
        "descriptor" => descriptor, "fitting" => fitting,
        "@variables" => Dict{String, Any}("out_bias" => zeros(1, ntypes, 1)))
end

function tf_layer_tree(w, b, idt, activation, resnet)
    vars = Dict{String, Any}("w" => w, "b" => vec(b), "idt" => idt === nothing ? nothing : vec(idt))
    return Dict{String, Any}("@class" => "Layer", "activation_function" => activation,
                             "resnet" => resnet, "@variables" => vars)
end

optional_constant(g::TFGraph, name) = hasconstant(g, name) ? constant(g, name) : nothing

function tf_se_e2_a_tree(g::TFGraph, d::AbstractDict, ntypes::Integer)
    kind = get(d, "type", "?")
    kind in ("se_e2_a", "se_a") ||
        throw(ArgumentError("descriptor \"$kind\" in TensorFlow models is not supported yet; supported: se_e2_a"))
    sel = Vector{Int}(vec(constant(g, "descrpt_attr/sel")))
    nnei = sum(sel)
    one_side = get(d, "type_one_side", false)
    nnets = one_side ? ntypes : ntypes^2
    tables = filter(((name, node),) -> node.op == "TabulateFusionSeA", g.nodes)
    networks = if isempty(tables)
        tf_embedding_networks(g, d, ntypes, one_side)
    else
        tf_tabulated_networks(g, tables, ntypes, one_side)
    end
    length(networks) == nnets || throw(ArgumentError("expected $nnets embedding networks, found $(length(networks))"))
    return Dict{String, Any}(
        "type" => "se_e2_a", "rcut" => constant(g, "descrpt_attr/rcut"),
        "rcut_smth" => get(d, "rcut_smth", 0.5), "sel" => sel,
        "axis_neuron" => get(d, "axis_neuron", 4), "type_one_side" => one_side,
        "env_protection" => 0.0, "exclude_types" => get(d, "exclude_types", Any[]),
        "spin" => nothing, "env_mat" => Dict{String, Any}(),
        "embeddings" => Dict{String, Any}("@class" => "NetworkCollection", "networks" => networks),
        "@variables" => Dict{String, Any}(
            "davg" => reshape(constant(g, "descrpt_attr/t_avg"), 4, nnei, ntypes),
            "dstd" => reshape(constant(g, "descrpt_attr/t_std"), 4, nnei, ntypes)))
end

# Network (ti, tj) (center type ti, neighbor type tj, 0-based) is in scope
# filter_type_ti, or filter_type_all with type_one_side, with variables named
# matrix_l_tj, bias_l_tj and idt_l_tj for layers l = 1, 2, ...
function tf_embedding_networks(g::TFGraph, d::AbstractDict, ntypes::Integer, one_side::Bool)
    activation = get(d, "activation_function", "tanh")
    function net(scope, tj)
        layers = Any[]
        for l in 1:length(d["neuron"])
            name(var) = "$scope/$(var)_$(l)_$(tj)"
            hasconstant(g, name("matrix")) ||
                throw(ArgumentError("embedding network variable $(name("matrix")) not found"))
            push!(layers, tf_layer_tree(constant(g, name("matrix")), constant(g, name("bias")),
                                        optional_constant(g, name("idt")), activation, true))
        end
        return Dict{String, Any}("layers" => layers)
    end
    one_side && return Any[net("filter_type_all", tj) for tj in 0:(ntypes - 1)]
    return Any[net("filter_type_$ti", tj) for tj in 0:(ntypes - 1) for ti in 0:(ntypes - 1)]
end

# A compressed graph evaluates network (ti, tj) with the tj-th TabulateFusionSeA op
# (suffixes none, _1, _2, ...) in scope filter_type_ti or filter_type_all. Its inputs are
# the table and the table's range and strides.
function tf_tabulated_networks(g::TFGraph, tables, ntypes::Integer, one_side::Bool)
    networks = Vector{Any}(nothing, one_side ? ntypes : ntypes^2)
    for (name, node) in tables
        m = match(r"^filter_type_(\d+|all)/TabulateFusionSeA(?:_(\d+))?$", name)
        m === nothing && throw(ArgumentError("unexpected tabulation op \"$name\""))
        (m[1] == "all") == one_side || throw(ArgumentError("tabulation op \"$name\" does not match type_one_side = $one_side"))
        tj = m[2] === nothing ? 0 : parse(Int, m[2])
        index = one_side ? tj + 1 : parse(Int, m[1]) + 1 + tj * ntypes
        info = constant(g, node.inputs[2])   # lower, upper, extrapolation end, stride0, stride1, check
        networks[index] = Dict{String, Any}(
            "@class" => "TabulatedEmbedding", "lower" => info[1], "upper" => info[2],
            "xmax" => info[3], "stride0" => info[4], "stride1" => info[5],
            "@variables" => Dict{String, Any}("coefficients" => constant(g, node.inputs[1])))
    end
    any(isnothing, networks) && throw(ArgumentError("compressed graph lacks some embedding tables"))
    return networks
end

# Fitting network t: layer_k_type_t/{matrix, bias, idt} for k = 0, 1, ... and
# final_layer_type_t. Hidden layers after the first add their input when the widths
# match. The per-type energy bias t_bias_atom_e is added after the final layer; graphs
# without it get zero.
function tf_energy_fitting_tree(g::TFGraph, f::AbstractDict, ntypes::Integer, dim_descrpt::Integer)
    get(f, "type", "ener") == "ener" ||
        throw(ArgumentError("TensorFlow fitting \"$(f["type"])\" is not supported; only \"ener\" is"))
    for key in ("fitting_attr/dfparam", "fitting_attr/daparam")
        hasconstant(g, key) && constant(g, key) != 0 &&
            throw(ArgumentError("TensorFlow models with frame or atomic parameters are not supported yet"))
    end
    any(!isnothing, get(f, "atom_ener", Any[])) &&
        throw(ArgumentError("TensorFlow models with atom_ener are not supported yet"))
    activation = get(f, "activation_function", "tanh")
    widths = [dim_descrpt; Vector{Int}(f["neuron"])]
    function net(t)
        layers = Any[]
        for k in 0:(length(widths) - 2)
            name(var) = "layer_$(k)_type_$(t)/$var"
            hasconstant(g, name("matrix")) ||
                throw(ArgumentError("fitting network variable $(name("matrix")) not found"))
            residual = k >= 1 && widths[k + 2] == widths[k + 1]
            push!(layers, tf_layer_tree(constant(g, name("matrix")), constant(g, name("bias")),
                                        optional_constant(g, name("idt")), activation, residual))
        end
        push!(layers, tf_layer_tree(constant(g, "final_layer_type_$(t)/matrix"),
                                    constant(g, "final_layer_type_$(t)/bias"), nothing, "none", false))
        return Dict{String, Any}("layers" => layers)
    end
    bias = hasconstant(g, "fitting_attr/t_bias_atom_e") ? vec(constant(g, "fitting_attr/t_bias_atom_e")) :
                                                          zeros(ntypes)
    return Dict{String, Any}(
        "type" => "ener", "dim_descrpt" => dim_descrpt, "mixed_types" => false,
        "numb_fparam" => 0, "numb_aparam" => 0, "exclude_types" => Any[],
        "nets" => Dict{String, Any}("@class" => "NetworkCollection", "networks" => Any[net(t) for t in 0:(ntypes - 1)]),
        "@variables" => Dict{String, Any}("bias_atom_e" => reshape(bias, 1, ntypes)))
end
