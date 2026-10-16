# Precompilation workload: build small se_e2_a and DPA-1 models from serialized trees, as
# `.dp` files would give, and evaluate energies and forces, so the first evaluation in a
# session does not wait for compilation.

function toy_layer_tree(rng, n_in, n_out, activation, resnet, timestep)
    vars = Dict{String, Any}("w" => randn(rng, n_out, n_in), "b" => randn(rng, n_out),
                             "idt" => timestep ? randn(rng, n_out) : nothing)
    return Dict{String, Any}("@class" => "Layer", "activation_function" => activation,
                             "resnet" => resnet, "@variables" => vars)
end

function toy_net_tree(rng, n_in, neurons, n_out)
    layers = Any[]
    widths = [n_in; neurons]
    for k in 1:length(neurons)
        timestep = widths[k + 1] in (widths[k], 2 * widths[k])
        push!(layers, toy_layer_tree(rng, widths[k], widths[k + 1], "tanh", true, timestep))
    end
    n_out === nothing ||
        push!(layers, toy_layer_tree(rng, widths[end], n_out, "none", false, false))
    return Dict{String, Any}("layers" => layers)
end

toy_collection(nets) = Dict{String, Any}("@class" => "NetworkCollection", "networks" => nets)

# A compressed embedding network: tables over [-1, 2) in steps of 0.1, then to 10 in steps of 1.
toy_table_tree(rng, n_out) =
    Dict{String, Any}("@class" => "TabulatedEmbedding", "lower" => -1.0, "upper" => 2.0,
                      "xmax" => 10.0, "stride0" => 0.1, "stride1" => 1.0,
                      "@variables" => Dict{String, Any}("coefficients" => randn(rng, 6 * n_out, 38)))

function toy_model_tree(rng; type_one_side::Bool, compressed::Bool=false)
    ntypes, sel, axis = 2, [6, 6], 2
    neurons = [2, 4, 8]
    nnei = sum(sel)
    davg = zeros(4, nnei, ntypes)
    davg[1, :, :] .= 0.1
    descriptor = Dict{String, Any}(
        "type" => "se_e2_a", "rcut" => 3.0, "rcut_smth" => 0.5, "sel" => sel,
        "axis_neuron" => axis, "type_one_side" => type_one_side, "env_protection" => 0.0,
        "exclude_types" => Any[], "spin" => nothing, "env_mat" => Dict{String, Any}(),
        "embeddings" => toy_collection([compressed ? toy_table_tree(rng, neurons[end]) :
                                                     toy_net_tree(rng, 1, neurons, nothing)
                                        for _ in 1:(type_one_side ? ntypes : ntypes^2)]),
        "@variables" => Dict{String, Any}("davg" => davg, "dstd" => ones(4, nnei, ntypes)))
    fitting = Dict{String, Any}(
        "type" => "ener", "dim_descrpt" => axis * neurons[end], "mixed_types" => false,
        "exclude_types" => Any[], "nets" => toy_collection([toy_net_tree(rng, axis * neurons[end], [8, 8, 8], 1)
                                                         for _ in 1:ntypes]),
        "@variables" => Dict{String, Any}("bias_atom_e" => zeros(1, ntypes)))
    return Dict{String, Any}("@class" => "Model", "type" => "standard", "type_map" => ["A", "B"],
                             "descriptor" => descriptor, "fitting" => fitting,
                             "@variables" => Dict{String, Any}("out_bias" => zeros(1, ntypes, 1)))
end

# A DPA-1 model: concat mode with masked attention (dpa1), or strip mode with smooth
# attention (se_atten_v2).
function toy_dpa1_tree(rng; strip::Bool)
    ntypes, nnei, tebd, neurons, axis, hidden = 2, 12, 4, [2, 4, 8], 2, 4
    ng = neurons[end]
    davg = zeros(4, nnei, ntypes)
    davg[1, :, :] .= 0.1
    attention = Dict{String, Any}(
        "attention_layer" => Dict{String, Any}(
            "num_heads" => 1, "hidden_dim" => hidden, "temperature" => nothing,
            "scaling_factor" => 1.0, "normalize" => true, "dotr" => true, "smooth" => strip,
            "in_proj" => toy_layer_tree(rng, ng, 3 * hidden, "none", false, false),
            "out_proj" => toy_layer_tree(rng, hidden, ng, "none", false, false)),
        "attn_layer_norm" => Dict{String, Any}(
            "eps" => 1e-5, "@variables" => Dict{String, Any}("w" => ones(ng), "b" => zeros(ng))))
    descriptor = Dict{String, Any}(
        "type" => strip ? "se_atten_v2" : "dpa1", "rcut" => 3.0, "rcut_smth" => 0.5,
        "sel" => [nnei], "axis_neuron" => axis, "type_one_side" => false,
        "tebd_input_mode" => strip ? "strip" : "concat", "smooth_type_embedding" => strip,
        "concat_output_tebd" => true, "env_protection" => 0.0, "exclude_types" => Any[],
        "spin" => nothing, "env_mat" => Dict{String, Any}(),
        "type_embedding" => Dict{String, Any}("embedding" => Dict{String, Any}(
            "layers" => [toy_layer_tree(rng, ntypes, tebd, "linear", true, false)])),
        "embeddings" => toy_collection([toy_net_tree(rng, strip ? 1 : 1 + 2 * tebd, neurons, nothing)]),
        "attention_layers" => Dict{String, Any}("attention_layers" => [attention]),
        "@variables" => Dict{String, Any}("davg" => davg, "dstd" => ones(4, nnei, ntypes)))
    strip && (descriptor["embeddings_strip"] = toy_collection([toy_net_tree(rng, 2 * tebd, neurons, nothing)]))
    fitting = Dict{String, Any}(
        "type" => "ener", "dim_descrpt" => axis * ng + tebd, "mixed_types" => true,
        "exclude_types" => Any[], "nets" => toy_collection([toy_net_tree(rng, axis * ng + tebd, [8, 8, 8], 1)]),
        "@variables" => Dict{String, Any}("bias_atom_e" => zeros(1, ntypes)))
    return Dict{String, Any}("@class" => "Model", "type" => "standard", "type_map" => ["A", "B"],
                             "descriptor" => descriptor, "fitting" => fitting,
                             "@variables" => Dict{String, Any}("out_bias" => zeros(1, ntypes, 1)))
end

# A toy deepmd-kit TensorFlow graph with the constants `read_pb` reads, as protobuf bytes.
function pb_varint(n::Integer)
    bytes = UInt8[]
    while n >= 0x80
        push!(bytes, UInt8(n & 0x7f) | 0x80)
        n >>= 7
    end
    return push!(bytes, UInt8(n))
end
pb_field(field, value::Integer) = [pb_varint(field << 3); pb_varint(value)]
pb_field(field, value::AbstractVector{UInt8}) = [pb_varint(field << 3 | 2); pb_varint(length(value)); value]
pb_field(field, value::AbstractString) = pb_field(field, Vector{UInt8}(value))

pb_tensor(value::AbstractString) = [pb_field(1, 7); pb_field(2, UInt8[]); pb_field(8, value)]
# Julia arrays are written with their axes reversed, as `read_pb` reads them back.
function pb_tensor(value::Union{Real, AbstractArray{<:Real}})
    int = eltype(value) <: Integer
    data = int ? Int32.(vec([value;])) : Float64.(vec([value;]))
    shape = reduce(vcat, (pb_field(2, pb_field(1, d)) for d in reverse(size(value))); init=UInt8[])
    return [pb_field(1, int ? 3 : 2); pb_field(2, shape); pb_field(4, collect(reinterpret(UInt8, data)))]
end

function pb_node(name, op; inputs=String[], value=nothing)
    fields = [pb_field(1, name); pb_field(2, op); reduce(vcat, pb_field.(3, inputs); init=UInt8[])]
    value === nothing ||
        append!(fields, pb_field(5, [pb_field(1, "value"); pb_field(2, pb_field(8, pb_tensor(value)))]))
    return pb_field(1, fields)
end

function toy_graph_bytes(rng; compressed::Bool)
    ntypes, sel, neurons, axis, fitting = 2, [6, 6], [2, 4, 8], 2, [8, 8, 8]
    script = Dict("model" => Dict(
        "descriptor" => Dict("type" => "se_e2_a", "rcut_smth" => 0.5, "neuron" => neurons,
                             "axis_neuron" => axis, "type_one_side" => false),
        "fitting_net" => Dict("neuron" => fitting, "resnet_dt" => true)))
    nnei = sum(sel)
    davg = zeros(4 * nnei, ntypes)
    davg[1:4:end, :] .= 0.1
    consts = Dict{String, Any}(
        "train_attr/training_script" => JSON.json(script), "model_attr/tmap" => "A B",
        "model_attr/model_type" => "ener", "descrpt_attr/rcut" => 3.0,
        "descrpt_attr/ntypes" => Int32(ntypes), "descrpt_attr/sel" => Int32.(sel),
        "descrpt_attr/t_avg" => davg, "descrpt_attr/t_std" => ones(4 * nnei, ntypes),
        "fitting_attr/t_bias_atom_e" => zeros(ntypes), "fitting_attr/dfparam" => Int32(0))
    bytes = UInt8[]
    for ti in 0:(ntypes - 1), tj in 0:(ntypes - 1)
        scope = "filter_type_$ti"
        if compressed
            table, info = "table_$(ti)_$tj", "info_$(ti)_$tj"
            consts[table] = randn(rng, 6 * neurons[end], 38)
            consts[info] = [-1.0, 2.0, 10.0, 0.1, 1.0, -1.0]
            name = tj == 0 ? "$scope/TabulateFusionSeA" : "$scope/TabulateFusionSeA_$tj"
            append!(bytes, pb_node(name, "TabulateFusionSeA"; inputs=[table, info, "em_x", "em"]))
        else
            for (l, (n_in, n_out)) in enumerate(zip([1; neurons[1:(end - 1)]], neurons))
                consts["$scope/matrix_$(l)_$tj"] = randn(rng, n_out, n_in)
                consts["$scope/bias_$(l)_$tj"] = randn(rng, n_out)
            end
        end
    end
    widths = [axis * neurons[end]; fitting]
    for t in 0:(ntypes - 1)
        for k in 0:(length(fitting) - 1)
            consts["layer_$(k)_type_$t/matrix"] = randn(rng, widths[k + 2], widths[k + 1])
            consts["layer_$(k)_type_$t/bias"] = randn(rng, widths[k + 2])
            k >= 1 && (consts["layer_$(k)_type_$t/idt"] = randn(rng, widths[k + 2]))
        end
        consts["final_layer_type_$t/matrix"] = randn(rng, 1, widths[end])
        consts["final_layer_type_$t/bias"] = randn(rng, 1)
    end
    for (name, value) in consts
        append!(bytes, pb_node(name, "Const"; value))
    end
    return bytes
end

PrecompileTools.@setup_workload begin
    rng = Xoshiro(0)
    x = [0.0 1.2 0.1 1.4 2.2; 0.0 0.3 1.3 1.1 0.4; 0.0 0.2 0.4 1.5 1.2]
    cell = [4.0 0 0; 0 4.0 0; 0 0 4.0]
    types = [1, 2, 2, 1, 2]
    PrecompileTools.@compile_workload begin
        for (type_one_side, compressed) in ((true, false), (false, false), (false, true))
            path = joinpath(mktempdir(), "toy.dp")
            write_dp(path, Dict{String, Any}("model" => toy_model_tree(rng; type_one_side, compressed)))
            pot = DeepPotential(path)
            evaluate(pot, x, cell, types)
            evaluate(pot, x, nothing, types; atomic=true)
            evaluate(pot, x, cell, types; forces=false)
        end
        for strip in (false, true)
            path = joinpath(mktempdir(), "toy.dp")
            write_dp(path, Dict{String, Any}("model" => toy_dpa1_tree(rng; strip)))
            pot = DeepPotential(path)
            evaluate(pot, x, cell, types)
            evaluate(pot, x, nothing, types; atomic=true)
        end
        for compressed in (false, true)
            path = joinpath(mktempdir(), "toy.pb")
            write(path, toy_graph_bytes(rng; compressed))
            evaluate(DeepPotential(path), x, cell, types)
        end
    end
end
