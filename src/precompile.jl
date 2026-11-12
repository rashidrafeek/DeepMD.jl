# Precompilation workload: build small models of each main descriptor from serialized trees,
# as `.dp` files would give, and evaluate energies and forces, so the first evaluation in a
# session does not wait for compilation.

function toy_layer_tree(rng, n_in, n_out, activation, resnet, timestep; bias::Bool=true)
    vars = Dict{String, Any}("w" => randn(rng, n_out, n_in), "b" => bias ? randn(rng, n_out) : nothing,
                             "idt" => timestep ? randn(rng, n_out) : nothing)
    return Dict{String, Any}("@class" => "Layer", "activation_function" => activation,
                             "resnet" => resnet, "@variables" => vars)
end

function toy_net_tree(rng, n_in, neurons, n_out; activation="tanh")
    layers = Any[]
    widths = [n_in; neurons]
    for k in 1:length(neurons)
        timestep = widths[k + 1] in (widths[k], 2 * widths[k])
        push!(layers, toy_layer_tree(rng, widths[k], widths[k + 1], activation, true, timestep))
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

# The linear layers of the message-passing blocks, which apply any activation themselves.
toy_linear(rng, n_in, n_out; bias::Bool=true) = toy_layer_tree(rng, n_in, n_out, "none", false, false; bias)

toy_type_embedding(rng, ntypes, width) =
    Dict{String, Any}("embedding" => Dict{String, Any}(
        "layers" => [toy_layer_tree(rng, ntypes, width, "linear", false, false; bias=false)]))

toy_residuals(rng, n, count) = [randn(rng, n) for _ in 1:count]

function toy_statistics(nnei, ntypes)
    davg = zeros(4, nnei, ntypes)
    davg[1, :, :] .= 0.1
    return Dict{String, Any}("davg" => davg, "dstd" => ones(4, nnei, ntypes))
end

# A mixed-types model with a case embedding and three hidden fitting layers, as deepmd-kit's
# pretrained models have.
function toy_mixed_model_tree(rng, descriptor, dim_descrpt, activation; numb_fparam::Integer=0)
    ntypes, ncase = 2, 2
    fitting = Dict{String, Any}(
        "type" => "ener", "dim_descrpt" => dim_descrpt, "mixed_types" => true, "exclude_types" => Any[],
        "numb_fparam" => numb_fparam, "default_fparam" => numb_fparam == 0 ? nothing : zeros(numb_fparam),
        "dim_case_embd" => ncase,
        "nets" => toy_collection([toy_net_tree(rng, dim_descrpt + numb_fparam + ncase, [8, 8, 8], 1; activation)]),
        "@variables" => Dict{String, Any}("bias_atom_e" => zeros(1, ntypes), "case_embd" => randn(rng, ncase)))
    return Dict{String, Any}("@class" => "Model", "type" => "standard", "type_map" => ["A", "B"],
                             "descriptor" => descriptor, "fitting" => fitting,
                             "@variables" => Dict{String, Any}("out_bias" => zeros(1, ntypes, 1)))
end

# A DPA-3 model with the options of deepmd-kit's pretrained ones. Code compiled for it serves
# any model with the same activation, edge embedding and charge and spin embedding.
function toy_dpa3_tree(rng; use_dist::Bool, sequential::Bool, charge_spin::Bool, numb_fparam::Integer=0)
    ntypes, n_dim, e_dim, a_dim, axis, e_sel, a_sel, nlayers = 2, 8, 4, 4, 2, 24, 12, 2
    activation = "custom_silu:3.0"
    n_angle, e_angle = a_dim, a_dim    # a_compress_rate 1, a_compress_e_rate 2
    angle_width = a_dim + n_angle + 2 * e_angle
    linear(n_in, n_out; bias::Bool=true) = toy_linear(rng, n_in, n_out; bias)
    layer() = Dict{String, Any}(
        "activation_function" => activation, "e_sel" => [e_sel], "a_sel" => a_sel, "n_dim" => n_dim, "e_dim" => e_dim,
        "a_dim" => a_dim, "a_compress_rate" => 1, "a_compress_e_rate" => 2, "a_compress_use_split" => true,
        "use_dynamic_sel" => true, "sel_reduce_factor" => 2.0, "update_angle" => true, "axis_neuron" => axis,
        "n_multi_edge_message" => 1, "smooth_edge_update" => true, "sequential_update" => sequential,
        "update_style" => "res_residual", "node_self_mlp" => linear(n_dim, n_dim),
        "node_sym_linear" => linear((n_dim + e_dim) * axis, n_dim), "node_edge_linear" => linear(2n_dim + e_dim, n_dim),
        "edge_self_linear" => linear(2n_dim + e_dim, e_dim), "edge_angle_linear1" => linear(angle_width, e_dim),
        "edge_angle_linear2" => linear(e_dim, e_dim), "angle_self_linear" => linear(angle_width, a_dim),
        "@variables" => Dict{String, Any}("n_residual" => toy_residuals(rng, n_dim, 3),
                                          "e_residual" => toy_residuals(rng, e_dim, 2),
                                          "a_residual" => toy_residuals(rng, a_dim, 1)))
    descriptor = Dict{String, Any}(
        "type" => "dpa3", "activation_function" => activation, "concat_output_tebd" => false, "exclude_types" => Any[],
        "env_protection" => 0.0, "type_embedding" => toy_type_embedding(rng, ntypes, n_dim),
        "repflow_args" => Dict{String, Any}(
            "n_dim" => n_dim, "e_rcut" => 3.0, "e_rcut_smth" => 2.5, "e_sel" => e_sel, "a_rcut" => 2.5,
            "a_rcut_smth" => 2.0, "a_sel" => a_sel, "use_exp_switch" => true, "edge_init_use_dist" => use_dist),
        "repflow_variable" => Dict{String, Any}(
            "edge_embd" => linear(1, e_dim), "angle_embd" => linear(1, a_dim; bias=false),
            "repflow_layers" => [layer() for _ in 1:nlayers], "@variables" => toy_statistics(e_sel, ntypes)))
    if charge_spin
        merge!(descriptor, Dict{String, Any}(
            "add_chg_spin_ebd" => true, "default_chg_spin" => [0, 1], "chg_embedding" => toy_type_embedding(rng, 20, n_dim),
            "spin_embedding" => toy_type_embedding(rng, 10, n_dim), "mix_cs_mlp" => linear(2n_dim, n_dim)))
    end
    return toy_mixed_model_tree(rng, descriptor, n_dim, activation; numb_fparam)
end

# A DPA-2 model with the options of deepmd-kit's pretrained one: a three-body block, and
# repformer layers with g2 attention (but for the last, which only updates g1).
function toy_dpa2_tree(rng)
    ntypes, tebd, axis, g1, g2, nsel, nsel_rf, nlayers = 2, 4, 2, 8, 4, 24, 8, 3
    neurons, heads, hidden = [2, 4, 8], 2, 2
    linear(n_in, n_out; bias::Bool=true) = toy_linear(rng, n_in, n_out; bias)
    function layer(k)
        update_g2 = k < nlayers
        tree = Dict{String, Any}(
            "activation_function" => "tanh", "update_chnnl_2" => update_g2, "update_g2_has_attn" => update_g2,
            "update_h2" => false, "axis_neuron" => axis, "update_g1_has_conv" => true, "update_g1_has_drrd" => true,
            "update_g1_has_grrg" => true, "update_g1_has_attn" => false, "update_g2_has_g1g1" => false,
            "attn1_hidden" => hidden, "attn1_nhead" => heads, "attn2_hidden" => hidden, "attn2_nhead" => heads,
            "attn2_has_gate" => true, "update_style" => "res_residual", "smooth" => true, "use_sqrt_nnei" => true,
            "g1_out_conv" => true, "g1_out_mlp" => true, "ln_eps" => 1e-5, "g2_dim" => g2,
            "linear1" => linear((g1 + g2) * axis, g1), "g1_self_mlp" => linear(g1, g1),
            "proj_g1g2" => linear(g2, g1; bias=false),
            "@variables" => Dict{String, Any}("g1_residual" => toy_residuals(rng, g1, 3),
                                              "g2_residual" => toy_residuals(rng, g2, update_g2 ? 2 : 0),
                                              "h2_residual" => Any[]))
        update_g2 && merge!(tree, Dict{String, Any}(
            "linear2" => linear(g2, g2),
            "attn2g_map" => Dict{String, Any}("mapqk" => linear(g2, 2 * hidden * heads; bias=false)),
            "attn2_mh_apply" => Dict{String, Any}("mapv" => linear(g2, g2 * heads; bias=false),
                                                  "head_map" => linear(g2 * heads, g2)),
            "attn2_lm" => Dict{String, Any}("@variables" => Dict{String, Any}("w" => ones(g2), "b" => zeros(g2)))))
        return tree
    end
    width = neurons[end] * axis + neurons[end]
    embeddings() = toy_collection([toy_net_tree(rng, 1 + 2tebd, neurons, nothing)])
    env_mat = Dict{String, Any}("use_exp_switch" => false)
    descriptor = Dict{String, Any}(
        "type" => "dpa2", "@version" => 3, "exclude_types" => Any[], "env_protection" => 0.0, "smooth" => true,
        "concat_output_tebd" => true, "add_tebd_to_repinit_out" => false,
        "type_embedding" => toy_type_embedding(rng, ntypes, tebd),
        "repinit_args" => Dict{String, Any}(
            "nsel" => nsel, "rcut" => 3.0, "rcut_smth" => 0.5, "axis_neuron" => axis, "tebd_input_mode" => "concat",
            "type_one_side" => false, "use_three_body" => true, "three_body_sel" => nsel_rf, "three_body_rcut" => 2.5,
            "three_body_rcut_smth" => 2.0),
        "repformer_args" => Dict{String, Any}(
            "rcut" => 2.5, "rcut_smth" => 2.0, "nsel" => nsel_rf, "g1_dim" => g1, "activation_function" => "tanh",
            "direct_dist" => false, "update_style" => "res_residual"),
        "repinit_variable" => Dict{String, Any}("embeddings" => embeddings(), "env_mat" => env_mat,
                                                "@variables" => toy_statistics(nsel, ntypes)),
        "repinit_three_body_variable" => Dict{String, Any}("embeddings" => embeddings(), "env_mat" => env_mat,
                                                           "@variables" => toy_statistics(nsel_rf, ntypes)),
        "repformers_variable" => Dict{String, Any}("g2_embd" => linear(1, g2), "env_mat" => env_mat,
                                                   "repformer_layers" => [layer(k) for k in 1:nlayers],
                                                   "@variables" => toy_statistics(nsel_rf, ntypes)),
        "g1_shape_tranform" => linear(width, g1; bias=false))
    return toy_mixed_model_tree(rng, descriptor, g1 + tebd, "tanh")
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

# Whether to precompile DPA-2 and DPA-3, which costs most of the precompilation time and
# cache size; without it, their first call in a session compiles them. Set with
# `Preferences.set_preferences!(DeepMDMolly, "precompile_message_passing" => false)` and
# restart Julia (PrecompileTools' own "precompile_workload" preference skips all of it).
const PRECOMPILE_MESSAGE_PASSING = Preferences.@load_preference("precompile_message_passing", true)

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
            evaluate(x, cell, types, pot)
            evaluate(x, nothing, types, pot; atomic=true)
            evaluate(x, cell, types, pot; forces=false)
        end
        for strip in (false, true)
            path = joinpath(mktempdir(), "toy.dp")
            write_dp(path, Dict{String, Any}("model" => toy_dpa1_tree(rng; strip)))
            pot = DeepPotential(path)
            evaluate(x, cell, types, pot)
            evaluate(x, nothing, types, pot; atomic=true)
        end
        # As deepmd-kit's pretrained DPA-3.3-1M, DPA-3.2-5M and DPA-3.1-3M, in the single
        # precision they are stored in as well.
        if PRECOMPILE_MESSAGE_PASSING
            for (use_dist, sequential, charge_spin, numb_fparam) in ((true, true, true, 0), (true, false, false, 2),
                                                                     (false, false, false, 0))
                path = joinpath(mktempdir(), "toy.dp")
                write_dp(path, Dict{String, Any}("model" => toy_dpa3_tree(rng; use_dist, sequential, charge_spin, numb_fparam)))
                parameters = charge_spin ? (; charge_spin=(0, 1)) : numb_fparam > 0 ? (; fparam=zeros(numb_fparam)) : (;)
                for precision in (Float64, Float32)
                    pot = DeepPotential(path; precision)
                    evaluate(x, cell, types, pot)
                    evaluate(x, cell, types, pot; parameters...)
                end
            end
            path = joinpath(mktempdir(), "toy.dp")
            write_dp(path, Dict{String, Any}("model" => toy_dpa2_tree(rng)))
            for precision in (Float64, Float32)
                evaluate(x, cell, types, DeepPotential(path; precision))
            end
        end
        for compressed in (false, true)
            path = joinpath(mktempdir(), "toy.pb")
            write(path, toy_graph_bytes(rng; compressed))
            evaluate(x, cell, types, DeepPotential(path))
        end
    end
end
