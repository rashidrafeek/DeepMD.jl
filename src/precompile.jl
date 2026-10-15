# Precompilation workload: build small se_e2_a models from serialized trees, as `.dp`
# files would give, and evaluate energies and forces, so the first evaluation in a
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

function toy_model_tree(rng; type_one_side::Bool)
    ntypes, sel, axis = 2, [6, 6], 2
    neurons = [2, 4, 8]
    nnei = sum(sel)
    davg = zeros(4, nnei, ntypes)
    davg[1, :, :] .= 0.1
    descriptor = Dict{String, Any}(
        "type" => "se_e2_a", "rcut" => 3.0, "rcut_smth" => 0.5, "sel" => sel,
        "axis_neuron" => axis, "type_one_side" => type_one_side, "env_protection" => 0.0,
        "exclude_types" => Any[], "spin" => nothing, "env_mat" => Dict{String, Any}(),
        "embeddings" => toy_collection([toy_net_tree(rng, 1, neurons, nothing)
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

PrecompileTools.@setup_workload begin
    rng = Xoshiro(0)
    x = [0.0 1.2 0.1 1.4 2.2; 0.0 0.3 1.3 1.1 0.4; 0.0 0.2 0.4 1.5 1.2]
    cell = [4.0 0 0; 0 4.0 0; 0 0 4.0]
    types = [1, 2, 2, 1, 2]
    PrecompileTools.@compile_workload begin
        for type_one_side in (true, false)
            path = joinpath(mktempdir(), "toy.dp")
            write_dp(path, Dict{String, Any}("model" => toy_model_tree(rng; type_one_side)))
            pot = DeepPotential(path)
            evaluate(pot, x, cell, types)
            evaluate(pot, x, nothing, types; atomic=true)
            evaluate(pot, x, cell, types; forces=false)
        end
    end
end
