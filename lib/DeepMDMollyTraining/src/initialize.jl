"""Scratch se_e2_a architecture. Widths and sel are explicit. Statistics use the
training data only, padded zeros and a shared angular scale. std_floor defaults
to DeePMD's 0.01. CPU Float64 and Float32 parameters are supported.
`resnet_dt` sets residual time steps in the embedding networks (deepmd-kit's
`descriptor.resnet_dt`) and `fitting_resnet_dt`, which defaults to it, in the fitting networks.
`activation` is a deepmd-kit activation name (default `"tanh"`).
"""
struct SeE2ASpec
    type_map::Vector{String}
    rcut::Float64
    rcut_smth::Float64
    sel::Vector{Int}
    embedding::Vector{Int}
    axis_neuron::Int
    fitting::Vector{Int}
    type_one_side::Bool
    resnet_dt::Bool
    fitting_resnet_dt::Bool
    activation::String
    std_floor::Float64
    precision::DataType
    function SeE2ASpec(; type_map, rcut=6.0, rcut_smth=0.5, sel,
                      embedding=[8, 16, 32], axis_neuron=8, fitting=[32, 32, 32],
                      type_one_side=true, resnet_dt=true, fitting_resnet_dt=resnet_dt,
                      activation::AbstractString="tanh", std_floor=0.01, precision=Float64)
        !isempty(type_map) && length(unique(type_map)) == length(type_map) ||
            throw(ArgumentError("type_map must be nonempty and unique"))
        length(sel) == length(type_map) && all(>=(0), sel) && sum(sel) > 0 ||
            throw(ArgumentError("sel needs one nonnegative count per species"))
        isfinite(rcut) && 0 <= rcut_smth < rcut || throw(ArgumentError("invalid cutoffs"))
        !isempty(embedding) && all(>(0), embedding) && all(>(0), fitting) ||
            throw(ArgumentError("network widths must be positive"))
        0 < axis_neuron <= last(embedding) || throw(ArgumentError("axis_neuron exceeds embedding"))
        act = String(activation)
        DeepMDMolly.activation_function(act)
        isfinite(std_floor) && std_floor > 0 || throw(ArgumentError("invalid std_floor"))
        precision in (Float32, Float64) || throw(ArgumentError("precision must be Float32 or Float64"))
        new(String.(type_map), rcut, rcut_smth, collect(sel), collect(embedding),
            axis_neuron, collect(fitting), type_one_side, resnet_dt, fitting_resnet_dt,
            act, std_floor, precision)
    end
end

function network_tree(rng, input, widths, spec; fitting=false)
    outputs = fitting ? [widths; 1] : widths
    resnet_dt = fitting ? spec.fitting_resnet_dt : spec.resnet_dt
    act = DeepMDMolly.activation_function(spec.activation)
    layers = Any[]
    ni = input
    for (k, no) in enumerate(outputs)
        final = fitting && k == length(outputs)
        timestep = !final && resnet_dt && no in (ni, 2ni)
        layer = DeepMDMolly.DPLayer(ni, no, final ? identity : act;
                                   use_timestep=timestep, resnet=!final)
        p = DeepMDMolly.LuxCore.initialparameters(rng, layer)
        T = spec.precision
        push!(layers, Dict{String, Any}("@class"=>"Layer", "@version"=>2,
            "activation_function"=>final ? "none" : spec.activation, "resnet"=>!final,
            "bias"=>true, "use_timestep"=>timestep, "precision"=>lowercase(string(T)),
            "trainable"=>true, "@variables"=>Dict{String, Any}(
                "w"=>T.(p.weight), "b"=>T.(p.bias),
                "idt"=>timestep ? T.(p.idt) : nothing)))
        ni = no
    end
    tree = Dict{String, Any}("@class"=>fitting ? "FittingNetwork" : "EmbeddingNetwork",
        "@version"=>fitting ? 1 : 2, "in_dim"=>input, "neuron"=>copy(widths),
        "activation_function"=>spec.activation, "resnet_dt"=>resnet_dt,
        "precision"=>lowercase(string(spec.precision)), "layers"=>layers)
    fitting ? (tree["out_dim"]=1; tree["bias_out"]=true) : (tree["bias"]=true)
    tree
end

function scratch_tree(spec, rng)
    nt, ns = length(spec.type_map), sum(spec.sel)
    T = spec.precision
    collection(nets, ndim, kind) = Dict{String, Any}("@class"=>"NetworkCollection",
        "@version"=>1, "ndim"=>ndim, "ntypes"=>nt, "network_type"=>kind, "networks"=>nets)
    descriptor = Dict{String, Any}("@class"=>"Descriptor", "@version"=>2,
        "type"=>"se_e2_a", "rcut"=>spec.rcut, "rcut_smth"=>spec.rcut_smth,
        "sel"=>copy(spec.sel), "neuron"=>copy(spec.embedding), "axis_neuron"=>spec.axis_neuron,
        "resnet_dt"=>spec.resnet_dt, "set_davg_zero"=>false, "activation_function"=>spec.activation,
        "precision"=>lowercase(string(T)), "type_one_side"=>spec.type_one_side,
        "type_map"=>copy(spec.type_map), "exclude_types"=>Any[], "spin"=>nothing,
        "env_protection"=>0.0, "trainable"=>true,
        "env_mat"=>Dict{String, Any}("rcut"=>spec.rcut, "rcut_smth"=>spec.rcut_smth,
                                    "protection"=>0.0, "use_exp_switch"=>false),
        "embeddings"=>collection([network_tree(rng, 1, spec.embedding, spec)
            for _ in 1:(spec.type_one_side ? nt : nt^2)], spec.type_one_side ? 1 : 2, "embedding_network"),
        "@variables"=>Dict{String, Any}("davg"=>zeros(T, 4, ns, nt), "dstd"=>ones(T, 4, ns, nt)))
    dim = last(spec.embedding) * spec.axis_neuron
    fitting = Dict{String, Any}("@class"=>"Fitting", "@version"=>4, "type"=>"ener",
        "var_name"=>"energy", "dim_out"=>1, "ntypes"=>nt, "dim_descrpt"=>dim,
        "neuron"=>copy(spec.fitting), "resnet_dt"=>spec.fitting_resnet_dt, "mixed_types"=>false,
        "activation_function"=>spec.activation, "precision"=>lowercase(string(T)),
        "type_map"=>copy(spec.type_map), "exclude_types"=>Any[], "atom_ener"=>Any[],
        "numb_fparam"=>0, "numb_aparam"=>0, "dim_case_embd"=>0, "default_fparam"=>nothing,
        "tot_ener_zero"=>false, "use_aparam_as_mask"=>false,
        "nets"=>collection([network_tree(rng, dim, spec.fitting, spec; fitting=true)
                           for _ in 1:nt], 1, "fitting_network"),
        "@variables"=>Dict{String, Any}("bias_atom_e"=>zeros(T, 1, nt)))
    model = Dict{String, Any}("@class"=>"Model", "@version"=>2, "type"=>"standard",
        "type_map"=>copy(spec.type_map), "pair_exclude_types"=>Any[], "atom_exclude_types"=>Any[],
        "descriptor"=>descriptor, "fitting"=>fitting,
        "@variables"=>Dict{String, Any}("out_bias"=>zeros(T, 1, nt, 1),
                                      "out_std"=>ones(T, 1, nt, 1)))
    config = Dict{String, Any}("type_map"=>copy(spec.type_map),
        "descriptor"=>Dict{String, Any}("type"=>"se_e2_a", "rcut"=>spec.rcut,
            "rcut_smth"=>spec.rcut_smth, "sel"=>copy(spec.sel), "neuron"=>copy(spec.embedding),
            "axis_neuron"=>spec.axis_neuron, "type_one_side"=>spec.type_one_side,
            "resnet_dt"=>spec.resnet_dt, "activation_function"=>spec.activation,
            "precision"=>lowercase(string(T))),
        "fitting_net"=>Dict{String, Any}("neuron"=>copy(spec.fitting),
            "resnet_dt"=>spec.fitting_resnet_dt, "activation_function"=>spec.activation,
            "precision"=>lowercase(string(T))))
    Dict{String, Any}("model"=>model, "model_def_script"=>config, "backend"=>"DeepMDMollyTraining")
end

function neighbor_stats(frame, spec)
    x, candidates = DeepMDMolly.current_neighbors!(DeepMDMolly.NeighborCache(),
        frame.coords, frame.cell, spec.rcut, 0.0)
    counts = zeros(Int, length(spec.type_map), length(frame.types))
    min_dist = Inf
    for i in eachindex(frame.types)
        for k in candidates.offsets[i]:(candidates.offsets[i + 1] - 1)
            j = candidates.neighbor[k]
            shift = frame.cell === nothing ? zeros(3) : frame.cell * candidates.image[k]
            d = norm(x[:, j] + shift - x[:, i])
            d <= spec.rcut || continue
            d < min_dist && (min_dist = d)
            counts[frame.types[j], i] += 1
        end
    end
    return vec(maximum(counts; dims=2)), min_dist
end

"""Initialize a new architecture with seeded weights and training-split statistics.
Species offsets use the minimum-norm composition fit, or explicit energy_offsets.
Rank deficiency, neighbor truncation and minimum neighbor distance are stored in the
model tree (recording `min_nbor_dist` for [`compress`](@ref)).
"""
function initialize(spec::SeE2ASpec, data; rng=Xoshiro(0), energy_offsets=nothing)
    isempty(data) && throw(ArgumentError("empty initialization data"))
    run = new_run(scratch_tree(spec, rng); precision=spec.precision)
    check_data(run, data)
    nt = length(spec.type_map)
    count_r, sum_r, sq_r, sum_a, sq_a = (zeros(nt) for _ in 1:5)
    compositions = Vector{Float64}[]
    energies = Float64[]
    maximum_neighbors = zeros(Int, nt)
    min_nbor_dist = Inf
    d = run.model.descriptor
    for frame in data
        maximum(frame.types) <= nt || throw(ArgumentError("unknown atom type"))
        prepared = DeepMDMolly.prepare_frame(run.model, run.ps, run.st,
            frame.coords, frame.cell, frame.types)
        nb, ctx = prepared.neighbors, prepared.context
        R = DeepMDMolly.env_matrix(nb.D, nb.mask, d.rcut_smth, d.rcut)
        for t in 1:nt
            r = Float64.(R[1, :, ctx.ranges[t]])
            a = Float64.(R[2:4, :, ctx.ranges[t]])
            count_r[t] += length(r)
            sum_r[t] += sum(r)
            sq_r[t] += sum(abs2, r)
            sum_a[t] += sum(a)
            sq_a[t] += sum(abs2, a)
        end
        cap, mind = neighbor_stats(frame, spec)
        maximum_neighbors = max.(maximum_neighbors, cap)
        mind < min_nbor_dist && (min_nbor_dist = mind)
        if frame.energy !== nothing
            push!(compositions, [count(==(t), frame.types) for t in 1:nt])
            push!(energies, frame.energy)
        end
    end
    mean, std = run.st.descriptor.davg, run.st.descriptor.dstd
    for t in 1:nt
        if count_r[t] == 0
            std[:, :, t] .= 0.1
            continue
        end
        mr = sum_r[t] / count_r[t]
        sr = max(spec.std_floor, sqrt(max(0, sq_r[t] / count_r[t] - mr^2)))
        ma = sum_a[t] / (3count_r[t])
        sa = max(spec.std_floor, sqrt(max(0, sq_a[t] / (3count_r[t]) - ma^2)))
        mean[1, :, t] .= mr
        std[1, :, t] .= sr
        std[2:4, :, t] .= sa
    end
    composition = isempty(compositions) ? zeros(0, nt) : reduce(vcat, transpose.(compositions))
    # For tall matrices, roundoff can push repeated compositions above the
    # default tolerance based on the smaller dimension.
    rtol = max(size(composition)...) * eps(eltype(composition))
    composition_rank = rank(composition; rtol)
    offsets = if energy_offsets === nothing
        composition_rank < nt && @warn "Species energy offsets are underdetermined, using minimum-norm fit" composition_rank ntypes=nt
        isempty(energies) ? zeros(nt) : pinv(composition; rtol) * energies
    else
        length(energy_offsets) == nt && all(isfinite, energy_offsets) ||
            throw(ArgumentError("energy_offsets must have one finite value per species"))
        Float64.(energy_offsets)
    end
    run.st.out_bias .= offsets
    truncated = any(maximum_neighbors .> spec.sel)
    truncated && @warn "Neighbor capacity truncates training environments" maximum_neighbors sel=spec.sel
    isfinite(min_nbor_dist) && (run.tree["min_nbor_dist"] = min_nbor_dist)
    run.tree["training_initialization"] = Dict{String, Any}("composition_rank"=>composition_rank,
        "energy_offsets"=>offsets, "maximum_neighbors"=>maximum_neighbors,
        "neighbor_truncation"=>truncated, "std_floor"=>spec.std_floor,
        "min_nbor_dist"=>isfinite(min_nbor_dist) ? min_nbor_dist : nothing)
    run.rng = owned_rng(rng)
    run
end
