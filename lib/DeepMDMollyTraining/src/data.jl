struct DataSetPart
    path::String
    types::Vector{Int}
    periodic::Bool
    nframes::Int
end

struct DataSystem
    root::String
    local_names::Union{Nothing, Vector{String}}
    ids::Vector{Int}
    periodic::Bool
    sets::Vector{String}
end

function read_system(root)
    local_map = joinpath(root, "type_map.raw")
    names = isfile(local_map) ? String.(split(read(local_map, String))) : nothing
    ids = parse.(Int, split(read(joinpath(root, "type.raw"), String)))
    sets = sort(filter(p -> isdir(p) && startswith(basename(p), "set."),
                       readdir(root; join=true)))
    # deepmd-kit's mixed_type format keeps placeholder IDs in type.raw and the species of
    # each frame here; reading type.raw alone would train on the wrong species.
    for set in sets
        mixed = joinpath(set, "real_atom_types.npy")
        isfile(mixed) && throw(ArgumentError(
            "mixed-type data is not supported (found $mixed); convert the system to fixed types"))
    end
    DataSystem(root, names, ids, !isfile(joinpath(root, "nopbc")), sets)
end

"""Indexed fixed-composition DeePMD NPY systems with a bounded set cache.
Pass `type_map` in model order to remap species across systems. If any system has
no `type_map.raw`, `type_map` must be supplied explicitly to declare the order of
its local IDs.
"""
mutable struct DeepMDDataset <: AbstractVector{TrainingFrame}
    systems::Vector{DataSystem}
    parts::Vector{DataSetPart}
    ends::Vector{Int}
    type_map::Vector{String}
    cache::Dict{Int, Vector{TrainingFrame}}
    lru::Vector{Int}
    cache_sets::Int
end

function DeepMDDataset(paths; type_map=nothing, cache_sets::Integer=1)
    cache_sets > 0 || throw(ArgumentError("cache_sets must be positive"))
    roots = paths isa AbstractString ? [paths] : collect(paths)
    isempty(roots) && throw(ArgumentError("no system paths"))
    systems = [read_system(abspath(root)) for root in roots]
    names = if type_map !== nothing
        ns = String.(type_map)
        isempty(ns) && throw(ArgumentError("type_map must not be empty"))
        length(unique(ns)) == length(ns) || throw(ArgumentError("duplicate type names"))
        ns
    else
        ns = String[]
        for system in systems
            local_names = system.local_names
            local_names === nothing && throw(ArgumentError("supply type_map when type_map.raw is absent"))
            isempty(local_names) && throw(ArgumentError("empty type_map.raw in $(system.root)"))
            length(unique(local_names)) == length(local_names) || throw(ArgumentError("duplicate local types"))
            for s in local_names
                s in ns || push!(ns, s)
            end
        end
        ns
    end
    parts, ends = DataSetPart[], Int[]
    for system in systems
        local_names = system.local_names === nothing ? names : system.local_names
        isempty(local_names) && throw(ArgumentError("empty type_map.raw in $(system.root)"))
        length(unique(local_names)) == length(local_names) || throw(ArgumentError("duplicate local types"))
        mapping = [findfirst(==(s), names) for s in local_names]
        any(isnothing, mapping) && throw(ArgumentError("system contains a species outside type_map"))
        ids = system.ids
        isempty(ids) && throw(ArgumentError("empty type.raw"))
        all(i -> 0 <= i < length(mapping), ids) || throw(ArgumentError("invalid zero-based type ID"))
        types = Int[mapping[i + 1] for i in ids]
        isempty(system.sets) && throw(ArgumentError("no set.* directories in $(system.root)"))
        for path in system.sets
            coords = NPZ.npzread(joinpath(path, "coord.npy"))
            ndims(coords) == 2 && size(coords, 2) == 3length(types) ||
                throw(DimensionMismatch("coord.npy must have shape (frames, 3N)"))
            nf = size(coords, 1)
            nf > 0 || throw(ArgumentError("empty data set"))
            push!(parts, DataSetPart(path, types, system.periodic, nf))
            push!(ends, (isempty(ends) ? 0 : ends[end]) + nf)
        end
    end
    DeepMDDataset(systems, parts, ends, names, Dict{Int, Vector{TrainingFrame}}(), Int[], cache_sets)
end

Base.size(data::DeepMDDataset) = (data.ends[end],)
Base.IndexStyle(::Type{DeepMDDataset}) = IndexLinear()

function check_data(run, data::DeepMDDataset)
    data.type_map == run.model.type_map ||
        throw(ArgumentError("dataset type_map must match model order"))
end

function refresh!(data::DeepMDDataset)
    for system in data.systems
        current = read_system(system.root)
        (current.local_names, current.ids, current.periodic, current.sets) ==
            (system.local_names, system.ids, system.periodic, system.sets) ||
            throw(ArgumentError("dataset metadata changed in $(system.root); reopen the dataset"))
    end
    empty!(data.cache)
    empty!(data.lru)
    return data
end

# A view, as for a training/validation split, is checked and refreshed as its dataset.
# Frames copied out of a dataset (`data[1:10]`) are plain frames without a type map.
const DatasetView = SubArray{TrainingFrame, 1, DeepMDDataset}
check_data(run, data::DatasetView) = check_data(run, parent(data))
function refresh!(data::DatasetView)
    refresh!(parent(data))
    return data
end

function read_part(part)
    arrays = Dict{Symbol, Any}()
    n, nf = length(part.types), part.nframes
    for (key, file, width) in ((:coords, "coord", 3n), (:cell, "box", 9),
                               (:forces, "force", 3n), (:virial, "virial", 9),
                               (:energy, "energy", 1))
        path = joinpath(part.path, "$file.npy")
        if !isfile(path)
            key == :coords && throw(ArgumentError("missing coord.npy"))
            key == :cell && part.periodic && throw(ArgumentError("periodic data needs box.npy"))
            arrays[key] = nothing
            continue
        end
        a = NPZ.npzread(path)
        size(a, 1) == nf && length(a) == nf * width ||
            throw(DimensionMismatch("$file.npy dimensions do not match coordinates"))
        width == 1 || (ndims(a) == 2 && size(a, 2) == width) ||
            throw(DimensionMismatch("$file.npy must be a flattened per-frame matrix"))
        arrays[key] = reshape(a, nf, width)
    end
    row(key, i, shape) = arrays[key] === nothing ? nothing :
        reshape(copy(arrays[key][i, :]), shape)
    return [TrainingFrame(row(:coords, i, (3, n)),
                part.periodic ? row(:cell, i, (3, 3)) : nothing, part.types;
                energy=arrays[:energy] === nothing ? nothing : arrays[:energy][i, 1],
                forces=row(:forces, i, (3, n)), virial=row(:virial, i, (3, 3)))
            for i in 1:nf]
end

function Base.getindex(data::DeepMDDataset, i::Int)
    checkbounds(data, i)
    part = searchsortedfirst(data.ends, i)
    if !haskey(data.cache, part)
        frames = read_part(data.parts[part])
        if length(data.lru) == data.cache_sets
            delete!(data.cache, popfirst!(data.lru))
        end
        data.cache[part] = frames
    end
    filter!(!=(part), data.lru)
    push!(data.lru, part)
    offset = part == 1 ? 0 : data.ends[part - 1]
    # Caller mutation cannot silently change the cached dataset.
    deepcopy(data.cache[part][i - offset])
end
