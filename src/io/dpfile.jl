# Reader for deepmd-kit's backend-neutral `.dp` format: an HDF5 file whose `json` attribute
# holds the serialized model tree. Arrays live in `variable_NNNN` datasets, and every leaf
# below an `@variables` key is the path of one dataset.

"""
    read_dp(path) -> Dict{String, Any}

Read a deepmd-kit `.dp` model file into its serialized model tree, with dataset paths
replaced by arrays.

HDF5.jl reads the row-major data column-major, so every array has its axes reversed
relative to deepmd-kit. A weight stored as `(in, out)` reads as `(out, in)`.
"""
function read_dp(path::AbstractString)
    HDF5.ishdf5(path) || throw(ArgumentError("$path is not a deepmd-kit .dp file (not HDF5)"))
    return HDF5.h5open(path, "r") do file
        haskey(HDF5.attributes(file), "json") ||
            throw(ArgumentError("$path is not a deepmd-kit .dp file (no model description)"))
        tree = JSON.parse(HDF5.read_attribute(file, "json"); dicttype=Dict{String, Any})
        load_variables(tree, file, false)
    end
end

function load_variables(node::AbstractDict, file, in_variables::Bool)
    get(node, "@is_variable", false) &&
        throw(ArgumentError("inline variables (YAML-style model files) are not supported"))
    return Dict{String, Any}(key => load_variables(value, file, in_variables || key == "@variables")
                             for (key, value) in node)
end
load_variables(node::AbstractVector, file, in_variables::Bool) =
    Any[load_variables(value, file, in_variables) for value in node]
load_variables(node::AbstractString, file, in_variables::Bool) =
    in_variables ? read(file[node]) : node
load_variables(node, file, in_variables::Bool) = node

"""
    write_dp(path, tree)

Write a serialized model tree (as returned by [`read_dp`](@ref)) to a `.dp` file: every
array or number below an `@variables` key becomes a `variable_NNNN` dataset, referenced
by path from the `json` attribute.
"""
function write_dp(path::AbstractString, tree::AbstractDict)
    HDF5.h5open(path, "w") do file
        counter = Ref(0)
        stored = store_variables(tree, file, false, counter)
        HDF5.write_attribute(file, "json", JSON.json(stored))
    end
    return path
end

store_variables(node::AbstractDict, file, in_variables::Bool, counter) =
    Dict{String, Any}(key => store_variables(value, file, in_variables || key == "@variables", counter)
                      for (key, value) in node)
store_variables(node::AbstractVector, file, in_variables::Bool, counter) =
    Any[store_variables(value, file, in_variables, counter) for value in node]
store_variables(node::AbstractArray{<:Number}, file, in_variables::Bool, counter) =
    in_variables ? store_array(node, file, counter) : node
store_variables(node::AbstractVector{<:Number}, file, in_variables::Bool, counter) =
    in_variables ? store_array(node, file, counter) : node
store_variables(node::Number, file, in_variables::Bool, counter) =
    in_variables ? store_array(node, file, counter) : node
store_variables(node, file, in_variables::Bool, counter) = node

function store_array(array, file, counter)
    name = "variable_" * lpad(counter[], 4, '0')
    counter[] += 1
    file[name] = array
    return "/" * name
end
