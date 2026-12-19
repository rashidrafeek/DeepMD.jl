# deepmd-kit's model compression (`dp compress`), done natively on a model tree: each
# embedding network of one scalar input is replaced by piecewise quintic polynomials, fitted
# to the network's values and first and second derivatives at the ends of each interval.
# The tables go where deepmd-kit's NumPy backend writes them (the descriptor's "compress"
# key), so the result can be saved with write_dp and read by deepmd-kit too.

"""
    compress(tree; min_nbor_dist=nothing, step=0.01, extrapolate=5) -> tree

A copy of the model `tree` (from [`read_dp`](@ref) or [`read_pb`](@ref)) with its embedding
networks tabulated as deepmd-kit's `dp compress` does, for faster evaluation. Covers
se_e2_a, se_e2_r, DPA-1 and se_atten_v2 (in strip mode; with attention layers only the type
embeddings are precomputed, so nothing changes here), DPA-2 (its repinit block, which
needs strip mode), and hybrids and linear combinations of these. Unlike deepmd-kit,
networks with `resnet_dt` and any activation function can be tabulated.

The tables span the descriptor values of neighbors from `min_nbor_dist` (Å) out to the
cutoff, the closest neighbor distance in the training data, which deepmd-kit stores in
models it trained or compressed (used when `min_nbor_dist` is not given). Intervals are
`step` wide there; beyond, out to `extrapolate` times the range's upper end, `10 step`.
Outside the tables the outputs continue linearly.

Compressed models agree with deepmd-kit's compressed models (`dp --pt compress`, `dp --dp
compress`) and differ from the original by the tabulation error, typically 1e-7 eV/atom
or less for neighbors within the tables.

```julia
tree = compress(read_dp("model.dp"); min_nbor_dist=0.9)
write_dp("compressed.dp", tree)
pot = DeepPotential("compressed.dp")
```

A tree from [`read_pb`](@ref) passed directly to [`load_model`](@ref) or
[`DeepPotential`](@ref) is loaded with `.dp` (non-TensorFlow) neighbor and exclusion rules
unless its node carries TensorFlow metadata (such as `se_atten` and DP+ZBL).
"""
function compress(tree::AbstractDict; min_nbor_dist::Union{Real, Nothing}=nothing, step::Real=0.01,
                  extrapolate::Real=5)
    haskey(tree, "model") || throw(ArgumentError("the tree has no model"))
    dist = something(min_nbor_dist, saved_min_nbor_dist(tree), Some(nothing))
    dist === nothing && throw(ArgumentError("the model does not record the closest neighbor distance in its " *
                                            "training data; give it as min_nbor_dist"))
    dist > 0 || throw(ArgumentError("min_nbor_dist must be positive"))
    (step > 0 && extrapolate > 1) || throw(ArgumentError("step must be positive and extrapolate above 1"))
    out = deepcopy(tree)
    compress_model!(out["model"], Float64(dist), Float64(step), Float64(extrapolate))
    out["min_nbor_dist"] = Float64(dist)
    return out
end

# Where deepmd-kit keeps the training data's closest neighbor distance: at the top (its
# NumPy backend's compression), under "constants", or under "@variables" (models converted
# from PyTorch).
function saved_min_nbor_dist(tree::AbstractDict)
    for node in (tree, get(tree, "constants", nothing), get(tree, "@variables", nothing))
        node isa AbstractDict || continue
        value = get(node, "min_nbor_dist", nothing)
        value === nothing || return Float64(only(value))
    end
    return nothing
end

function compress_model!(m::AbstractDict, dist, step, extrapolate)
    kind = m["type"]
    if kind == "standard"
        compress_descriptor!(m["descriptor"], dist, step, extrapolate)
    elseif kind in ("zbl", "linear", "linear_ener")
        for sub in m["models"]
            compress_model!(sub, dist, step, extrapolate)
        end
    elseif kind != "pairtab"
        throw(ArgumentError("cannot compress models of type \"$kind\""))
    end
    return m
end

function has_tabulated_networks(node::AbstractDict)
    emb = get(node, "embeddings", nothing)
    emb isa AbstractDict || return false
    return any(net -> net isa AbstractDict && get(net, "@class", nothing) == "TabulatedEmbedding",
               get(emb, "networks", ()))
end

function compress_descriptor!(d::AbstractDict, dist, step, extrapolate)
    kind = d["type"]
    kind == "hybrid" && return foreach(s -> compress_descriptor!(s, dist, step, extrapolate), d["list"])
    node = kind == "dpa2" ? d["repinit_variable"] : d
    already = get(node, "compress", nothing) !== nothing || has_tabulated_networks(node)
    already && throw(ArgumentError("the $kind descriptor is already compressed"))
    if kind == "se_e2_a" || kind in ("se_e2_r", "se_r")
        radial = kind != "se_e2_a"
        one_side = radial ? d["embeddings"]["ndim"] == 1 : Bool(d["type_one_side"])
        d["compress"] = two_body_tables(d, one_side, dist, step, extrapolate)
        d["@version"] = 3
    elseif kind in ("dpa1", "se_atten_v2")
        mode = get(d, "tebd_input_mode", kind == "se_atten_v2" ? "strip" : "concat")
        mode == "strip" || throw(ArgumentError("only $kind models with tebd_input_mode \"strip\" can be compressed"))
        geo = isempty(d["attention_layers"]["attention_layers"])
        d["compress"] = attention_tables(d, d, d["type_embedding"], Bool(d["type_one_side"]), geo,
                                         dist, step, extrapolate)
        d["@version"] = max(Int(get(d, "@version", 2)), 3)
    elseif kind == "dpa2"
        ri = d["repinit_args"]
        ri["tebd_input_mode"] == "strip" ||
            throw(ArgumentError("only DPA-2 models whose repinit has tebd_input_mode \"strip\" can be compressed"))
        vars = d["repinit_variable"]
        vars["compress"] = attention_tables(vars, ri, d["type_embedding"], Bool(ri["type_one_side"]), true,
                                            dist, step, extrapolate)
        d["@version"] = 4
    else
        throw(ArgumentError("cannot compress $kind descriptors"))
    end
    return d
end

# The range of the first input (s, the scaled 1/r times the switch) for each center type,
# as deepmd-kit computes it: over the four components (one for se_e2_r) of the first
# neighbor slot's statistics, between a neighbor at the cutoff (s = 0) and one at
# min_nbor_dist; then rounded outward to integers.
function input_range(vars::AbstractDict, rcut_smth, rcut, dist)
    dist < rcut || throw(ArgumentError("min_nbor_dist ($dist) must be smaller than rcut ($rcut)"))
    davg, dstd = vars["@variables"]["davg"], vars["@variables"]["dstd"]   # (ncomp, nnei, ntypes)
    sw = dist < rcut_smth ? 1.0 : dist < rcut ? switch_value((dist - rcut_smth) / (rcut - rcut_smth)) : 0.0
    lower = [floor(minimum(-davg[c, 1, t] / dstd[c, 1, t] for c in axes(davg, 1))) for t in axes(davg, 3)]
    upper = [ceil(maximum(((1 / dist) * sw - davg[c, 1, t]) / dstd[c, 1, t] for c in axes(davg, 1)))
             for t in axes(davg, 3)]
    return lower, upper
end

# deepmd-kit's spline switch, written as there.
switch_value(u) = u * u * u * (-6 * u * u + 15 * u - 10) + 1

# Every network is tabulated, excluded type pairs' too: deepmd-kit means to skip those, but
# its checks never match (they look for tuples among lists), and the tables are meant to be
# the same. Their outputs are multiplied by zero anyway.
function two_body_tables(d::AbstractDict, one_side::Bool, dist, step, extrapolate)
    lower, upper = input_range(d, Float64(d["rcut_smth"]), Float64(d["rcut"]), dist)
    nt = length(lower)
    # One side: one network per neighbor type, over the range of the center types with
    # neighbor slots (as deepmd-kit has it). Two sides: network (center ti, neighbor tj) at
    # ti + nt tj, over center type ti's range.
    centers = [t for t in 1:nt if Vector{Int}(d["sel"])[t] > 0]
    tables, info = Any[], Any[]
    for (k, data) in enumerate(d["embeddings"]["networks"])
        ll, uu = one_side ? (minimum(lower[centers]), maximum(upper[centers])) :
                            (lower[(k - 1) % nt + 1], upper[(k - 1) % nt + 1])
        table, i = network_table(data, ll, uu, step, extrapolate)
        push!(tables, table); push!(info, i)
    end
    return Dict{String, Any}("@variables" => Dict{String, Any}("compress_data" => tables, "compress_info" => info))
end

# DPA-1 (`args` = `vars` = the descriptor) or DPA-2's repinit (`vars` its variables, `args`
# its arguments): one table over the range of all center types, and the strip network's
# output for each pair of types (padding type included), which deepmd-kit reads with them.
function attention_tables(vars::AbstractDict, args::AbstractDict, type_embedding::AbstractDict, one_side::Bool,
                          geo::Bool, dist, step, extrapolate)
    variables = Dict{String, Any}("type_embd_data" => strip_type_table(vars, type_embedding, one_side))
    if geo
        lower, upper = input_range(vars, Float64(args["rcut_smth"]), Float64(args["rcut"]), dist)
        table, i = network_table(only(vars["embeddings"]["networks"]), minimum(lower), maximum(upper), step,
                                 extrapolate)
        variables["compress_data"], variables["compress_info"] = Any[table], Any[i]
    end
    return Dict{String, Any}("@variables" => variables, "geo_compress" => geo)
end

# The strip network on the type embeddings, with a zero embedding for the padding type
# last: per neighbor type (one side), or per (neighbor, center) pair at center × (ntypes +
# 1) + neighbor, as deepmd-kit's rows; read here as columns.
function strip_type_table(vars::AbstractDict, type_embedding::AbstractDict, one_side::Bool)
    tebd_net, tebd_ps = build_net(type_embedding_tree(type_embedding), Float64)
    nt = first(tebd_net.layers).in_dims
    E = hcat(first(tebd_net(one_hot_types(nt, Float64), tebd_ps, NamedTuple())), zeros(out_dims(tebd_net), 1))
    net, ps = build_net(only(vars["embeddings_strip"]["networks"]), Float64)
    input = one_side ? E : vcat(E[:, repeat(1:(nt + 1); outer=nt + 1)], E[:, repeat(1:(nt + 1); inner=nt + 1)])
    return convert_like(vars, first(net(input, ps, NamedTuple())))
end

# Arrays in the precision of the model's statistics.
convert_like(vars::AbstractDict, x::AbstractArray) = Array{eltype(vars["@variables"]["davg"])}(x)

# A NumPy-style arange: start + i (step'), where step' = (start + step) - start.
function arange(start, stop, step)
    n = max(0, ceil(Int, (stop - start) / step))
    delta = (start + step) - start
    return [start + i * delta for i in 0:(n - 1)]
end

# One network's table over [ll, uu) in steps of `step`, then to extrapolate × uu in steps of
# 10 step, as deepmd-kit builds it: on interval k (width h), the quintic that matches the
# network's value and first and second derivatives at both ends. Stored as deepmd-kit's
# (nintervals, 6 × out) rows, read here as (6 × out, nintervals), with the range
# [ll, uu, extrapolate × uu, step, 10 step, -1].
function network_table(data::AbstractDict, ll, uu, step, extrapolate)
    stride0, stride1 = step, 10 * step
    xx = vcat(arange(ll, uu, stride0), arange(uu, extrapolate * uu, stride1), [extrapolate * uu])
    nspline = trunc(Int, (uu - ll) / stride0 + (extrapolate * uu - uu) / stride1)
    (nspline > 0 && length(xx) > nspline) || throw(ArgumentError("table range [$ll, $uu] is too narrow for step $step"))
    v, d1, d2 = network_derivatives(data, xx[1:(nspline + 1)])
    nfirst = trunc(Int, (uu - ll) / stride0)
    out = size(v, 1)
    table = zeros(6 * out, nspline)
    for k in 1:nspline
        tt = k <= nfirst ? stride0 : stride1
        for o in 1:out
            hh = v[o, k + 1] - v[o, k]
            c = 6 * (o - 1)
            table[c + 1, k] = v[o, k]
            table[c + 2, k] = d1[o, k]
            table[c + 3, k] = 0.5 * d2[o, k]
            table[c + 4, k] = (1 / (2 * tt * tt * tt)) *
                (20 * hh - (8 * d1[o, k + 1] + 12 * d1[o, k]) * tt - (3 * d2[o, k] - d2[o, k + 1]) * tt * tt)
            table[c + 5, k] = (1 / (2 * tt * tt * tt * tt)) *
                (-30 * hh + (14 * d1[o, k + 1] + 16 * d1[o, k]) * tt + (3 * d2[o, k] - 2 * d2[o, k + 1]) * tt * tt)
            table[c + 6, k] = (1 / (2 * tt * tt * tt * tt * tt)) *
                (12 * hh - 6 * (d1[o, k + 1] + d1[o, k]) * tt + (d2[o, k + 1] - d2[o, k]) * tt * tt)
        end
    end
    T = eltype(data["layers"][1]["@variables"]["w"])
    return Array{T}(table), T[ll, uu, extrapolate * uu, stride0, stride1, -1]
end

# The network's outputs (out × n) at the points `x` and their first and second derivatives,
# in Float64, by nested forward-mode differentiation (each output depends on its own input).
function network_derivatives(data::AbstractDict, x::Vector{Float64})
    net, ps = build_net(data, Float64)
    first(net.layers).in_dims == 1 || throw(ArgumentError("only networks of one input can be tabulated"))
    y(t) = first(net(reshape(x .+ t, 1, :), ps, NamedTuple()))
    dy(t) = ForwardDiff.derivative(y, t)
    return y(0.0), dy(0.0), ForwardDiff.derivative(dy, 0.0)
end
