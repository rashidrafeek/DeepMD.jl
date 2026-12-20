# deepmd-kit's dense layer and the embedding and fitting networks built from it. Written
# as plain array code (`W * x .+ b`) so the same functions run under Zygote, Enzyme and
# Reactant; LuxLib's fused kernels lack some of the derivative rules training needs.
# Features are along the first axis.

"""
    DPLayer(in_dims, out_dims, activation; use_bias=true, use_timestep=false, resnet=false)

deepmd-kit's dense layer: `y = activation.(W * x .+ b)`, multiplied elementwise by the
time step `idt` when `use_timestep`, plus a residual connection when `resnet` and the
output width is the input width (`y + x`) or twice it (`y + [x; x]`).

Parameters: `weight` (out × in), `bias` and `idt`, the latter two empty when unused, so
every layer's parameters have the same type.
"""
struct DPLayer{F} <: LuxCore.AbstractLuxLayer
    in_dims::Int
    out_dims::Int
    activation::F
    use_bias::Bool
    use_timestep::Bool
    resnet::Bool
end

DPLayer(in_dims::Integer, out_dims::Integer, activation=identity; use_bias::Bool=true,
        use_timestep::Bool=false, resnet::Bool=false) =
    DPLayer(Int(in_dims), Int(out_dims), activation, use_bias,
            use_timestep && (out_dims == in_dims || out_dims == 2 * in_dims), resnet)

# Same initialization as deepmd-kit: Glorot-scaled weights, N(0, 1) biases, N(0.1, 0.001) time steps.
LuxCore.initialparameters(rng::AbstractRNG, l::DPLayer) =
    (; weight=randn(rng, l.out_dims, l.in_dims) ./ sqrt(l.in_dims + l.out_dims),
       bias=l.use_bias ? randn(rng, l.out_dims) : Float64[],
       idt=l.use_timestep ? 0.1 .+ 0.001 .* randn(rng, l.out_dims) : Float64[])
LuxCore.initialstates(::AbstractRNG, ::DPLayer) = NamedTuple()

(l::DPLayer)(x::AbstractMatrix, ps, st) = (layer_forward(l, x, ps), st)

# 0: no residual, 1: y + x, 2: y + [x; x].
residual_mode(l::DPLayer) =
    !l.resnet ? 0 : l.out_dims == l.in_dims ? 1 : l.out_dims == 2 * l.in_dims ? 2 : 0

# Generic array code: GPU arrays, dual numbers, Reactant's traced arrays.
function layer_forward(l::DPLayer, x::AbstractMatrix, ps)
    z = l.use_bias ? ps.weight * x .+ ps.bias : ps.weight * x
    y = activate(l.activation, z)
    l.use_timestep && (y = y .* ps.idt)
    mode = residual_mode(l)
    mode == 1 && return y .+ x
    mode == 2 && return y .+ vcat(x, x)
    return y
end

# CPU arrays: in-place passes after the matrix product, which with the rrule below save
# most of the allocations and memory traffic of the generic version.
layer_forward(l::DPLayer, x::Matrix{T}, ps) where {T <: CPUFloat} = first(fused_layer(l, x, ps, false))

"""
    fused_layer(l, x, ps, keep) -> (y, a, z)

The layer output `y`. With `keep`, `a` is the activation output and `z` the
pre-activation, which the pullback needs (`z === a` when the activation's derivative
follows from its output).
"""
function fused_layer(l::DPLayer, x::Matrix{T}, ps, keep::Bool) where {T}
    a = mm(ps.weight, x)
    l.use_bias && (a .+= ps.bias)
    f = l.activation
    z = keep && !output_derivative(f) ? copyto!(buffer(T, size(a)), a) : a
    activate!(f, a)
    mode = residual_mode(l)
    !l.use_timestep && mode == 0 && return a, a, z
    y = keep ? buffer(T, size(a)) : a
    finish_layer!(y, a, x, l.use_timestep ? ps.idt : nothing, Val(mode))
    return y, a, z
end

# Device arrays: the same steps as broadcasts.
function fused_layer(l::DPLayer, x::AbstractMatrix{T}, ps, keep::Bool) where {T}
    z = l.use_bias ? ps.weight * x .+ ps.bias : ps.weight * x
    a = activate(l.activation, z)
    y = l.use_timestep ? a .* ps.idt : a
    mode = residual_mode(l)
    mode == 1 && (y = y .+ x)
    mode == 2 && (y = y .+ vcat(x, x))
    return y, a, z
end

output_derivative(f) = f isa Union{typeof(tanh), typeof(identity), typeof(NNlib.sigmoid)}

# y = a .* idt + residual (y may be a), in loops over contiguous column segments.
function finish_layer!(y::Matrix{T}, a::Matrix{T}, x::Matrix{T}, ::Nothing, ::Val{mode}) where {T, mode}
    n_out, n = size(y)
    n_in = size(x, 1)
    @inbounds for j in 1:n
        if mode == 2
            @simd for i in 1:n_in
                y[i, j] = a[i, j] + x[i, j]
            end
            @simd for i in (n_in + 1):n_out
                y[i, j] = a[i, j] + x[i - n_in, j]
            end
        elseif mode == 1
            @simd for i in 1:n_out
                y[i, j] = a[i, j] + x[i, j]
            end
        end
    end
    return y
end

function finish_layer!(y::Matrix{T}, a::Matrix{T}, x::Matrix{T}, idt, ::Val{mode}) where {T, mode}
    n_out, n = size(y)
    n_in = size(x, 1)
    @inbounds for j in 1:n
        if mode == 2
            @simd for i in 1:n_in
                y[i, j] = muladd(a[i, j], idt[i], x[i, j])
            end
            @simd for i in (n_in + 1):n_out
                y[i, j] = muladd(a[i, j], idt[i], x[i - n_in, j])
            end
        elseif mode == 1
            @simd for i in 1:n_out
                y[i, j] = muladd(a[i, j], idt[i], x[i, j])
            end
        else
            @simd for i in 1:n_out
                y[i, j] = a[i, j] * idt[i]
            end
        end
    end
    return y
end

activate!(f::F, y::Array) where {F} = (y .= f.(y))
function activate!(f::SiLUT, y::Array{T}) where {T <: CPUFloat}
    @inbounds @simd for i in eachindex(y)
        y[i] = simd_silut(f, y[i])
    end
    return y
end
activate!(::typeof(identity), y::Array) = y
function activate!(::typeof(tanh), y::Array{D}) where {D <: DualFloat}
    @inbounds for i in eachindex(y)
        v = simd_tanh(ForwardDiff.value(y[i]))
        y[i] = make_dual(D, v, (1 - v^2) * ForwardDiff.partials(y[i], 1))
    end
    return y
end
function activate!(::typeof(tanh), y::Array{T}) where {T <: CPUFloat}
    @inbounds @simd for i in eachindex(y)
        y[i] = simd_tanh(y[i])
    end
    return y
end

function sum_rows(A::Matrix{T}) where {T}
    out = zeros(T, size(A, 1))
    @inbounds for j in axes(A, 2)
        @simd for i in axes(A, 1)
            out[i] += A[i, j]
        end
    end
    return out
end
sum_rows(A::AbstractMatrix) = vec(sum(A; dims=2))

function sum_product_rows(A::Matrix{TA}, B::Matrix{TB}) where {TA, TB}
    out = zeros(promote_type(TA, TB), size(A, 1))
    @inbounds for j in axes(A, 2)
        @simd for i in axes(A, 1)
            out[i] += A[i, j] * B[i, j]
        end
    end
    return out
end
sum_product_rows(A::AbstractMatrix, B::AbstractMatrix) = vec(sum(A .* B; dims=2))

function layer_with_pullback(l::DPLayer, x::AbstractMatrix{T}, ps; need_input::Bool=true) where {T <: RuleFloat}
    y, a, z = fused_layer(l, x, ps, true)
    function layer_pullback(Δ)
        Δy = ChainRulesCore.unthunk(Δ)
        f = l.activation
        Δz = scratch(Δy, promote_type(eltype(Δy), T), size(Δy))
        if l.use_timestep
            @. Δz = Δy * ps.idt * activation_derivative(f, z, a)
        else
            @. Δz = Δy * activation_derivative(f, z, a)
        end
        Δx = if need_input
            dx = mm(ps.weight', Δz)
            mode, n_in = residual_mode(l), l.in_dims
            mode == 1 && (dx .+= Δy)
            mode == 2 && (dx .+= view(Δy, 1:n_in, :) .+ view(Δy, (n_in + 1):(2n_in), :))
            dx
        else
            ChainRulesCore.NoTangent()
        end
        # Forces need only Δx; the parameter gradient is built only if requested, and is
        # newly allocated since it leaves the evaluation.
        Δps = ChainRulesCore.@thunk (; weight=mm(Δz, x'; fresh=true),
                                       bias=l.use_bias ? sum_rows(Δz) : T[],
                                       idt=l.use_timestep ? sum_product_rows(Δy, a) : T[])
        return Δx, Δps
    end
    return y, layer_pullback
end

function ChainRulesCore.rrule(::typeof(layer_forward), l::DPLayer, x::AbstractMatrix{T}, ps) where {T <: RuleFloat}
    y, back = layer_with_pullback(l, x, ps; need_input=true)
    function layer_rrule_pullback(Δ)
        Δx, Δps = back(Δ)
        return ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), Δx, Δps
    end
    return y, layer_rrule_pullback
end

"""
    DPNet(layers)

A chain of [`DPLayer`](@ref)s: deepmd-kit's embedding network, or its fitting network
when the last layer is linear. Parameters are a tuple with one entry per layer.
"""
struct DPNet{L <: Tuple} <: LuxCore.AbstractLuxLayer
    layers::L
end

LuxCore.initialparameters(rng::AbstractRNG, net::DPNet) =
    map(l -> LuxCore.initialparameters(rng, l), net.layers)
LuxCore.initialstates(::AbstractRNG, ::DPNet) = NamedTuple()

(net::DPNet)(x::AbstractMatrix, ps, st) = (apply_layers(net.layers, x, ps), st)

apply_layers(::Tuple{}, x, ::Tuple{}) = x
apply_layers(layers::Tuple, x, ps::Tuple) =
    apply_layers(Base.tail(layers), first(first(layers)(x, first(ps), NamedTuple())), Base.tail(ps))

out_dims(net::DPNet) = last(net.layers).out_dims
max_width(net::DPNet) = maximum(l.out_dims for l in net.layers)

"""
    net_with_pullback(net, x, ps) -> (y, pullback)

The network output and a pullback `Δy -> (Δx, Δps)` composed from the layers' rrules,
with `Δps` a thunk. Used by hand-written descriptor derivatives.
"""
function net_with_pullback(net::DPNet, x::AbstractMatrix{<:RuleFloat}, ps; need_input::Bool=true)
    pullbacks = Any[]
    y = x
    for (k, (l, p)) in enumerate(zip(net.layers, ps))
        y, pb = layer_with_pullback(l, y, p; need_input=k > 1 || need_input)
        push!(pullbacks, pb)
    end
    function net_pullback(Δy)
        Δps = Vector{Any}(undef, length(pullbacks))
        for k in length(pullbacks):-1:1
            Δy, Δps[k] = pullbacks[k](Δy)
        end
        return Δy, ChainRulesCore.@thunk(Tuple(ChainRulesCore.unthunk.(Δps)))
    end
    return y, net_pullback
end

# Construction from the serialized tree. Every array is converted to element type `T`.

function build_layer(data::AbstractDict, ::Type{T}) where {T}
    data["@class"] == "Layer" ||
        throw(ArgumentError("unsupported network layer class \"$(data["@class"])\""))
    vars = data["@variables"]
    weight = Matrix{T}(vars["w"])    # stored (in, out) row-major, read as (out, in)
    out_dims, in_dims = size(weight)
    bias, idt = get(vars, "b", nothing), get(vars, "idt", nothing)
    layer = DPLayer(in_dims, out_dims, activation_function(data["activation_function"]),
                    bias !== nothing, idt !== nothing, data["resnet"])
    ps = (; weight, bias=bias === nothing ? T[] : Vector{T}(vec(bias)),
            idt=idt === nothing ? T[] : Vector{T}(vec(idt)))
    return layer, ps
end

function build_net(data::AbstractDict, ::Type{T}) where {T}
    get(data, "@class", nothing) == "TabulatedEmbedding" && return build_tabulated(data, T)
    built = Tuple(build_layer(layer, T) for layer in data["layers"])
    return DPNet(map(first, built)), map(last, built)
end

"""
    build_collection(data, T) -> (nets, ps)

Networks of a deepmd-kit `NetworkCollection`, as vectors indexed like deepmd-kit with
1-based types: for `ndim = 2`, network `(ti, tj)` is at `ti + (tj - 1) * ntypes`.
Vectors rather than tuples keep the model's type, and so its compiled code, independent
of the number of atom types.
"""
function build_collection(data::AbstractDict, ::Type{T}) where {T}
    data["@class"] == "NetworkCollection" ||
        throw(ArgumentError("expected a NetworkCollection, got \"$(data["@class"])\""))
    any(isnothing, data["networks"]) &&
        throw(ArgumentError("network collections with missing networks are not supported"))
    built = [build_net(net, T) for net in data["networks"]]
    return map(first, built), map(last, built)
end
