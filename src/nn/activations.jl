# deepmd-kit's activation functions, by their configuration names.

"""
    SiLUT(threshold)

deepmd-kit's `silut` activation: SiLU below `threshold`, continued above it by a tanh
that matches the value and slope at the threshold.
"""
struct SiLUT{T}
    threshold::T
    slope::T
    offset::T
end

function SiLUT(threshold::Real)
    t = Float64(threshold)
    s = NNlib.sigmoid(t)
    return SiLUT(t, s + t * s * (1 - s), t * s)
end

Base.Broadcast.broadcastable(f::SiLUT) = Ref(f)

function (f::SiLUT)(x::T) where {T}
    t, slope, offset = T(f.threshold), T(f.slope), T(f.offset)
    return ifelse(x < t, NNlib.swish(x), tanh(slope * (x - t)) + offset)
end

# SiLUT for CPU arrays, where DPA-3 models spend much of their time: one vectorizing tanh
# serves both branches, with the sigmoid as (1 + tanh(x / 2)) / 2 (absolute error about
# 1e-16, so x σ(x) is accurate to about |x| 1e-16).
@inline function simd_silut(f::SiLUT, x::T) where {T <: Union{Float32, Float64}}
    t = T(f.threshold)
    below = x < t
    th = simd_tanh(ifelse(below, x / 2, T(f.slope) * (x - t)))
    return ifelse(below, x * (1 + th) / 2, th + T(f.offset))
end

# tanh for CPU arrays. Base's scalar tanh does not vectorize and dominates the cost of
# the embedding networks; this branch-free version does, and is accurate to about 2 ulp.
# tanh(|x|) = -expm1(-2|x|) / (expm1(-2|x|) + 2), with expm1(y) = 2^k expm1(r) + 2^k - 1
# for y = k log(2) + r, |r| <= log(2) / 2, and expm1(r) from its Taylor series.
const EXPM1_COEFFS_F64 = Tuple(Float64(1 / factorial(big(n))) for n in 2:14)
const EXPM1_COEFFS_F32 = Tuple(Float32(1 / factorial(big(n))) for n in 2:8)

@inline function expm1_nonpositive(y::Float64)
    k = round(y * 1.4426950408889634)
    r = muladd(k, -6.93147180369123816490e-01, y)
    r = muladd(k, -1.90821492927058770002e-10, r)
    em1r = muladd(r * r, evalpoly(r, EXPM1_COEFFS_F64), r)
    s = reinterpret(Float64, (unsafe_trunc(Int64, k) + Int64(1023)) << 52)
    return muladd(s, em1r, s - 1)
end

@inline function expm1_nonpositive(y::Float32)
    k = round(y * 1.442695f0)
    r = muladd(k, -0.693145751953125f0, y)
    r = muladd(k, -1.428606765330187f-6, r)
    em1r = muladd(r * r, evalpoly(r, EXPM1_COEFFS_F32), r)
    s = reinterpret(Float32, (unsafe_trunc(Int32, k) + Int32(127)) << 23)
    return muladd(s, em1r, s - 1)
end

# Below -40 (Float64) or -20 (Float32), tanh rounds to ±1.
@inline function simd_tanh(x::T) where {T <: Union{Float32, Float64}}
    e = expm1_nonpositive(max(-2 * abs(x), T(-20 * sizeof(T) / 4)))
    return copysign(-e / (e + 2), x)
end

"""
    activate(f, z)

`f.(z)`, with a vectorized kernel for `tanh` on CPU arrays and a pullback written in
terms of the output where possible.
"""
activate(f, z::AbstractArray) = f.(z)
activate(::typeof(identity), z::AbstractArray) = z

function activate(::typeof(tanh), z::Array{T}) where {T <: Union{Float32, Float64}}
    y = similar(z)
    @inbounds @simd for i in eachindex(y, z)
        y[i] = simd_tanh(z[i])
    end
    return y
end

function activate(f::SiLUT, z::Array{T}) where {T <: Union{Float32, Float64}}
    y = similar(z)
    @inbounds @simd for i in eachindex(y, z)
        y[i] = simd_silut(f, z[i])
    end
    return y
end

"""
    activate_with_derivative(f, z) -> (f.(z), f'.(z))

For the hand-written pullbacks, which then need not keep `z`.
"""
function activate_with_derivative(f, z::AbstractArray)
    y = activate(f, z)
    return y, activation_derivative.(Ref(f), z, y)
end

function activate_with_derivative(f::SiLUT, z::Array{T}) where {T <: Union{Float32, Float64}}
    y, dy = similar(z), similar(z)
    t, slope, offset = T(f.threshold), T(f.slope), T(f.offset)
    @inbounds @simd for i in eachindex(z, y, dy)
        x = z[i]
        below = x < t
        th = simd_tanh(ifelse(below, x / 2, slope * (x - t)))
        s = (1 + th) / 2
        y[i] = ifelse(below, x * s, th + offset)
        dy[i] = ifelse(below, s * (1 + x * (1 - s)), slope * (1 - th^2))
    end
    return y, dy
end

activation_derivative(::typeof(tanh), z, y) = 1 - y^2
activation_derivative(::typeof(identity), z, y) = one(y)
activation_derivative(::typeof(NNlib.relu), z, y) = ifelse(z > 0, one(y), zero(y))
activation_derivative(::typeof(NNlib.relu6), z, y) = ifelse((z > 0) & (z < 6), one(y), zero(y))
activation_derivative(::typeof(NNlib.sigmoid), z, y) = y * (1 - y)
activation_derivative(::typeof(NNlib.softplus), z, y) = NNlib.sigmoid(z)
function activation_derivative(::typeof(NNlib.swish), z, y)
    s = NNlib.sigmoid(z)
    return s * (1 + z * (1 - s))
end
@inline function activation_derivative(f::SiLUT, z::T, y) where {T <: Union{Float32, Float64}}
    s = (1 + simd_tanh(z / 2)) / 2
    return ifelse(z < T(f.threshold), s * (1 + z * (1 - s)), T(f.slope) * (1 - (y - T(f.offset))^2))
end
function activation_derivative(f::SiLUT, z::T, y) where {T}
    z < T(f.threshold) && return activation_derivative(NNlib.swish, z, y)
    return T(f.slope) * (1 - (y - T(f.offset))^2)
end
activation_derivative(f, z, y) = ForwardDiff.derivative(f, z)

function ChainRulesCore.rrule(::typeof(activate), f, z::AbstractArray)
    y = activate(f, z)
    activate_pullback(Δ) = (ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(),
                            ChainRulesCore.unthunk(Δ) .* activation_derivative.(Ref(f), z, y))
    return y, activate_pullback
end

"""
    activation_function(name)

The Julia function for a deepmd-kit activation name such as `"tanh"` or `"silut:10.0"`.
"""
function activation_function(name::Union{AbstractString, Nothing})
    name === nothing && return identity
    key = lowercase(name)
    key == "tanh" && return tanh
    key == "relu" && return NNlib.relu
    key in ("gelu", "gelu_tf") && return NNlib.gelu_tanh
    key == "relu6" && return NNlib.relu6
    key == "softplus" && return NNlib.softplus
    key == "sigmoid" && return NNlib.sigmoid
    key == "silu" && return NNlib.swish
    key in ("none", "linear") && return identity
    if startswith(key, "silut") || startswith(key, "custom_silu")
        return SiLUT(occursin(':', key) ? parse(Float64, split(key, ':')[end]) : 3.0)
    end
    throw(ArgumentError("unsupported activation function \"$name\""))
end
