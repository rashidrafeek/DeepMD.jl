# Element types of the hand-written derivatives' CPU methods.

const CPUFloat = Union{Float32, Float64}

# Training differentiates the energy with respect to the parameters at dual-number
# displacements, whose one partial carries the force and virial residuals (see
# DeepMDMollyTraining's `frame_gradient`). Julia multiplies matrices of dual numbers with
# generic loops; `mm` and `bmm` instead make each product one BLAS call on the dual arrays'
# memory, read as real arrays with the value and partial of each element in adjacent rows.
const DualFloat = ForwardDiff.Dual{<:Any, <:CPUFloat, 1}
const RuleFloat = Union{CPUFloat, DualFloat}

const Wrapped = Union{Adjoint, Transpose, NNlib.BatchedTranspose, NNlib.BatchedAdjoint}
rewrap(::Adjoint, B) = adjoint(B)
rewrap(::Transpose, B) = transpose(B)
rewrap(::NNlib.BatchedTranspose, B) = batched_transpose(B)
rewrap(::NNlib.BatchedAdjoint, B) = NNlib.batched_adjoint(B)

dual_array(A) = false
dual_array(A::Array{<:DualFloat}) = true
dual_array(A::Wrapped) = dual_array(parent(A))
real_array(A) = false
real_array(A::Array{<:CPUFloat}) = true
real_array(A::Wrapped) = real_array(parent(A))
# CPU arrays of one precision, one at least of dual numbers, both of the same dual type.
splits(A, B) = (dual_array(A) || dual_array(B)) && (dual_array(A) || real_array(A)) &&
               (dual_array(B) || real_array(B)) &&
               ForwardDiff.valtype(eltype(A)) == ForwardDiff.valtype(eltype(B)) &&
               !(dual_array(A) && dual_array(B) && eltype(A) != eltype(B))

value_part(a) = ForwardDiff.value(a)
partial_part(a::ForwardDiff.Dual) = ForwardDiff.partials(a, 1)
partial_part(a::Real) = zero(a)
make_dual(::Type{ForwardDiff.Dual{Tg, V, 1}}, v, p) where {Tg, V} = ForwardDiff.Dual{Tg}(V(v), V(p))

# A dual array's memory as a real array with twice the rows: row 2i - 1 holds the values of
# row i, row 2i its partials. Valid only while `A` is preserved from garbage collection.
flat(A::Array{ForwardDiff.Dual{Tg, V, 1}}) where {Tg, V} =
    unsafe_wrap(Array, Ptr{V}(pointer(A)), (2 * size(A, 1), Base.tail(size(A))...))

# The real matrix (2m × 2k, per batch) that multiplies flat(B) as A multiplies B: each
# element a becomes the block [value 0; partial value].
function real_form(A::AbstractArray{T, N}) where {T, N}
    V = ForwardDiff.valtype(T)
    m, k = size(A, 1), size(A, 2)
    R = buffer(V, (2m, 2k, Base.tail(Base.tail(size(A)))...))
    @inbounds for b in axes(A, 3), l in 1:k, i in 1:m
        a = N == 2 ? A[i, l] : A[i, l, b]
        v, p = value_part(a), partial_part(a)
        R[2i - 1, 2l - 1, b] = v
        R[2i - 1, 2l, b] = zero(V)
        R[2i, 2l - 1, b] = p
        R[2i, 2l, b] = v
    end
    return R
end

# C (m × k per batch) from M = flat(A) flat(B)ᵀ (2m × 2k): value from the value rows and
# columns, partial from the two cross terms.
function from_cross(alloc, ::Type{D}, M) where {D}
    m, k = size(M, 1) ÷ 2, size(M, 2) ÷ 2
    C = alloc(D, (m, k, Base.tail(Base.tail(size(M)))...))
    @inbounds for b in axes(M, 3), l in 1:k, i in 1:m
        C[i, l, b] = make_dual(D, M[2i - 1, 2l - 1, b], M[2i, 2l - 1, b] + M[2i - 1, 2l, b])
    end
    return C
end

product_size(::typeof(*), A, B) = (size(A, 1), size(B, 2))
product_size(::typeof(batched_mul), A, B) = (size(A, 1), size(B, 2), size(A, 3))
in_place(::typeof(*)) = mul!
in_place(::typeof(batched_mul)) = NNlib.batched_mul!

function split_product(f, alloc, A, B)
    D = promote_type(eltype(A), eltype(B))
    if A isa Array && dual_array(A) && real_array(B)
        # Values and partials of A, as rows, times B.
        C = alloc(D, product_size(f, A, B))
        GC.@preserve A C in_place(f)(flat(C), flat(A), B)
        return C
    elseif B isa Array && dual_array(B)
        C = alloc(D, product_size(f, A, B))
        R = real_form(A)
        GC.@preserve B C in_place(f)(flat(C), R, flat(B))
        return C
    elseif A isa Array && dual_array(A) && B isa Wrapped && parent(B) isa Array && dual_array(B)
        V = ForwardDiff.valtype(D)
        M = buffer(V, (2size(A, 1), 2size(B, 2), Base.tail(Base.tail(size(A)))...))
        GC.@preserve A B M in_place(f)(M, flat(A), rewrap(B, flat(parent(B))))
        return from_cross(alloc, D, M)
    end
    return f(A, B)
end

# Real CPU arrays: the product into a scratch array.
function real_product(f, alloc, A, B)
    C = alloc(promote_type(eltype(A), eltype(B)), product_size(f, A, B))
    return in_place(f)(C, A, B)
end

same_batches(::typeof(*), A, B) = true
same_batches(::typeof(batched_mul), A, B) = size(A, 3) == size(B, 3)

function product(f, alloc, A, B)
    same_batches(f, A, B) || return f(A, B)
    splits(A, B) && return split_product(f, alloc, A, B)
    real_array(A) && real_array(B) && eltype(A) == eltype(B) && return real_product(f, alloc, A, B)
    return f(A, B)
end

"""
    mm(A, B; fresh=false)

`A * B`: one BLAS call on the dual arrays' memory when either holds dual numbers, and for
CPU arrays a result from the active [`Workspace`](@ref), unless `fresh`.
"""
mm(A, B; fresh::Bool=false) = product(*, fresh ? DeepMDMolly.fresh : buffer, A, B)

"""`batched_mul(A, B)`, computed like [`mm`](@ref)."""
bmm(A, B; fresh::Bool=false) = product(batched_mul, fresh ? DeepMDMolly.fresh : buffer, A, B)
