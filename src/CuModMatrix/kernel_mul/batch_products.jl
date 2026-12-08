_batch_matrix_dims(dims::Dims{3}) = dims
_batch_matrix_dims(dims::Dims{2}) = (dims[1], 1, dims[2])

_batch_matrices(data::AbstractArray{T,3}) where {T} = data
_batch_matrices(data::AbstractMatrix) = reshape(data, _batch_matrix_dims(size(data)))

function _batch_product_dims(C, A, B)
    rows, inner, batches = size(A)
    b_rows, cols, b_batches = _batch_matrix_dims(size(B))
    (inner, batches) == (b_rows, b_batches) ||
        throw(DimensionMismatch("input inner dimensions and batch counts must agree"))
    _batch_matrix_dims(size(C)) == (rows, cols, batches) ||
        throw(DimensionMismatch("destination dimensions do not match the batch product"))
    return (rows, cols, inner, batches)
end

function _batch_stripe_preflight(C, A, B, dims, modulus, bound, max_ops)
    T = _stripe_check_eltypes(C, A, B)
    all(_batch_dense, (C, A, B)) ||
        throw(ArgumentError("batched products require dense native GPU storage"))
    _stripe_check_devices(C, A, B)
    _stripe_check_alias(C, A, B)
    _check_batch_backend(_storage_backend(C), T)
    return _stripe_safe_chunk(T, modulus, bound, max_ops; empty_inner = any(iszero, dims))
end

function _with_batch_device end
function _check_batch_backend end
function _batch_vendor_stripes! end

function _accumulate_batch_stripes!(gemm!, destination, inner, modulus, chunk)
    for stripe in _stripe_ranges(inner, chunk)
        gemm!(stripe)
        _stripe_reduce!(destination, modulus)
    end
    return destination
end

function _batch_stripes!(native, dims, modulus, chunk)
    output, left, right = map(_batch_matrices, native)
    isempty(output) && return output
    return _with_batch_device(output) do
        any(iszero, dims) && return fill!(output, zero(eltype(output)))
        return _batch_vendor_stripes!(output, left, right, dims, modulus, chunk)
    end
end

"""
    mul_batched!(C, A, B; input_bound=modulus(A), max_ops=nothing)

Write homogeneous modular matrix products into `C[:, :, b]` from the
corresponding slices of `A` and `B`. For matrix-vector products, `B[:, b]`
and `C[:, b]` are vector stacks. All operands must have the same modulus,
element type, GPU backend and device. Use dense native storage from
[`mod_matrix_batch`](@ref) and [`mod_vector_batch`](@ref), or wrap compatible
native arrays with explicit logical extents. The destination must be disjoint
from the inputs. The operation uses logical extents and clears physical
destination padding.

Each input value must be a nonnegative integer below `input_bound`.
`max_ops` optionally limits the number of inner terms per stripe and is
checked against the exact accumulation budget. Results are reduced on the
GPU after each native strided product.
"""
function mul_batched!(
    C::Union{GPUModMatrixBatch,GPUModVectorBatch},
    A::GPUModMatrixBatch,
    B::Union{GPUModMatrixBatch,GPUModVectorBatch};
    input_bound = nothing,
    max_ops = nothing,
)
    ndims(C) == ndims(B) ||
        throw(DimensionMismatch("destination and right operand must have the same rank"))
    dims = _batch_product_dims(C, A, B)
    q = modulus(A)
    modulus(B) == q == modulus(C) ||
        throw(ModulusMismatchError("batch product operands must have one common modulus"))
    bound = input_bound === nothing ? max(q, 2) : input_bound
    native = map(parent, (C, A, B))
    chunk = _batch_stripe_preflight(native..., dims, q, bound, max_ops)
    _batch_stripes!(native, dims, q, chunk)
    return C
end
