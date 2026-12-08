FFM._with_batch_device(f, data::CuArray) = _with_cuda_device(f, CUDA.device(data))

function FFM._check_batch_backend(::Val{:cuda}, ::Type{T}) where {T}
    if T !== Float16 && CUDA.math_mode() == CUDA.FAST_MATH
        throw(
            ArgumentError(
                "exact modular batch GEMM requires CUDA DEFAULT_MATH or PEDANTIC_MATH",
            ),
        )
    end
    return nothing
end

function FFM._batch_vendor_stripes!(C::CuArray{T,3}, A, B, dims, modulus, chunk) where {T}
    rows, cols, inner, batches = dims
    output_size = (rows, cols, batches)
    dest = if size(C) == output_size
        C
    else
        fill!(C, zero(T))
        FFM._logical_view(C, output_size)
    end
    FFM._accumulate_batch_stripes!(dest, inner, modulus, chunk) do stripe
        left = view(A, 1:rows, stripe, 1:batches)
        right = view(B, stripe, 1:cols, 1:batches)
        beta = first(stripe) == 1 ? zero(T) : one(T)
        _CUDA_BLAS.gemm_strided_batched!('N', 'N', one(T), left, right, beta, dest)
    end
    return C
end
