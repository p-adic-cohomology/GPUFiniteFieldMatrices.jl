FFM._with_batch_device(f, data::Metal.MtlArray) = _with_metal_device(f, Metal.device(data))

function FFM._check_batch_backend(::Val{:metal}, ::Type{T}) where {T}
    T === Float32 ||
        throw(ArgumentError("exact Metal batch products require Float32 storage"))
    return nothing
end

function FFM._batch_vendor_stripes!(
    output::Metal.MtlArray,
    left,
    right,
    dims,
    modulus,
    chunk,
)
    rows, cols, inner, batches = dims
    width = min(inner, chunk)
    output_size = (rows, cols, batches)
    C = _metal_product_buffer(output, output_size)
    A = _metal_product_buffer(left, (rows, width, batches))
    B = _metal_product_buffer(right, (width, cols, batches))
    backend = KernelInterface.get_backend(output)
    pack! = _metal_pack_stripe!(backend, 256)
    FFM._accumulate_batch_stripes!(C, inner, modulus, chunk) do stripe
        offset = first(stripe) - 1
        active = length(stripe)
        if A !== left
            pack!(
                A,
                left,
                CartesianIndex(0, offset, 0),
                (rows, active, batches);
                ndrange = size(A),
            )
        end
        if B !== right
            pack!(
                B,
                right,
                CartesianIndex(offset, 0, 0),
                (active, cols, batches);
                ndrange = size(B),
            )
        end
        Metal.MPS.matmul!(C, A, B, 1.0f0, iszero(offset) ? 0.0f0 : 1.0f0)
    end
    if C !== output
        _metal_write_product!(backend, 256)(output, C, output_size; ndrange = size(output))
    end
    return output
end
