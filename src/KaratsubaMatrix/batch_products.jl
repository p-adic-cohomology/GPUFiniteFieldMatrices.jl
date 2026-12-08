function _karatsuba_batch_storage(K)
    return map(_karatsuba_native, _karatsuba_product_storage(K))
end

function _karatsuba_batch_logical(planes, dims)
    return map(data -> size(data) == dims ? data : _logical_view(data, dims), planes)
end

"""
    mul_batched!(C::KaratsubaArray{T,3}, A, B)

Multiply corresponding matrix slices in homogeneous Karatsuba stacks.
Use [`to_karatsuba`](@ref) on a GPU matrix stack, or construct the stack from
dense GPU component planes. Initialize each operand's plan before calling.
Plans and destinations require exclusive use while the GPU work is in
flight. Repeated input `A === B` uses one sum plan.

Input low and high digits must be nonnegative integers below their respective
split moduli. The inputs must share a low radix. The destination may have its
own radix and high modulus. The three products use separate exactness budgets
and reduce modulo the destination's component capacity, which is also the
modulus for reconstruction. All operands must share the represented modulus.
"""
function mul_batched!(
    C::KaratsubaArray{TC,3},
    A::KaratsubaArray{TA,3},
    B::KaratsubaArray{TB,3},
) where {TC,TA,TB}
    modulus(C) == modulus(A) == modulus(B) ||
        throw(ModulusMismatchError("Karatsuba batch operands must have one common modulus"))
    TC === TA === TB ||
        throw(ArgumentError("Karatsuba batch operands must have matching element types"))
    dims = _batch_product_dims(C, A, B)
    c, a = _karatsuba_batch_storage(C), _karatsuba_batch_storage(A)
    same_input = A === B
    b = same_input ? a : _karatsuba_batch_storage(B)
    for plane in (c..., a..., b...)
        _karatsuba_check_device(c[1], plane)
    end
    _karatsuba_check_product_aliases(c, a, b, same_input)
    products = _karatsuba_matmul_product_plan(
        TC,
        low_modulus(A),
        high_modulus(A),
        low_modulus(B),
        high_modulus(B),
        low_modulus(C),
        high_modulus(C),
    )
    groups = ((c[1], a[1], b[1]), (c[2], a[3], b[3]), (c[3], a[2], b[2]))
    parameters = (products.low, products.middle, products.high)
    chunks = map(groups, parameters) do group, p
        _batch_stripe_preflight(group..., dims, p.modulus, p.input_bound, p.max_ops)
    end

    _with_batch_device(c[1]) do
        active = !any(iszero, dims)
        if active
            _karatsuba_sum_planes!(_karatsuba_batch_logical(a, size(A))...)
            same_input || _karatsuba_sum_planes!(_karatsuba_batch_logical(b, size(B))...)
        end
        for (group, p, chunk) in zip(groups, parameters, chunks)
            _batch_stripes!(group, dims, p.modulus, chunk)
        end
        if active
            backend = KernelAbstractions.get_backend(c[1])
            _karatsuba_gemm_recombine_kernel!(backend, _ELEMENTWISE_WORKGROUP_SIZE)(
                _karatsuba_batch_logical(c, size(C))...,
                Int64(products.output_radix),
                Int64(products.radix_mod_capacity),
                Int64(products.radix_squared_mod_capacity),
                Int64(products.output_capacity);
                ndrange = length(C),
            )
        end
    end
    return C
end
