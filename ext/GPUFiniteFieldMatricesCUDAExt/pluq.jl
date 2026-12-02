function FFM._pluq_copy(A::CuModMatrix)
    return CuModMatrix(copy(parent(A)); modulus = modulus(A), new_size = size(A))
end

function FFM._pluq_ka_subgroup_pivot!(
    slot,
    A::CuArray{T,2},
    k,
    m,
    n,
    N,
    mode,
    progress,
) where {T}
    kernel =
        mode === :shfl ? pluq_find_pivot_rect_warp_shfl_kernel! :
        pluq_find_pivot_rect_warp_kernel!
    @cuda threads=32 blocks=1 kernel(
        A,
        slot,
        Int32(k),
        Int32(m),
        Int32(n),
        Int32(N),
        progress,
    )
    return slot
end

function FFM._pluq_subgroup_trsm!(A::CuArray{T,2}, N, first, last, m, n, dinv) where {T}
    first32, last32, N32 = Int32(first), Int32(last), Int32(N)
    delayed = find_max_ops(T, N) >= last - first + 1
    if last < n
        left =
            delayed ? pluq_trsm_left_panel_warp_delayed_kernel! :
            pluq_trsm_left_panel_warp_kernel!
        @cuda threads=128 blocks=cld(n - last, 4) left(A, first32, last32, Int32(n), N32)
    end
    if last < m
        blocks = cld(m - last, 4)
        if delayed
            @cuda threads=128 blocks=blocks pluq_trsm_right_panel_warp_delayed_kernel!(
                A,
                dinv,
                first32 - Int32(1),
                first32,
                last32,
                Int32(m),
                N32,
            )
        else
            @cuda threads=128 blocks=blocks pluq_trsm_right_panel_warp_kernel!(
                A,
                first32,
                last32,
                Int32(m),
                N32,
            )
        end
    end
    return true
end

function FFM._pluq_vendor_schur!(::Val{:cuda}, trailing, L, U, N)
    T = eltype(trailing)
    N > 1 && find_max_ops(T, N) >= size(L, 2) || return false
    all(_cuda_stripe_layout, (trailing, L, U)) || return false
    if T === Float32 && CUDA.math_mode() == CUDA.FAST_MATH
        throw(
            ArgumentError(
                "PLUQ exact Schur updates require CUDA DEFAULT_MATH or PEDANTIC_MATH",
            ),
        )
    end
    mul!(trailing, L, U, -one(T), one(T))
    FFM._stripe_reduce!(trailing, N)
    return true
end
