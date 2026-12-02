function pluq_trsm_left_panel_warp_kernel!(A, k0::Int32, kend::Int32, n::Int32, N::Int32)
    lane = Int32(((threadIdx().x - 1) % 32) + 1)
    wid = Int32(((threadIdx().x - 1) >>> 5) + 1)
    nwarps = Int32(Int(blockDim().x) >>> 5)
    j = kend + wid + (blockIdx().x - 1) * nwarps
    stride = gridDim().x * nwarps
    while j <= n
        i = k0
        while i <= kend
            psum = Int64(0)
            t = k0 + lane - 1
            while t < i
                psum += Int64(_pluq_mod_mul_t(A[i, t], A[t, j], N))
                t += 32
            end
            v = rem(psum, Int64(N))
            v = rem(v + CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 16, 32), Int64(N))
            v = rem(v + CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 8, 32), Int64(N))
            v = rem(v + CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 4, 32), Int64(N))
            v = rem(v + CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 2, 32), Int64(N))
            v = rem(v + CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 1, 32), Int64(N))
            if lane == 1
                acc = _pluq_mod_t(A[i, j] - eltype(A)(v), N)
                A[i, j] = acc
            end
            CUDA.sync_warp(CUDA.FULL_MASK)
            i += 1
        end
        j += stride
    end
    return
end

function pluq_trsm_left_panel_warp_delayed_kernel!(
    A,
    k0::Int32,
    kend::Int32,
    n::Int32,
    N::Int32,
)
    lane = Int32(((threadIdx().x - 1) % 32) + 1)
    wid = Int32(((threadIdx().x - 1) >>> 5) + 1)
    nwarps = Int32(Int(blockDim().x) >>> 5)
    j = kend + wid + (blockIdx().x - 1) * nwarps
    stride = gridDim().x * nwarps
    while j <= n
        i = k0
        while i <= kend
            psum = zero(eltype(A))
            t = k0 + lane - Int32(1)
            while t < i
                psum += A[i, t] * A[t, j]
                t += Int32(32)
            end
            psum += CUDA.shfl_down_sync(CUDA.FULL_MASK, psum, Int32(16), Int32(32))
            psum += CUDA.shfl_down_sync(CUDA.FULL_MASK, psum, Int32(8), Int32(32))
            psum += CUDA.shfl_down_sync(CUDA.FULL_MASK, psum, Int32(4), Int32(32))
            psum += CUDA.shfl_down_sync(CUDA.FULL_MASK, psum, Int32(2), Int32(32))
            psum += CUDA.shfl_down_sync(CUDA.FULL_MASK, psum, Int32(1), Int32(32))
            if lane == Int32(1)
                A[i, j] = _pluq_mod_t(A[i, j] - psum, N)
            end
            CUDA.sync_warp(CUDA.FULL_MASK)
            i += Int32(1)
        end
        j += stride
    end
    return
end

function pluq_trsm_right_panel_warp_kernel!(A, k0::Int32, kend::Int32, n::Int32, N::Int32)
    lane = Int32(((threadIdx().x - 1) % 32) + 1)
    wid = Int32(((threadIdx().x - 1) >>> 5) + 1)
    nwarps = Int32(Int(blockDim().x) >>> 5)
    i = kend + wid + (blockIdx().x - 1) * nwarps
    stride = gridDim().x * nwarps
    while i <= n
        j = k0
        while j <= kend
            psum = Int64(0)
            t = k0 + lane - Int32(1)
            while t < j
                psum += Int64(_pluq_mod_mul_t(A[i, t], A[t, j], N))
                t += 32
            end
            v = rem(psum, Int64(N))
            v = rem(v + CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 16, 32), Int64(N))
            v = rem(v + CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 8, 32), Int64(N))
            v = rem(v + CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 4, 32), Int64(N))
            v = rem(v + CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 2, 32), Int64(N))
            v = rem(v + CUDA.shfl_down_sync(CUDA.FULL_MASK, v, 1, 32), Int64(N))
            if lane == 1
                acc = _pluq_mod_t(A[i, j] - eltype(A)(v), N)
                invdiag = _pluq_mod_inv_t(A[j, j], N)
                A[i, j] = _pluq_mod_mul_t(acc, invdiag, N)
            end
            CUDA.sync_warp(CUDA.FULL_MASK)
            j += 1
        end
        i += stride
    end
    return
end

function pluq_trsm_right_panel_warp_delayed_kernel!(
    A,
    dinv,
    dinv_offset::Int32,
    k0::Int32,
    kend::Int32,
    n::Int32,
    N::Int32,
)
    lane = Int32(((threadIdx().x - 1) % 32) + 1)
    wid = Int32(((threadIdx().x - 1) >>> 5) + 1)
    nwarps = Int32(Int(blockDim().x) >>> 5)
    i = kend + wid + (blockIdx().x - 1) * nwarps
    stride = gridDim().x * nwarps
    while i <= n
        j = k0
        while j <= kend
            psum = zero(eltype(A))
            t = k0 + lane - Int32(1)
            while t < j
                psum += A[i, t] * A[t, j]
                t += Int32(32)
            end
            psum += CUDA.shfl_down_sync(CUDA.FULL_MASK, psum, Int32(16), Int32(32))
            psum += CUDA.shfl_down_sync(CUDA.FULL_MASK, psum, Int32(8), Int32(32))
            psum += CUDA.shfl_down_sync(CUDA.FULL_MASK, psum, Int32(4), Int32(32))
            psum += CUDA.shfl_down_sync(CUDA.FULL_MASK, psum, Int32(2), Int32(32))
            psum += CUDA.shfl_down_sync(CUDA.FULL_MASK, psum, Int32(1), Int32(32))
            if lane == Int32(1)
                reduced = _pluq_mod_t(A[i, j] - psum, N)
                didx = dinv_offset + j - k0 + Int32(1)
                A[i, j] = _pluq_mod_mul_t(reduced, dinv[didx], N)
            end
            CUDA.sync_warp(CUDA.FULL_MASK)
            j += Int32(1)
        end
        i += stride
    end
    return
end
