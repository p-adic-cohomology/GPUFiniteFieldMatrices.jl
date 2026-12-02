"""
    pluq_find_pivot_rect_kernel!(A, pivot_slot, k, m, n, N)

Find the first nonzero pivot in the active rectangular submatrix
`A[k:m, k:n]`, encoded as a linear position in `pivot_slot[1]`.
"""
function pluq_find_pivot_rect_kernel!(A, pivot_slot, k::Int32, m::Int32, n::Int32, N::Int32)
    gtid = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    ltid = Int(threadIdx().x)
    span_r = m - k + 1
    span_c = n - k + 1
    total = span_r * span_c
    stride = blockDim().x * gridDim().x
    idx = gtid
    local_min = Int32(total + 1)
    while idx <= total
        joff = (idx - 1) ÷ span_r
        ioff = (idx - 1) % span_r
        i = k + ioff
        j = k + joff
        v = _pluq_mod_t(A[i, j], N)
        if v != zero(eltype(A))
            local_min = min(local_min, idx)
        end
        idx += stride
    end
    smins = CuStaticSharedArray(Int32, 256)
    smins[ltid] = local_min
    sync_threads()
    step = Int(blockDim().x) >>> 1
    while step >= 1
        if ltid <= step
            smins[ltid] = min(smins[ltid], smins[ltid+step])
        end
        sync_threads()
        step >>>= 1
    end
    if ltid == 1
        CUDA.@atomic pivot_slot[1] = min(pivot_slot[1], smins[1])
    end
    return
end

function pluq_find_pivot_rect_warp_kernel!(
    A,
    pivot_slot,
    k::Int32,
    m::Int32,
    n::Int32,
    N::Int32,
    progress = nothing,
)
    lane = Int(threadIdx().x)
    if lane > 32
        return
    end
    span_r = m - k + 1
    span_c = n - k + 1
    first = span_r * span_c + 1
    active = FFM._pluq_ka_search_active(progress, k)
    joff = Int32(0)
    while active && joff < span_c
        row = k + Int32(lane - 1)
        pred = Int32(lane) <= span_r && _pluq_mod_t(A[row, k+joff], N) != zero(eltype(A))
        bits = CUDA.vote_ballot_sync(CUDA.FULL_MASK, pred)
        if bits != UInt32(0)
            first = joff * span_r + trailing_zeros(bits) + 1
            break
        end
        joff += 1
    end
    if lane == 1
        pivot_slot[1] = first % Int32
    end
    return
end

function pluq_find_pivot_rect_warp_shfl_kernel!(
    A,
    pivot_slot,
    k::Int32,
    m::Int32,
    n::Int32,
    N::Int32,
    progress = nothing,
)
    lane = Int32(threadIdx().x)
    if lane > Int32(32)
        return
    end
    span_r = m - k + Int32(1)
    span_c = n - k + Int32(1)
    local_min = span_r * span_c + Int32(1)
    if lane <= span_r && FFM._pluq_ka_search_active(progress, k)
        row = k + lane - Int32(1)
        joff = Int32(0)
        while joff < span_c
            if _pluq_mod_t(A[row, k+joff], N) != zero(eltype(A))
                cand = joff * span_r + lane
                local_min = min(local_min, cand)
            end
            joff += Int32(1)
        end
    end
    wmin = _pluq_warp_min_shfl_i32(local_min)
    if lane == Int32(1)
        pivot_slot[1] = wmin
    end
    return
end
