import Atomix

@inline _pluq_ka_search_active(::Nothing, k) = true
@inline _pluq_ka_search_active(progress, k) = @inbounds progress[1] == k - 1

# Reduce one 1-based column-major index per workgroup. Only group leaders
# update the common slot, and only when independent groups are launched.
@kernel unsafe_indices = true inbounds = true function _pluq_ka_pivot_kernel!(
    slot,
    A,
    k,
    first_col,
    rows,
    area,
    stride,
    N,
    progress,
    ::Val{Mode},
) where {Mode}
    lane = @index(Local, Linear)
    group = @index(Group, Linear)
    candidates = @localmem Int32 (_PLUQ_KA_GROUP_SIZE,)
    first = (group - 1) * _PLUQ_KA_GROUP_SIZE + lane
    candidates[lane] =
        _pluq_ka_search_active(progress, k) ?
        _pluq_ka_candidate(A, k, first_col, rows, area, first, stride, N) :
        _PLUQ_KA_NO_CANDIDATE
    @synchronize()
    for width in (64, 32, 16, 8, 4, 2, 1)
        if lane <= width
            candidates[lane] = min(candidates[lane], candidates[lane+width])
        end
        @synchronize()
    end
    if lane == 1
        position = min(candidates[1], Int32(area + 1))
        if Mode === :atomic
            Atomix.@atomic :monotonic min(slot[1], position)
        else
            slot[group] = position
        end
    end
end

const _PLUQ_KA_PIVOT_GROUPS = 128
const _PLUQ_KA_PIVOT_BATCH_SIZE = 8
const _PLUQ_KA_METAL_PIVOT_BATCH_SIZE = 64

@kernel inbounds = true function _pluq_ka_merge_minima_kernel!(slot, minima, groups)
    candidate = minima[1]
    for group = 2:groups
        candidate = min(candidate, minima[group])
    end
    slot[1] = candidate
end

function _pluq_ka_launch_pivot!(
    slot,
    A,
    k,
    first_col,
    rows,
    area,
    N,
    minima = nothing;
    progress = nothing,
)
    backend = KernelAbstractions.get_backend(A)
    groups = clamp(cld(area, _PLUQ_KA_GROUP_SIZE), 1, _PLUQ_KA_PIVOT_GROUPS)
    atomic = groups > 1 && KernelInterface.supports_atomics(backend)
    if atomic
        fill!(slot, Int32(area + 1))
    end
    if groups == 1 || atomic
        output = slot
    else
        output = minima === nothing ? similar(slot, Int32, groups) : minima
    end
    lanes = groups * _PLUQ_KA_GROUP_SIZE
    _pluq_ka_pivot_kernel!(backend, _PLUQ_KA_GROUP_SIZE)(
        output,
        A,
        k,
        first_col,
        rows,
        area,
        lanes,
        Int64(N),
        progress,
        atomic ? Val(:atomic) : Val(:local);
        ndrange = lanes,
    )
    if groups > 1 && !atomic
        _pluq_ka_merge_minima_kernel!(backend, 1)(slot, output, groups; ndrange = 1)
    end
    return slot
end

# A single Int32 slot holds the first active position, or area + 1 if absent.
function _pluq_ka_find_pivot!(slot, A::AbstractMatrix, k::Int, m::Int, n::Int, N::Int)
    _pluq_ka_check_matrix(A, N, m, n)
    _pluq_ka_check_scratch(A, slot, Int32, 1)
    length(slot) == 1 || throw(DimensionMismatch("PLUQ pivot slot must have length one"))
    1 <= k <= min(m, n) + 1 || throw(ArgumentError("invalid PLUQ pivot start"))
    rows, cols = m - k + 1, n - k + 1
    if rows > 0 && cols > (Int(_PLUQ_KA_NO_CANDIDATE) - 1) ÷ rows
        throw(OverflowError("PLUQ pivot position exceeds the Int32 range"))
    end
    return _pluq_ka_launch_pivot!(slot, A, k, k, rows, rows * cols, N)
end

@kernel inbounds = true function _pluq_ka_identity_permutations_kernel!(p, q, m, n)
    i = @index(Global, Linear)
    if i <= m
        p[i] = Int32(i)
    end
    if i <= n
        q[i] = Int32(i)
    end
end

function _pluq_ka_device_permutations(A, m, n)
    native = _elementwise_native_root(A)
    p = similar(native, Int32, m)
    q = similar(native, Int32, n)
    backend = KernelAbstractions.get_backend(A)
    _pluq_ka_identity_permutations_kernel!(backend, _PLUQ_KA_GROUP_SIZE)(
        p,
        q,
        m,
        n;
        ndrange = max(m, n),
    )
    return p, q
end

@kernel inbounds = true function _pluq_ka_swap_kernel!(
    A,
    perm,
    slot,
    progress,
    k,
    first_col,
    rows,
    area,
    ::Val{Rows},
) where {Rows}
    i = @index(Global, Linear)
    position = slot[1]
    if 1 <= position <= area
        offset = position - Int32(1)
        pivot = Rows ? k + rem(offset, rows) : first_col + div(offset, rows)
        if pivot != k
            if Rows
                A[k, i], A[pivot, i] = A[pivot, i], A[k, i]
            else
                A[i, k], A[i, pivot] = A[i, pivot], A[i, k]
            end
            if i == 1
                perm[k], perm[pivot] = perm[pivot], perm[k]
            end
        end
        if Rows && i == 1
            progress[1] = Int32(k)
        end
    end
end

@kernel unsafe_indices = true inbounds = true function _pluq_ka_scale_kernel!(
    A,
    slot,
    k,
    m,
    N,
    area,
)
    lane = @index(Local, Linear)
    group = @index(Group, Linear)
    invdiag = @localmem Int64 (1,)
    valid = 1 <= slot[1] <= area
    if lane == 1 && valid
        invdiag[1] = _pluq_ka_inverse(A[k, k], N)
    end
    @synchronize()
    row = k + (group - 1) * _PLUQ_KA_GROUP_SIZE + lane
    if valid && row <= m
        A[row, k] = eltype(A)(rem(_pluq_ka_residue(A[row, k], N) * invdiag[1], N))
    end
end

function _pluq_ka_apply_pivot!(A, N, p, q, slot, progress, k, first_col, m, n, area)
    backend = KernelAbstractions.get_backend(A)
    group = _PLUQ_KA_GROUP_SIZE
    rows = Int32(m - k + 1)
    swap = _pluq_ka_swap_kernel!(backend, group)
    swap(A, p, slot, progress, k, first_col, rows, area, Val(true); ndrange = n)
    swap(A, q, slot, progress, k, first_col, rows, area, Val(false); ndrange = m)
    if k < m
        _pluq_ka_scale_kernel!(backend, group)(
            A,
            slot,
            k,
            m,
            Int64(N),
            area;
            ndrange = cld(m - k, group) * group,
        )
        if k < n
            _pluq_ka_launch_rank1!(A, k, m, n, N; pivot_slot = slot, pivot_limit = area)
        end
    end
    return nothing
end

# For a very large trailing rectangle, scan consecutive column windows so the
# position still fits Int32. Reading the position selects the first nonempty
# window; the device consumes that window's position exactly like a full search.
function _pluq_ka_windowed_pivot!(A, slot, minima, host, k, m, n, N, max_cols)
    rows = m - k + 1
    for first_col = k:max_cols:n
        cols = min(max_cols, n - first_col + 1)
        area = rows * cols
        _pluq_ka_launch_pivot!(slot, A, k, first_col, rows, area, N, minima)
        copyto!(host, slot)
        if 1 <= host[1] <= area
            return first_col, area
        end
    end
    return 0, 0
end

# The augmented inverse consumes a host coordinate for each pivot.
function _pluq_ka_complete_pivot(A, slot, minima, host, k, m, n, N, mode, subgroup_width)
    rows = m - k + 1
    max_cols = (Int(_PLUQ_KA_NO_CANDIDATE) - 1) ÷ rows
    for first_col = k:max_cols:n
        cols = min(max_cols, n - first_col + 1)
        area = rows * cols
        if rows <= subgroup_width && cols == n - k + 1
            _pluq_subgroup_pivot!(slot, A, k, m, n, N, mode)
        else
            _pluq_ka_launch_pivot!(slot, A, k, first_col, rows, area, N, minima)
        end
        copyto!(host, slot)
        position = Int(host[1])
        if position <= area
            col, row = divrem(position - 1, rows)
            return k + row, first_col + col
        end
    end
    return 0, 0
end

function _pluq_ka_complete_scratch(A, slot)
    backend = KernelAbstractions.get_backend(A)
    minima =
        KernelInterface.supports_atomics(backend) ? nothing :
        similar(slot, Int32, _PLUQ_KA_PIVOT_GROUPS)
    return (progress = similar(slot), minima = minima)
end

function _pluq_ka_subgroup_pivot!(slot, A, k, m, n, N, mode, progress)
    return _pluq_subgroup_pivot!(slot, A, k, m, n, N, mode; progress)
end

function _pluq_ka_complete!(
    A,
    N,
    p,
    q,
    slot,
    host,
    start,
    m,
    n;
    options = PLUQOptions(),
    last = min(m, n),
    scratch = _pluq_ka_complete_scratch(A, slot),
    expected_rank::Union{Nothing,Int} = nothing,
)
    (; progress, minima) = scratch
    max_area = Int(_PLUQ_KA_NO_CANDIDATE) - 1
    k = start
    while k <= last
        max_cols = max_area ÷ (m - k + 1)
        n - k + 1 <= max_cols && break
        first_col, area =
            _pluq_ka_windowed_pivot!(A, slot, minima, host, k, m, n, N, max_cols)
        area == 0 && return k - 1
        _pluq_ka_apply_pivot!(A, N, p, q, slot, progress, k, first_col, m, n, area)
        k += 1
    end
    k > last && return k - 1

    backend = KernelAbstractions.get_backend(A)
    mode = options.pivot_warp_kernel
    is_metal = _storage_backend(A) === Val(:metal)
    subgroup_width = _pluq_pivot_subgroup_width(backend, mode)
    batch_size = is_metal ? _PLUQ_KA_METAL_PIVOT_BATCH_SIZE : _PLUQ_KA_PIVOT_BATCH_SIZE
    fill!(progress, Int32(k - 1))
    batch_start = k
    while batch_start <= last
        batch_end = if batch_start == k && expected_rank !== nothing
            clamp(expected_rank, k - 1, last - 1) + 1
        else
            batch_start + min(batch_size, last - batch_start + 1) - 1
        end
        for pivot = batch_start:batch_end
            rows = m - pivot + 1
            area = rows * (n - pivot + 1)
            if rows <= subgroup_width
                _pluq_ka_subgroup_pivot!(slot, A, pivot, m, n, N, mode, progress)
            else
                _pluq_ka_launch_pivot!(
                    slot,
                    A,
                    pivot,
                    pivot,
                    rows,
                    area,
                    N,
                    minima;
                    progress,
                )
            end
            _pluq_ka_apply_pivot!(A, N, p, q, slot, progress, pivot, pivot, m, n, area)
        end
        # Only a valid pivot advances progress. Once one is missing, the
        # remaining searches in this batch produce an invalid position.
        copyto!(host, progress)
        rank = Int(host[1])
        rank < batch_end && return rank
        batch_start = batch_end + 1
    end
    return last
end

"""
    pluq_rectangular_rank_reference_gpu!(A, N, m, n; options=PLUQOptions(), expected_rank=nothing)

Factor the logical rectangle by complete pivoting and return its permutations and rank.
Read progress after batches of up to 64 pivots on Metal and 8 on CUDA.
An `expected_rank` schedules the first read one pivot beyond the hint, bounded
by the remaining pivot range. Later batches use the backend's usual limit.
The pivot search determines the returned rank even when the hint is inaccurate.
"""
function pluq_rectangular_rank_reference_gpu!(
    A::AbstractMatrix,
    N::Int,
    m::Int,
    n::Int;
    options::PLUQOptions = PLUQOptions(),
    expected_rank::Union{Nothing,Int} = nothing,
)
    _pluq_ka_check_matrix(A, N, m, n)
    min(m, n) == 0 && return pluq_init_perm(m), pluq_init_perm(n), 0

    logical = _logical_view(A, (m, n))
    _launch_mod_arrays!(logical, logical, N, _PLUQ_KA_GROUP_SIZE)
    p, q = _pluq_ka_device_permutations(A, m, n)
    native = _elementwise_native_root(A)
    slot = similar(native, Int32, 1)
    rank = _pluq_ka_complete!(
        A,
        N,
        p,
        q,
        slot,
        _pluq_host_rank_buffer(native),
        1,
        m,
        n;
        options,
        expected_rank,
    )
    return Int.(Array(p)), Int.(Array(q)), rank
end

function pluq_rectangular_rank_gpu!(
    A::AbstractMatrix,
    N::Int,
    m::Int,
    n::Int;
    options::PLUQOptions = PLUQOptions(),
)
    return _pluq_ka_blocked!(A, N, m, n, options, Val(true))
end
