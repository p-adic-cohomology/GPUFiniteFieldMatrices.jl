@kernel inbounds = true function _pluq_ka_rank1_update_kernel!(
    A,
    k,
    n,
    N,
    pivot_slot,
    pivot_limit,
    ::Val{Columns},
) where {Columns}
    row, tile = @index(Global, NTuple)
    if pivot_slot === nothing || 1 <= pivot_slot[1] <= pivot_limit
        i = k + row
        first = k + (tile - 1) * Columns
        factor = A[i, k]
        for offset = 1:Columns
            j = first + offset
            if Columns == 1 || j <= n
                A[i, j] = eltype(A)(_pluq_ka_submul(A[i, j], factor, A[k, j], N))
            end
        end
    end
end

# The caller has already validated the logical bounds of A. A device slot
# supplies the pivot predicate without synchronizing the launch.
function _pluq_ka_launch_rank1!(A, k, m, n, N; pivot_slot = nothing, pivot_limit = 0)
    rows, cols = m - k, n - k
    (rows <= 0 || cols <= 0) && return A
    if pivot_slot !== nothing
        _pluq_ka_check_scratch(A, pivot_slot, Int32, 1)
    end
    backend = KernelAbstractions.get_backend(A)
    # Each Metal SIMD group visits consecutive rows in one column at a time.
    # Reuse the pivot-column load across four updates and bound the final tile.
    if rows >= 32 && cols >= 4 && parent(A) === A && _storage_backend(A) === Val(:metal)
        group, columns, tiles = (32, 4), Val(4), cld(cols, 4)
    else
        group, columns, tiles = (16, 8), Val(1), cols
    end
    _pluq_ka_rank1_update_kernel!(backend, group)(
        A,
        k,
        n,
        Int64(N),
        pivot_slot,
        pivot_limit,
        columns;
        ndrange = (rows, tiles),
    )
    return A
end
