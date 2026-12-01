const _PLUQ_KA_MIN_LEADING_PIVOTS = 8

@kernel inbounds = true function _pluq_ka_row_leading_columns!(leading, A, first, n)
    i = @index(Global, Linear)
    row = first + i - 1
    lead = Int32(0)
    for col = first:n
        if !iszero(A[row, col])
            lead = Int32(col)
            break
        end
    end
    leading[i] = lead
end

@kernel inbounds = true function _pluq_ka_leading_swaps!(
    A,
    perm,
    swaps,
    first,
    count,
    ::Val{Rows},
) where {Rows}
    i = @index(Global, Linear)
    for j = 1:count
        target = first + j - 1
        source = swaps[j]
        if target != source
            if Rows
                A[target, i], A[source, i] = A[source, i], A[target, i]
            else
                A[i, target], A[i, source] = A[i, source], A[i, target]
            end
            if i == 1
                perm[target], perm[source] = perm[source], perm[target]
            end
        end
    end
end

function _pluq_ka_leading_scratch(native, m, n, capacity)
    return (
        device_leads = similar(native, Int32, m),
        host_leads = Vector{Int32}(undef, m),
        first_rows = Vector{Int32}(undef, n),
        rows = Vector{Int32}(undef, capacity),
        cols = Vector{Int32}(undef, capacity),
        device_rows = similar(native, Int32, capacity),
        device_cols = similar(native, Int32, capacity),
        row_at = Vector{Int32}(undef, m),
        row_position = Vector{Int32}(undef, m),
    )
end

function _pluq_ka_select_leading!(scratch, A, first, m, n)
    (; device_leads, host_leads, first_rows, rows, cols) = scratch
    backend = KernelAbstractions.get_backend(A)
    nrows = m - first + 1
    _pluq_ka_row_leading_columns!(backend, _PLUQ_KA_GROUP_SIZE)(
        device_leads,
        A,
        first,
        n;
        ndrange = nrows,
    )
    copyto!(host_leads, 1, device_leads, 1, nrows)

    fill!(first_rows, 0)
    for i = 1:nrows
        col = host_leads[i]
        if !iszero(col) && iszero(first_rows[col])
            first_rows[col] = Int32(first + i - 1)
        end
    end
    count = 0
    for col = first:n
        row = first_rows[col]
        if !iszero(row)
            count += 1
            rows[count] = row
            cols[count] = Int32(col)
            count == length(rows) && break
        end
    end
    return count
end

function _pluq_ka_permute_leading!(A, p, q, first, count, m, n, scratch)
    (; rows, cols, device_rows, device_cols, row_at, row_position) = scratch
    for row = first:m
        row_at[row] = row_position[row] = Int32(row)
    end
    for j = 1:count
        target = first + j - 1
        source = row_position[rows[j]]
        rows[j] = source
        displaced = row_at[target]
        row_at[source] = displaced
        row_position[displaced] = source
    end
    copyto!(device_rows, 1, rows, 1, count)
    copyto!(device_cols, 1, cols, 1, count)
    swap = _pluq_ka_leading_swaps!(KernelAbstractions.get_backend(A), _PLUQ_KA_GROUP_SIZE)
    swap(A, p, device_rows, first, count, Val(true); ndrange = n)
    swap(A, q, device_cols, first, count, Val(false); ndrange = m)
    return nothing
end

function _pluq_ka_recover_leading!(A, N, p, q, opts, first, m, n, scratch)
    count = _pluq_ka_select_leading!(scratch, A, first, m, n)
    count < _PLUQ_KA_MIN_LEADING_PIVOTS && return 0
    last = first + count - 1
    _pluq_ka_permute_leading!(A, p, q, first, count, m, n, scratch)
    _pluq_ka_trsm_right!(A, N, first, last, last + 1, m, nothing)
    pluq_schur_update_rect_gpu!(A, N, first, last, m, n; options = opts)
    return count
end
