"""
    pluq_schur_update_rect_gpu!(A, N, k0, kend, m, n; options=PLUQOptions())

Apply the packed-panel Schur update to the logical trailing block of a native
device matrix. Panel factors, preceding entries, and backing padding are
preserved. A panel of zero width or an empty trailing block is a no-op.
"""
function pluq_schur_update_rect_gpu!(
    A::AbstractMatrix{T},
    N::Int,
    k0::Int,
    kend::Int,
    m::Int,
    n::Int;
    options::PLUQOptions = PLUQOptions(),
) where {T<:AbstractFloat}
    Base.require_one_based_indexing(A)
    if !(0 <= m <= size(A, 1) && 0 <= n <= size(A, 2)) ||
       !(1 <= k0 <= kend + 1 && 0 <= kend <= min(m, n))
        throw(
            DimensionMismatch("Schur panel and trailing block must fit the logical input"),
        )
    end
    _storage_backend(A) === nothing &&
        throw(ArgumentError("Schur updates require native GPU storage"))
    q = _validate_elementwise_modulus(T, A, N)
    k0 > kend && return A

    panel = k0:kend
    rows = (kend+1):m
    cols = (kend+1):n
    return _pluq_schur_update_block!(A, q, panel, rows, cols, options)
end

function _pluq_schur_update_block!(A, q, panel, rows, cols, options)
    (isempty(rows) || isempty(cols)) && return A

    L = view(A, rows, panel)
    U = view(A, panel, cols)
    trailing = view(A, rows, cols)
    _pluq_vendor_schur!(_storage_backend(A), trailing, L, U, q) && return A

    tile = min(options.schur_tile, 16)
    _launch_ordinary_matmul!(trailing, L, U, q, tile, options.schur_transpose_u, Val(true))
    return A
end

"""
Try an exact vendor Schur update and return whether the update was queued.
Use a separate product with vendor APIs that require disjoint backing storage.
"""
function _pluq_vendor_schur!(::Val, trailing, L, U, q)
    _ordinary_vendor_budget(trailing, q) >= size(L, 2) || return false
    product = stripe_mul(GPUModArray(L; modulus = q), GPUModArray(U; modulus = q))
    data = _logical_view(parent(product), size(product))
    _launch_binary_arrays!(
        trailing,
        trailing,
        data,
        q,
        Val(:sub),
        _ELEMENTWISE_WORKGROUP_SIZE,
    )
    return true
end

function pluq_schur_update_gpu!(A, N, k0, kend, n; options::PLUQOptions = PLUQOptions())
    return pluq_schur_update_rect_gpu!(A, N, k0, kend, n, n; options)
end
