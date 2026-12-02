# The fused panel has already reduced the Schur complement inside kend.
# Finish the outer solves and apply the update only to the two outer strips.
function _pluq_ka_finish_panel!(A, N, opts, start, last, kend, m, n, dinv)
    depth = last - start + 1
    use_subgroup =
        last == kend &&
        eltype(A) === Float32 &&
        _storage_backend(A) === Val(:metal) &&
        (
            opts.trsm_mode === :warp ||
            (opts.trsm_mode === :auto && depth <= opts.trsm_warp_threshold)
        ) &&
        _ki_trsm_supports_subgroups(KernelInterface.get_backend(A))
    if use_subgroup
        _ki_trsm_panel!(
            A,
            N,
            start,
            last,
            n;
            side = :left,
            uplo = :lower,
            unit_diagonal = true,
        )
        _ki_trsm_panel!(
            A,
            N,
            start,
            last,
            m;
            side = :right,
            uplo = :upper,
            unit_diagonal = false,
        )
    else
        # Partial panels already solved the right-hand sides within kend.
        _pluq_ka_trsm_left!(A, N, start, last, kend + 1, n)
        _pluq_ka_trsm_right!(A, N, start, last, kend + 1, m, dinv)
    end
    if last == min(m, n) || kend == max(m, n)
        return A
    end
    if last == kend
        pluq_schur_update_rect_gpu!(A, N, start, last, m, n; options = opts)
    else
        q = _validate_elementwise_modulus(eltype(A), A, N)
        panel = start:last
        _pluq_schur_update_block!(A, q, panel, (last+1):m, (kend+1):n, opts)
        _pluq_schur_update_block!(A, q, panel, (kend+1):m, (last+1):kend, opts)
    end
    return A
end

function _pluq_ka_blocked!(A, N, m, n, opts, rectangular::Val)
    _pluq_ka_check_matrix(A, N, m, n)
    stop = min(m, n)
    stop == 0 && return pluq_init_perm(m), pluq_init_perm(n), 0

    logical = _logical_view(A, (m, n))
    _launch_mod_arrays!(logical, logical, N, _PLUQ_KA_GROUP_SIZE)
    native = _elementwise_native_root(A)
    p, q = _pluq_ka_device_permutations(A, m, n)
    dinv = similar(native, eltype(A), stop)
    slot = similar(native, Int32, 1)
    host = Vector{Int32}(undef, 1)
    max_panel = isqrt(Int(_PLUQ_KA_NO_CANDIDATE) - 1)
    scratch = nothing
    leading_scratch = nothing
    leading_capacity =
        opts.pivot_policy === :leading_columns && _storage_backend(A) === Val(:metal) ?
        min(opts.blocksize, stop, max_panel) : 0
    start, rank = 1, 0
    while start <= stop
        remaining = stop - start + 1
        use_basecase = rectangular isa Val{false} && remaining <= opts.basecase
        depth = use_basecase ? remaining : min(opts.blocksize, remaining)
        kend = start + min(depth, max_panel) - 1
        panel_rank =
            _pluq_ka_panel!(A, N, p, q, dinv, slot, host, start, kend, m, n, rectangular)
        rank = start + panel_rank - 1
        if panel_rank > 0
            _pluq_ka_finish_panel!(A, N, opts, start, rank, kend, m, n, dinv)
        end
        if rank < kend
            pivot = rank + 1
            if min(leading_capacity, stop - rank) >= _PLUQ_KA_MIN_LEADING_PIVOTS
                if leading_scratch === nothing
                    leading_scratch =
                        _pluq_ka_leading_scratch(native, m, n, leading_capacity)
                end
                recovered = _pluq_ka_recover_leading!(
                    A,
                    N,
                    p,
                    q,
                    opts,
                    pivot,
                    m,
                    n,
                    leading_scratch,
                )
                if recovered > 0
                    rank += recovered
                    start = rank + 1
                    continue
                end
            end
            # A single complete pivot repairs the panel boundary. The rank-one
            # update leaves the rest ready for a fresh blocked panel.
            scratch === nothing && (scratch = _pluq_ka_complete_scratch(A, slot))
            rank = _pluq_ka_complete!(
                A,
                N,
                p,
                q,
                slot,
                host,
                pivot,
                m,
                n;
                options = opts,
                last = pivot,
                scratch,
            )
            rank < pivot && break
        end
        start = rank + 1
    end
    return Int.(Array(p)), Int.(Array(q)), rank
end

function pluq_blocked_gpu!(A::AbstractMatrix, N::Int, opts::PLUQOptions, n::Int)
    return _pluq_ka_blocked!(A, N, n, n, opts, Val(false))
end
