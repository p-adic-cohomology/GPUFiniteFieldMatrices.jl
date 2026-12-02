module MetalPLUQPivotRecoveryTests

using Test
import GPUFiniteFieldMatrices
import KernelInterface
import Metal
using ..MetalOrdinaryPLUQTests: LARGE_PRIME, check_padding, padded, reference, upload

const FFM = GPUFiniteFieldMatrices
const PANEL_OPTIONS = FFM.PLUQOptions(blocksize = 3, basecase = 3, schur_tile = 8)

function recovery_matrix(N)
    rows = [1, 8, 9, 4, 10, 6, 11, 7, 12, 5, 3, 2, 13]
    A = zeros(Int, length(rows), length(rows))
    for (j, i) in enumerate(rows)
        A[i, j] = 1 + mod(j, 7)
    end
    # This outer product is removed by the first pivot. Its contribution in
    # the unfinished diagonal square must only be subtracted once.
    tail = 2:length(rows)
    lower = [mod(5i, N) for i in tail]
    upper = [mod(3j, N) for j in tail]
    A[tail, 1] = A[1, 1] .* lower
    A[1, tail] = upper
    A[tail, tail] .+= lower * transpose(upper)
    return mod.(A, N)
end

function check_blocked(input, N, S, expected_rank; options = PANEL_OPTIONS)
    original = padded(input)
    m, n = size(input)
    A = FFM.MtlModMatrix{Float32}(
        upload(original, S);
        modulus = N,
        new_size = (m, n),
        mod = false,
    )
    F = FFM.pluq!(A; options)
    @test F.LU === A
    @test F.rank == expected_rank
    @test sort(F.p) == collect(1:m)
    @test sort(F.q) == collect(1:n)
    @test mod.(BigInt.(Array(F.L)) * BigInt.(Array(F.U)), N) ==
          mod.(BigInt.(input[F.p, F.q]), N)
    check_padding(Array(parent(A)), original, m, n)
    return F
end

function check_leading_recovery(S)
    N = 7
    options = FFM.PLUQOptions(blocksize = 8, pivot_policy = :leading_columns)
    rows = [1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15, 7]
    cols = [1, 2, 4, 5, 6, 8, 9, 11, 12, 13, 14, 16, 17]
    input = zeros(Int, 18, 20)
    for (row, col) in zip(rows, cols)
        input[row, col] = 1 + mod(col, 6)
        input[row, col+2] = 4
    end
    input[16, :] = mod.(2 .* input[10, :] .+ input[7, :], N)
    for row = 2:size(input, 1)
        input[row, :] = mod.(input[row, :] .+ mod(row, N) .* input[1, :], N)
    end
    F = check_blocked(input, N, S, length(rows); options)
    @test F.p[1:9] == rows[1:9]
    @test F.q[1:9] == cols[1:9]

    sparse = zeros(Int, 10, 12)
    sparse[9, 10] = 3
    sparse[10, 11] = 2
    check_blocked(sparse, N, S, 2; options)
    check_blocked(zeros(Int, 10, 12), N, S, 0; options)
end

mutable struct ProgressReads
    value::Vector{Int32}
    count::Int
end

function Base.copyto!(host::ProgressReads, device::Metal.MtlArray{Int32,1})
    copyto!(host.value, device)
    host.count += 1
    return host
end

Base.getindex(host::ProgressReads, i::Int) = host.value[i]

function check_complete(input, N, S, mode, expected_rank)
    original = padded(input)
    m, n = size(input)
    packed, expected_p, expected_q, reference_rank = reference(input, N)
    # Batched submission reads the batch containing the failed search.
    steps = min(expected_rank + 1, min(m, n))
    options = FFM.PLUQOptions(pivot_warp_kernel = mode)
    schedules = (
        ((;), cld(steps, 64)),
        ((; expected_rank), 1),
        ((; expected_rank = 0), 1 + cld(steps - 1, 64)),
        ((; expected_rank = typemax(Int)), 1),
    )
    for (schedule, expected_reads) in schedules
        A = upload(original, S)
        p, q = FFM._pluq_ka_device_permutations(A, m, n)
        slot = similar(p, Int32, 1)
        reads = ProgressReads(Vector{Int32}(undef, 1), 0)
        rank =
            FFM._pluq_ka_complete!(A, N, p, q, slot, reads, 1, m, n; options, schedule...)
        @test rank == reference_rank == expected_rank
        @test Array(p) == expected_p
        @test Array(q) == expected_q
        actual = Array(A)
        @test actual[1:m, 1:n] == packed
        check_padding(actual, original, m, n)
        @test reads.count == expected_reads
    end

    A = upload(original, S)
    p, q, rank =
        FFM.pluq_rectangular_rank_reference_gpu!(A, N, m, n; options, expected_rank)
    @test (p, q, rank) == (expected_p, expected_q, reference_rank)
    actual = Array(A)
    @test actual[1:m, 1:n] == packed
    check_padding(actual, original, m, n)
end

function check_public_rank_hint(S)
    N = 101
    input = recovery_matrix(N)
    original = padded(input)
    m, n = size(input)
    A = FFM.MtlModMatrix{Float32}(
        upload(original, S);
        modulus = N,
        new_size = (m, n),
        mod = false,
    )
    packed, p, q, rank = reference(input, N)

    F = FFM.pluq(A; options = PANEL_OPTIONS, expected_rank = 1)
    @test F.LU !== A
    @test Array(parent(A)) == original
    @test (F.p, F.q, F.rank, Array(F.LU)) == (p, q, rank, packed)

    G = FFM.pluq!(A; options = PANEL_OPTIONS, expected_rank = n + 1)
    @test G.LU === A
    @test (G.p, G.q, G.rank, Array(A)) == (p, q, rank, packed)
    check_padding(Array(parent(A)), original, m, n)
end

function check_windowed(S)
    m, n, N = 7, 11, 101
    input = zeros(Int, m, n)
    input[5:6, [7, 10]] = [3 2; 6 4]
    original = padded(input)
    A = upload(original, S)
    p, q = FFM._pluq_ka_device_permutations(A, m, n)
    slot = similar(p, Int32, 1)
    reads = ProgressReads(Vector{Int32}(undef, 1), 0)
    (; progress, minima) = FFM._pluq_ka_complete_scratch(A, slot)
    # Use small windows to exercise the oversized path's column offset
    # without allocating a matrix with billions of elements.
    first_col, area = FFM._pluq_ka_windowed_pivot!(A, slot, minima, reads, 1, m, n, N, 3)
    @test (first_col, area, reads.count) == (7, 21, 3)
    FFM._pluq_ka_apply_pivot!(A, N, p, q, slot, progress, 1, first_col, m, n, area)
    packed, expected_p, expected_q, reference_rank = reference(input, N)
    @test only(Array(progress)) == reference_rank == 1
    @test Array(p) == expected_p
    @test Array(q) == expected_q
    actual = Array(A)
    @test actual[1:m, 1:n] == packed
    check_padding(actual, original, m, n)
end

@testset "Metal PLUQ panel recovery and pivot submission" begin
    @test Metal.functional()
    Metal.allowscalar(false)
    try
        width = KernelInterface.sub_group_size(Metal.MetalBackend())
        batch = 64
        m = max(width + 3, 2batch + 1)
        n = m + 5
        full = zeros(Int, m, n)
        for j = 1:m
            full[m-j+1, j+1] = 1 + mod(j, 7)
        end
        full[m-1, 2] = 5
        full[m-1, n] = 4
        partial_rank = batch + 2
        singular = copy(full)
        singular[:, (partial_rank+2):end] .= 0
        zero_input = zeros(Int, m, n)

        for S in (Metal.SharedStorage, Metal.PrivateStorage)
            @testset "$(nameof(S))" begin
                for N in (101, LARGE_PRIME)
                    input = recovery_matrix(N)
                    F = check_blocked(input, N, S, size(input, 1))
                    # Three fresh panels choose their local pivots before the
                    # first active global column. Permanent complete pivoting
                    # after the first repair would keep those columns in order.
                    @test F.q[1:8] == [1, 2, 4, 3, 6, 5, 8, 7]
                end
                N = 101
                rank_one = collect(1:13) * transpose(collect(2:14))
                check_blocked(rank_one, N, S, 1)
                check_blocked(zeros(Int, 5, 7), N, S, 0)
                wide = [2 4 6 1 8; 4 8 12 7 3; 6 12 18 9 4]
                check_blocked(wide, N, S, 3)
                check_blocked(Matrix(transpose(wide)), N, S, 3)
                check_leading_recovery(S)
                check_public_rank_hint(S)

                for mode in (:ballot, :shfl)
                    check_complete(full, N, S, mode, m)
                    check_complete(singular, N, S, mode, partial_rank)
                    check_complete(zero_input, N, S, mode, 0)
                end
                check_windowed(S)
            end
        end
    finally
        Metal.allowscalar(true)
    end
end

end
