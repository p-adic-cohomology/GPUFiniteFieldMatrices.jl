module MetalRank1UpdateTests

using Random: MersenneTwister
using Test
import GPUFiniteFieldMatrices: _pluq_ka_launch_rank1!
import Metal

metal_array(::Type{S}, A::Array{T,D}) where {S,T,D} = Metal.MtlArray{T,D,S}(A)

function reference_rank1!(A, k, m, n, N)
    modulus = BigInt(N)
    for j = (k+1):n, i = (k+1):m
        A[i, j] = mod(BigInt(A[i, j]) - BigInt(A[i, k]) * BigInt(A[k, j]), modulus)
    end
    return A
end

function rank1_input(::Type{T}, N, dims) where {T}
    rng = MersenneTwister(114)
    return T.(rand(rng, (-N+1):(N-1), dims))
end

@testset "Metal PLUQ rank-one update" begin
    @test Metal.functional()
    Metal.allowscalar(false)
    try
        for storage in (Metal.SharedStorage, Metal.PrivateStorage)
            @testset "$(nameof(storage))" begin
                @testset "Exact arithmetic and padded ragged dimensions" begin
                    k, m, n = 3, 262, 137
                    for (T, N) in
                        ((Float16, 113), (Float32, 16_777_213), (Int32, 2_147_483_647))
                        host = rank1_input(T, N, (m + 6, n + 5))
                        expected = reference_rank1!(copy(host), k, m, n, N)
                        A = metal_array(storage, host)
                        @test _pluq_ka_launch_rank1!(A, k, m, n, N) === A
                        @test Array(A) == expected
                    end
                end

                @testset "Noncontiguous panel and strided pivot slot" begin
                    N = 257
                    host = rank1_input(Float32, N, (91, 27))
                    expected = copy(host)
                    rows, cols = 2:2:90, 27:-3:3
                    k, m, n = 2, 43, 8
                    reference_rank1!(view(expected, rows, cols), k, m, n, N)
                    backing = metal_array(storage, host)
                    panel = view(backing, rows, cols)
                    limit = (m - k + 1) * (n - k + 1)
                    initial = Int32[-19, limit, -7, -8, -9]
                    slot_backing = metal_array(storage, initial)
                    slot = view(slot_backing, 2:2:4)
                    @test _pluq_ka_launch_rank1!(
                        panel,
                        k,
                        m,
                        n,
                        N;
                        pivot_slot = slot,
                        pivot_limit = limit,
                    ) === panel
                    @test Array(backing) == expected
                    @test Array(slot_backing) == initial
                end

                @testset "Device guards and empty rectangles" begin
                    N = 101
                    host = rank1_input(Float32, N, (141, 91))
                    k, m, n = 4, 137, 89
                    limit = (m - k + 1) * (n - k + 1)
                    A = metal_array(storage, host)
                    slot = metal_array(storage, Int32[1])
                    for position in
                        (typemin(Int32), Int32(0), Int32(limit + 1), typemax(Int32))
                        fill!(slot, position)
                        _pluq_ka_launch_rank1!(
                            A,
                            k,
                            m,
                            n,
                            N;
                            pivot_slot = slot,
                            pivot_limit = limit,
                        )
                        @test Array(A) == host
                        @test Array(slot) == Int32[position]
                    end
                    fill!(slot, Int32(1))
                    _pluq_ka_launch_rank1!(A, k, m, n, N; pivot_slot = slot)
                    _pluq_ka_launch_rank1!(
                        A,
                        k,
                        k,
                        n,
                        N;
                        pivot_slot = slot,
                        pivot_limit = limit,
                    )
                    _pluq_ka_launch_rank1!(A, k, m, k, N)
                    @test Array(A) == host

                    # A device write immediately precedes the update on the current queue.
                    fill!(slot, Int32(1))
                    _pluq_ka_launch_rank1!(
                        A,
                        k,
                        m,
                        n,
                        N;
                        pivot_slot = slot,
                        pivot_limit = limit,
                    )
                    @test Array(A) == reference_rank1!(copy(host), k, m, n, N)
                    @test Array(slot) == Int32[1]
                end

                @testset "Pivot slot cannot alias the update" begin
                    host = rank1_input(Int32, 101, (5, 6))
                    A = metal_array(storage, host)
                    slot = view(vec(A), 7:7)
                    @test_throws ArgumentError _pluq_ka_launch_rank1!(
                        A,
                        1,
                        5,
                        6,
                        101;
                        pivot_slot = slot,
                        pivot_limit = 30,
                    )
                    @test Array(A) == host
                end
            end
        end
    finally
        Metal.allowscalar(true)
    end
end

end
