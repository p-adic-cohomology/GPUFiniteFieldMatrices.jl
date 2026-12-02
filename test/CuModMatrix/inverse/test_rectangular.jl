function _rect_id(::Type{T}, n::Int) where {T}
    M = zeros(T, n, n)
    for i = 1:n
        M[i, i] = one(T)
    end
    return M
end

function _random_full_row_rank(m::Int, n::Int, p::Int; max_tries::Int = 64)
    for _ = 1:max_tries
        Ahost = rand(0:(p-1), m, n)
        A = CuModMatrix(Ahost; modulus = p)
        try
            X = right_inverse(A)
            return A, X
        catch
        end
    end
    error("failed to sample full-row-rank matrix of size $(m)x$(n)")
end

function _random_full_col_rank(m::Int, n::Int, p::Int; max_tries::Int = 64)
    for _ = 1:max_tries
        Ahost = rand(0:(p-1), m, n)
        A = CuModMatrix(Ahost; modulus = p)
        try
            X = left_inverse(A)
            return A, X
        catch
        end
    end
    error("failed to sample full-col-rank matrix of size $(m)x$(n)")
end

function test_rectangular_inverses()
    p = 101
    for (m, n) in ((2, 3), (3, 5), (8, 16), (16, 33))
        A, X = _random_full_row_rank(m, n, p)
        AX = mod.(Array(A * X), p)
        @test AX == _rect_id(eltype(AX), m)
    end
    for (m, n) in ((3, 2), (5, 3), (16, 8), (33, 16))
        A, X = _random_full_col_rank(m, n, p)
        XA = mod.(Array(X * A), p)
        @test XA == _rect_id(eltype(XA), n)
    end
end

function test_rectangular_rank_and_failures()
    p = 101
    Awide = CuModMatrix([1 2 3 4; 2 4 6 8]; modulus = p)
    Fwide = pluq(Awide)
    @test Fwide.rank == 1
    @test GPUFiniteFieldMatrices.pluq_check_identity(Fwide, Awide)
    @test_throws LinearAlgebra.SingularException right_inverse(Awide)

    Atall = CuModMatrix([1 2; 2 4; 3 6]; modulus = p)
    Ftall = pluq(Atall)
    @test Ftall.rank == 1
    @test GPUFiniteFieldMatrices.pluq_check_identity(Ftall, Atall)
    @test_throws LinearAlgebra.SingularException left_inverse(Atall)

    Ashuffled = CuModMatrix([0 1 0 2; 0 0 1 3]; modulus = p)
    Fshuffled = pluq(Ashuffled)
    @test Fshuffled.rank == 2
    @test GPUFiniteFieldMatrices.pluq_check_identity(Fshuffled, Ashuffled)
    Xshuffled = right_inverse(Ashuffled)
    @test mod.(Array(Ashuffled * Xshuffled), p) == _rect_id(eltype(parent(Ashuffled)), 2)
end

function test_cuda_ordinary_pluq()
    for (T, p) in ((Float16, 2039), (Float32, 101), (Float64, Int(typemax(Int32)))),
        (m, n) in ((6, 6), (6, 8), (8, 6), (0, 4), (4, 0), (0, 0)),
        mode in (:ballot, :shfl)

        host = fill(T(42), m + 2, n + 2)
        logical = view(host, 1:m, 1:n)
        fill!(logical, zero(T))
        expected_rank = 0
        if !isempty(logical)
            logical[1, 1] = -2
            logical[2, 2] = -3
            logical[3, 1] = -4
            logical[3, 2] = -6
            logical[1, n] = -3
            logical[2, n] = -1
            logical[3, n] = -8
            logical[m, n-1] = -1
            logical[m, n] = -2
            expected_rank = 3
        end
        A = CuModMatrix(CUDA.CuArray(host); modulus = p, new_size = (m, n))
        options = PLUQOptions(
            blocksize = 2,
            basecase = 2,
            pivot_warp_kernel = mode,
            trsm_mode = :warp,
            check_prime = true,
        )
        copied = pluq(A; options)
        @test copied.LU !== A
        @test Array(parent(A)) == host
        inplace = pluq!(A; options)
        @test inplace.LU === A
        for F in (copied, inplace)
            @test F.rank == expected_rank
            @test sort(F.p) == collect(1:m)
            @test sort(F.q) == collect(1:n)
            @test size(F.L) == (m, m)
            @test size(F.U) == (m, n)
            @test mod.(BigInt.(Array(F.L)) * BigInt.(Array(F.U)), p) ==
                  mod.(BigInt.(logical[F.p, F.q]), p)
            actual = Array(parent(F.LU))
            @test size(actual) == size(host)
            @test actual[(m+1):end, :] == host[(m+1):end, :]
            @test actual[1:m, (n+1):end] == host[1:m, (n+1):end]
        end
    end
end
