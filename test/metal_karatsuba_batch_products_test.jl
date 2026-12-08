function _metal_batch_karatsuba(values, radix, high, q)
    source = mod_matrix_batch(
        Float32,
        values;
        modulus = q,
        mod = false,
        backend = :metal,
        storage = Metal.PrivateStorage,
    )
    return to_karatsuba(
        Float32,
        source;
        low_modulus = radix,
        high_modulus = high,
        modulus = q,
    )
end

function _metal_batch_karatsuba_output(dims, radix, high, q)
    low_plane = _metal_batch_padded(zeros(dims), radix, (2, 3, 1))
    high_plane = _metal_batch_padded(zeros(dims), high, (3, 2, 1))
    return KaratsubaArray(
        low_plane,
        high_plane;
        low_modulus = radix,
        high_modulus = high,
        modulus = q,
    )
end

@testset "Metal exact Karatsuba batches" begin
    G = GPUFiniteFieldMatrices
    q, radix, high = (65521, 256, 256)
    output_radix, output_high = (128, 400)
    capacity = output_radix * output_high
    Metal.allowscalar(false)
    try
        for (m, k, n, count) in ((9, 143, 7, 3), (5, 0, 3, 2), (7, 11, 5, 0))
            a = [mod(6193i + 7901j + 409t, q) for i = 1:m, j = 1:k, t = 1:count]
            b = [mod(2017i - 2003j + 191t, q) for i = 1:k, j = 1:n, t = 1:count]
            A = _metal_batch_karatsuba(a, radix, high, q)
            B = _metal_batch_karatsuba(b, radix, high, q)
            C = _metal_batch_karatsuba_output((m, n, count), output_radix, output_high, q)
            @test size(parent(low_part(A))) == size(a)
            @test size(parent(high_part(B))) == size(b)
            foreach(G.initialize_plan!, (A, B, C))
            @test size(parent(A.plan)) == size(A)
            @test size(parent(C.plan)) == size(C)
            @test G.mul_batched!(C, A, B) === C
            expected = Array{BigInt}(undef, m, n, count)
            for index = 1:count
                av, bv = a[:, :, index], b[:, :, index]
                expected[:, :, index] .= mod.(BigInt.(av) * BigInt.(bv), capacity)
                if k > 0
                    opts = (; modulus = q, storage = Metal.PrivateStorage)
                    a_one = to_karatsuba(
                        Float32,
                        G.MtlModMatrix(av; opts...);
                        low_modulus = radix,
                        high_modulus = high,
                        modulus = q,
                    )
                    b_one = to_karatsuba(
                        Float32,
                        G.MtlModMatrix(bv; opts...);
                        low_modulus = radix,
                        high_modulus = high,
                        modulus = q,
                    )
                    c_one = zeros(
                        KaratsubaMatrix{Float32},
                        m,
                        n;
                        backend = :metal,
                        storage = Metal.PrivateStorage,
                        low_modulus = output_radix,
                        high_modulus = output_high,
                        modulus = q,
                    )
                    foreach(G.initialize_plan!, (a_one, b_one, c_one))
                    LinearAlgebra.mul!(c_one, a_one, b_one)
                    @test Array(c_one) == expected[:, :, index]
                end
            end
            @test Array(C) == expected
            _metal_check_batch_padding(low_part(C), mod.(expected, output_radix))
            _metal_check_batch_padding(high_part(C), expected .÷ output_radix)
            @test Array(A) == a
            @test Array(B) == b
        end

        a = reshape([mod(1337i, q) for i = 1:(13*13*4)], 13, 13, 4)
        A = _metal_batch_karatsuba(a, radix, high, q)
        C = zeros(
            KaratsubaArray{Float32,3},
            size(a)...;
            backend = :metal,
            storage = Metal.PrivateStorage,
            low_modulus = output_radix,
            high_modulus = output_high,
            modulus = q,
        )
        @test size(parent(low_part(C))) == size(a)
        @test size(parent(high_part(C))) == size(a)
        @test_throws ArgumentError G.mul_batched!(C, A, A)
        foreach(G.initialize_plan!, (A, C))
        @test_throws ArgumentError G.mul_batched!(A, A, A)
        owned_plan = A.plan
        A.plan = low_part(A)
        @test_throws ArgumentError G.mul_batched!(C, A, A)
        A.plan = owned_plan
        @test all(iszero, Array(C))
        @test Array(A) == a
        @test G.mul_batched!(C, A, A) === C
        for index in axes(a, 3)
            input = BigInt.(a[:, :, index])
            @test Array(C)[:, :, index] == mod.(input * input, capacity)
        end
    finally
        Metal.allowscalar(true)
    end
end
