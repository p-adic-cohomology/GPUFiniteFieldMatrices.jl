function _metal_batch_padded(values::AbstractArray{T,D}, q, padding) where {T,D}
    physical = map(+, size(values), padding)
    contents = fill(-199.0f0, physical)
    contents[map(d->1:d, size(values))...] .= values
    native = Metal.MtlArray{Float32,D,Metal.PrivateStorage}(contents)
    return GPUModArray(native; modulus = q, new_size = size(values))
end

function _metal_check_batch_padding(C, expected)
    backing = zeros(Float32, size(parent(C)))
    backing[map(d->1:d, size(C))...] .= expected
    @test Array(parent(C)) == backing
end

@testset "Metal exact strided products" begin
    G = GPUFiniteFieldMatrices
    Metal.allowscalar(false)
    try
        for (m, k, n, count, q) in (
            (0, 5, 3, 2, 101),
            (7, 0, 5, 3, 101),
            (9, 3, 0, 1, 101),
            (5, 3, 7, 0, 101),
            (1, 1, 1, 1, 1),
            (13, 9, 5, 4, 97),
            (7, 37, 11, 3, 1021),
        )
            a = [mod(29i + 71j + 17t, q) for i = 1:m, j = 1:k, t = 1:count]
            b = [mod(11i - 31j - 47t, q) for i = 1:k, j = 1:n, t = 1:count]
            x = [mod(47i - 61t, q) for i = 1:k, t = 1:count]
            A = _metal_batch_padded(a, q, (3, 2, 1))
            B = _metal_batch_padded(b, q, (2, 4, 2))
            X = _metal_batch_padded(x, q, (2, 1))
            C = _metal_batch_padded(zeros(m, n, count), q, (2, 3, 1))
            Y = _metal_batch_padded(zeros(m, count), q, (3, 1))
            before_A, before_B, before_X = map(p -> Array(parent(p)), (A, B, X))
            @test G.mul_batched!(C, A, B) === C
            @test G.mul_batched!(Y, A, X) === Y
            expected = Array{BigInt}(undef, m, n, count)
            expected_vector = Matrix{BigInt}(undef, m, count)
            for index = 1:count
                av, bv, xv = a[:, :, index], b[:, :, index], x[:, index]
                expected[:, :, index] .= mod.(BigInt.(av) * BigInt.(bv), q)
                expected_vector[:, index] .= mod.(BigInt.(av) * BigInt.(xv), q)
                if m > 0 && k > 0 && n > 0 && q > 1
                    opts = (; modulus = q, storage = Metal.PrivateStorage)
                    item_a = G.MtlModMatrix(av; opts...)
                    item_b = G.MtlModMatrix(bv; opts...)
                    item_x = G.MtlModVector(xv; opts...)
                    @test Array(item_a * item_b) == expected[:, :, index]
                    @test Array(item_a * item_x) == expected_vector[:, index]
                end
            end
            _metal_check_batch_padding(C, expected)
            _metal_check_batch_padding(Y, expected_vector)
            @test Array(parent(A)) == before_A
            @test Array(parent(B)) == before_B
            @test Array(parent(X)) == before_X
        end

        q = 1021
        opts = (; modulus = q, backend = :metal, storage = Metal.PrivateStorage)
        a = fill(Float32(q - 1), 5, 5, 3)
        A = G.mod_matrix_batch(Float32, a; opts..., mod = false)
        C = G.mod_matrix_batch(Float32, fill(63.0f0, size(a)); opts..., mod = false)
        incorrect_count = G.mod_matrix_batch(Float32, zeros(5, 5, 4); opts...)
        incorrect_modulus = G.mod_matrix_batch(Float32, a; opts..., modulus = 101)
        incompatible_type = G.mod_matrix_batch(Float16, a; opts...)
        wrong_pitch = GPUModArray(view(parent(A), 1:2:5, :, :); modulus = q)
        before = Array(C)
        @test_throws DimensionMismatch G.mul_batched!(C, A, incorrect_count)
        @test_throws G.ModulusMismatchError G.mul_batched!(C, A, incorrect_modulus)
        @test_throws ArgumentError G.mul_batched!(C, A, incompatible_type)
        @test_throws ArgumentError G.mul_batched!(C, A, A; max_ops = 1000)
        @test_throws ArgumentError G.mul_batched!(A, A, A)
        matching_output = G.mod_matrix_batch(Float32, fill(13.0f0, 3, 5, 3); opts...)
        @test_throws ArgumentError G.mul_batched!(matching_output, wrong_pitch, A)
        @test Array(matching_output) == fill(13.0f0, 3, 5, 3)
        @test Array(C) == before
        @test Array(A) == a
        @test G.mul_batched!(C, A, A; input_bound = q, max_ops = 2) === C
        @test Array(C) == fill(5.0f0, size(a))
    finally
        Metal.allowscalar(true)
    end
end
