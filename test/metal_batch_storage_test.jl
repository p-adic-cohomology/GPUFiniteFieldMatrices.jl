@testset "Metal modular batch construction" begin
    G = GPUFiniteFieldMatrices
    options = (; modulus = 101, backend = :metal, storage = Metal.PrivateStorage)
    Metal.allowscalar(false)
    try
        for count in (0, 1, 4)
            matrices = reshape(Float32.(1:(5*7*count)), 5, 7, count)
            vectors = reshape(Float32.(1:(5*count)), 5, count)
            A = G.mod_matrix_batch(Float32, matrices; options..., mod = false)
            x = G.mod_vector_batch(Float32, vectors; options..., mod = false)
            @test A isa G.GPUModMatrixBatch{Float32}
            @test x isa G.GPUModVectorBatch{Float32}
            @test size(A) == size(parent(A)) == size(matrices)
            @test size(x) == size(parent(x)) == size(vectors)
            @test G.modulus(A) == G.modulus(x) == options.modulus
            @test Array(A) == matrices
            @test Array(x) == vectors
            @test parent(G.mod_matrix_batch(Float32, parent(A); options...)) === parent(A)
            @test parent(G.mod_vector_batch(Float32, parent(x); options...)) === parent(x)
        end

        a = reshape(-14:20, 5, 7)
        b = reverse(a; dims = 2)
        matrices = G.mod_matrix_batch(Float32, [a, b]; options...)
        @test Array(matrices) == mod.(cat(a, b; dims = 3), 101)
        vectors = G.mod_vector_batch(Float32, [[-1, 13], [22, 143]]; options...)
        @test Array(vectors) == Float32[100 22; 13 42]
        @test size(
            G.mod_matrix_batch(Float32, Matrix{Int}[]; options..., shape = (5, 7)),
        ) == (5, 7, 0)
        @test size(G.mod_vector_batch(Float32, Vector{Int}[]; options..., shape = (5,))) ==
              (5, 0)
        @test_throws DimensionMismatch G.mod_matrix_batch(
            Float32,
            [a, ones(Int, 4, 7)];
            options...,
        )
        @test_throws DimensionMismatch G.mod_vector_batch(
            Float32,
            [[1], [2, 3]];
            options...,
        )
        @test_throws ArgumentError G.mod_matrix_batch(Float32, Matrix{Int}[]; options...)
        @test_throws ArgumentError G.mod_matrix_batch(
            Float32,
            view(parent(matrices), 1:2:5, :, :);
            options...,
        )
        @test_throws ArgumentError G.mod_matrix_batch(Float16, parent(matrices); options...)
        @test_throws DimensionMismatch G.mod_matrix_batch(
            Float32,
            parent(matrices);
            options...,
            new_size = (5, 7, 3),
        )

        host_a = vcat(a, fill(999, 2, 7))
        host_b = vcat(b, fill(999, 4, 7))
        GC.@preserve host_a host_b begin
            pointers = [pointer(host_a), pointer(host_b)]
            packed = G.mod_matrix_batch(
                Float32,
                pointers,
                (5, 7);
                leading_dims = [7, 9],
                options...,
            )
            @test Array(packed) == Array(matrices)
            @test_throws ArgumentError G.mod_matrix_batch(
                Float32,
                pointers,
                (5, 7);
                leading_dims = 4,
                options...,
            )
        end

        host_x = [-1, 999, 13]
        host_y = [22, 999, 999, 143]
        GC.@preserve host_x host_y begin
            packed = G.mod_vector_batch(
                Float32,
                [pointer(host_x), pointer(host_y)],
                2;
                strides = (2, 3),
                options...,
            )
            @test Array(packed) == Array(vectors)
        end
        @test_throws ArgumentError G.mod_vector_batch(
            Float32,
            [Ptr{Int}(C_NULL)],
            1;
            strides = 1,
            options...,
        )
        @test size(
            G.mod_vector_batch(Float32, [Ptr{Int}(C_NULL)], 0; strides = 1, options...),
        ) == (0, 1)
    finally
        Metal.allowscalar(true)
    end
end
