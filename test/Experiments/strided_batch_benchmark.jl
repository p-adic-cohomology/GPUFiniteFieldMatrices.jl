using GPUFiniteFieldMatrices
using LinearAlgebra: mul!
using Metal
using Random: MersenneTwister

const GFM = GPUFiniteFieldMatrices
const PRIVATE = Metal.PrivateStorage

function warmed_ms(f; gpu = true)
    for _ = 1:2
        f()
        gpu && Metal.synchronize()
    end
    times = map(1:7) do _
        start = time_ns()
        f()
        gpu && Metal.synchronize()
        return (time_ns() - start) / 1e6
    end
    return sort!(times)[4]
end

gpu_batch(a, q) = mod_matrix_batch(
    Float32,
    a;
    backend = :metal,
    storage = PRIVATE,
    modulus = q,
    mod = false,
)

function gpu_matrix(a, q)
    native = Metal.MtlArray{Float32,2,PRIVATE}(a)
    return GPUModArray(native; modulus = q)
end

function check_batches(output, items)
    result = Array(output)
    for j in axes(result, 3)
        result[:, :, j] == Array(items[j]) || error("batch differs from per-item product")
    end
end

function benchmark_ordinary(a, b, q)
    m, k, batch = size(a)
    n = size(b, 2)
    ha, hb =
        [copy(x) for x in eachslice(a; dims = 3)], [copy(x) for x in eachslice(b; dims = 3)]
    packed_host_ms = warmed_ms(; gpu = false) do
        stack(ha)
        stack(hb)
    end
    packed_upload_ms = warmed_ms() do
        gpu_batch(a, q)
        gpu_batch(b, q)
    end
    pack_and_upload_ms = warmed_ms() do
        gpu_batch(ha, q)
        gpu_batch(hb, q)
    end
    A, B, C = gpu_batch(a, q), gpu_batch(b, q), gpu_batch(zeros(Float32, m, n, batch), q)
    left, right = [gpu_matrix(x, q) for x in ha], [gpu_matrix(x, q) for x in hb]
    output = [gpu_matrix(zeros(Float32, m, n), q) for _ = 1:batch]
    packed_ms = warmed_ms(() -> mul_batched!(C, A, B))
    per_item_ms = warmed_ms() do
        for i = 1:batch
            mul!(output[i], left[i], right[i])
        end
    end
    check_batches(C, output)
    width = min(k, GFM.find_max_stripe_ops(Float32, q))
    staging_bytes = width < k ? sizeof(Float32) * (m + n) * width * batch : 0
    return (;
        q,
        stripes = cld(k, width),
        packed_host_ms,
        packed_upload_ms,
        pack_and_upload_ms,
        packed_ms,
        per_item_ms,
        matrices_per_s = 1000 * batch / packed_ms,
        staging_bytes,
    )
end

function karatsuba_batch(a, q, radix, high)
    result = to_karatsuba(
        Float32,
        gpu_batch(a, q);
        low_modulus = radix,
        high_modulus = high,
        modulus = q,
    )
    return GFM.initialize_plan!(result)
end

function karatsuba_item(a, q, radix, high)
    low_plane = gpu_matrix(mod.(a, radix), radix)
    high_plane = gpu_matrix(floor.(a ./ radix), high)
    result = KaratsubaArray(
        low_plane,
        high_plane;
        low_modulus = radix,
        high_modulus = high,
        modulus = q,
    )
    return GFM.initialize_plan!(result)
end

function benchmark_karatsuba(a, b, q, radix, high)
    m, k, batch = size(a)
    n = size(b, 2)
    packed_upload_split_ms = warmed_ms() do
        karatsuba_batch(a, q, radix, high)
        karatsuba_batch(b, q, radix, high)
    end
    A, B, C =
        (karatsuba_batch(x, q, radix, high) for x in (a, b, zeros(Float32, m, n, batch)))
    left, right = (
        [karatsuba_item(x, q, radix, high) for x in eachslice(values; dims = 3)] for
        values in (a, b)
    )
    output = [karatsuba_item(zeros(Float32, m, n), q, radix, high) for _ = 1:batch]
    packed_ms = warmed_ms(() -> mul_batched!(C, A, B))
    per_item_ms = warmed_ms() do
        for i = 1:batch
            mul!(output[i], left[i], right[i])
        end
    end
    check_batches(C, output)
    p = GFM._karatsuba_matmul_product_plan(Float32, radix, high, radix, high, radix, high)
    widths = min.(k, (p.low.max_ops, p.middle.max_ops, p.high.max_ops))
    staging_bytes = sum(w -> w < k ? sizeof(Float32) * (m + n) * w * batch : 0, widths)
    plan_bytes = sum(K -> sizeof(parent(K.plan)), (A, B, C))
    return (;
        q,
        stripes = map(w -> cld(k, w), widths),
        packed_upload_split_ms,
        packed_ms,
        per_item_ms,
        matrices_per_s = 1000 * batch / packed_ms,
        staging_bytes,
        plan_bytes,
    )
end

Metal.functional() || error("benchmark requires functional Metal")
Metal.allowscalar(false)
rng = MersenneTwister(418)
println((; julia = VERSION, metal = pkgversion(Metal), device = string(Metal.device())))
for (m, k, n) in ((17, 23, 11), (64, 64, 64), (127, 133, 63)), batch in (1, 8, 32, 128)
    single_stripe = k == 23
    ordinary_q = single_stripe ? 101 : 1021
    karatsuba_q, radix, high = single_stripe ? (101, 16, 8) : (65521, 256, 256)
    for (family, q) in ((:ordinary, ordinary_q), (:karatsuba, karatsuba_q))
        a = Float32.(rand(rng, 0:(q-1), m, k, batch))
        b = Float32.(rand(rng, 0:(q-1), k, n, batch))
        results =
            family === :ordinary ? benchmark_ordinary(a, b, q) :
            benchmark_karatsuba(a, b, q, radix, high)
        println((; family, m, k, n, batch, results...))
        flush(stdout)
        GC.gc()
    end
end
