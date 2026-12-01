# Multiply and factor GPU matrices

## Set up Julia

Start Julia 1.12 in the repository root. To try the checkout in a temporary
environment, run the following.

```julia
using Pkg
Pkg.activate(; temp = true)
Pkg.develop(path = pwd())
```

Choose the setup for your GPU, then run the following sections in the same
Julia session.

**Metal on Apple Silicon**

```julia
Pkg.add(Pkg.PackageSpec(name = "Metal", version = "1.12.1"))
import Metal
backend = :metal
```

**CUDA on NVIDIA**

```julia
Pkg.add(Pkg.PackageSpec(name = "CUDA", version = "6.5.1"))
import CUDA
backend = :cuda
```

## Multiply over a finite field

Use `GPUModMatrix` with a prime modulus to work over a finite field. Here
`A * B` multiplies the matrices modulo 7 on the GPU, and `Array` brings the
result back to the host.

```julia
using GPUFiniteFieldMatrices

p = 7
A = GPUModMatrix{Float32}([1 2; 3 4]; backend, modulus = p)
B = GPUModMatrix{Float32}([2 1; 0 3]; backend, modulus = p)
Array(A * B)  # [2 0; 6 1]
```

## Multiply Karatsuba matrices

`to_karatsuba` splits each entry into a low digit and a high digit. Convert
the same inputs to `KaratsubaMatrix` and multiply them. The split has capacity
`4 * 2 = 8`, so the bottom-right entry is `15 mod 8 = 7`.

```julia
split_options = (low_modulus = 4, high_modulus = 2, modulus = 8)
KA = to_karatsuba(Float32, A; split_options...)
KB = to_karatsuba(Float32, B; split_options...)
Array(KA * KB)  # [2 7; 6 7]
```

## Find the rank with PLUQ

PLUQ permutes rows and columns to write the permuted matrix as a product of
lower and upper factors. The number of pivots gives the rank over the field.
The two rows here are dependent, so the rank is 1.

```julia
entries = [0 1 2; 0 2 4]
X = GPUModMatrix{Float32}(entries; backend, modulus = p)
F = pluq(X; options = PLUQOptions(check_prime = true))
(F.rank, Array(F.L * F.U) == entries[F.p, F.q])  # (1, true)
```

## Give PLUQ a rank hint on Metal

With the Metal setup, give the complete-pivot routine a native `Metal.MtlArray`.
It stores the two factors together in that array and returns the row
permutation, column permutation, and rank. The estimate `expected_rank`
helps the routine decide when to first read progress from the GPU. With an
estimate of 2, the routine finds one pivot and returns rank 1.

```julia
packed = Metal.MtlArray(Float32.(entries))
m, n = size(packed)
row_perm, col_perm, computed_rank =
    GPUFiniteFieldMatrices.pluq_rectangular_rank_reference_gpu!(packed, p, m, n; expected_rank = 2)
computed_rank  # 1
```
