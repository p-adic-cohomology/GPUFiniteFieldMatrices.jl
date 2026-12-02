# Multiply and factor GPU matrices

```@meta
DocTestSetup = :(using GPUFiniteFieldMatrices)
```

## Set up Julia

Start Julia 1.12 in an environment with GPUFiniteFieldMatrices and the package
for your GPU installed.

```julia
using GPUFiniteFieldMatrices
```

Choose your backend and run the examples in the same Julia session.

**Metal on Apple Silicon**

```julia
import Metal
set_default_backend!(:metal)
```

**CUDA on NVIDIA**

```julia
import CUDA
set_default_backend!(:cuda)
```

## Multiply over a finite field

Use a prime modulus to work over a finite field. The GPU computes the
product modulo 7, and `Array` copies the result `[2 0; 6 1]` back to the host.

```jldoctest; output = false
A = GPUModMatrix{Float32}([1 2; 3 4]; modulus = 7)
B = GPUModMatrix{Float32}([2 1; 0 3]; modulus = 7)
C = A * B
Array(C)

# output

2×2 Matrix{Float32}:
 2.0  0.0
 6.0  1.0
```

## Multiply Karatsuba matrices

`to_karatsuba` splits each entry into a low digit and a high digit. With
digit moduli 4 and 2, the product is `[2 7; 6 7]` modulo 8.

```jldoctest; output = false
A = GPUModMatrix{Float32}([1 2; 3 4]; modulus = 8)
B = GPUModMatrix{Float32}([2 1; 0 3]; modulus = 8)
KA = to_karatsuba(Float32, A; low_modulus = 4, high_modulus = 2, modulus = 8)
KB = to_karatsuba(Float32, B; low_modulus = 4, high_modulus = 2, modulus = 8)
KC = KA * KB
Array(KC)

# output

2×2 Matrix{BigInt}:
 2  7
 6  7
```

## Compute a PLUQ factorization

PLUQ permutes rows and columns to write the permuted matrix as a product of
lower and upper triangular factors. Use `pluq` to compute the factorization,
then check that the factors multiply to the permuted input.

```jldoctest; output = false
entries = [0 1; 2 3]
A = GPUModMatrix{Float32}(entries; modulus = 7)
F = pluq(A)
product = F.L * F.U
permuted = entries[F.p, F.q]
Array(product) == permuted

# output

true
```

## Find the rank with PLUQ

The rank is the number of pivots. The two rows here are dependent, so the
rank is 1.

```jldoctest; output = false
entries = [0 1 2; 0 2 4]
A = GPUModMatrix{Float32}(entries; modulus = 7)
F = pluq(A)
F.rank

# output

1
```

## Give PLUQ a rank hint

On Metal or CUDA, pass `expected_rank` to `pluq` to use complete pivoting.
The estimate helps the routine decide when to check its progress. The
factorization still gives the exact rank. Here the estimate is 2 and the
rank is 1.

```jldoctest; output = false
entries = [0 1 2; 0 2 4]
A = GPUModMatrix{Float32}(entries; modulus = 7)
expected_rank = 2
F = pluq(A; expected_rank)
F.rank

# output

1
```
