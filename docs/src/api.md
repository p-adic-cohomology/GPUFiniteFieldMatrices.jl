# API reference

```@meta
CurrentModule = GPUFiniteFieldMatrices
```

## Backend selection

Use Metal.jl 1.12 on Apple Silicon or CUDA.jl 6.5 or later in the 6.x series
on NVIDIA hardware with a working CUDA driver. Load the vendor package in
the same Julia environment as `GPUFiniteFieldMatrices`.
For host input, an explicit `backend = :metal` or `:cuda` takes priority,
followed by the task-local setting from `with_backend(:metal) do ... end` and
the process setting from `set_default_backend!`. The initial setting
`:auto` picks a loaded, functional CUDA backend first, then Metal.
`default_backend()` returns the selected backend symbol. Automatic selection
throws `ArgumentError` when neither backend is available.

```@docs
set_default_backend!
with_backend
```

## Modular arrays

| Type | Storage or dimensions |
| --- | --- |
| `GPUModArray{T,D}` | `D`-dimensional array with element type `T` on the selected GPU. |
| `GPUModMatrix{T}`, `GPUModVector{T}` | Two- and one-dimensional aliases of `GPUModArray`. |
| `MtlModArray`, `MtlModMatrix`, `MtlModVector` | Metal constructors and types. |
| `CuModArray`, `CuModMatrix`, `CuModVector` | CUDA constructors and types. |

`GPUModArray{T,D}(values; modulus, backend)` uploads host values and reduces
them modulo the supplied positive integer. Pass `mod = false` for values
that are already residues. An untyped `GPUModArray`, `GPUModMatrix`, or
`GPUModVector` takes the source element type. The untyped vendor
constructors use `Float32` for host input.

Passing a native GPU array or view wraps its existing storage with the
supplied modulus. The wrapper takes its backend, device, storage mode, and
element type from the input. Use `new_size = (rows, cols)` or
`new_size = (length,)` to expose a smaller leading region. `Base.parent(A)`
returns the native storage or view. This is Julia's array-wrapper convention.
In Oscar, `parent` denotes an ambient algebraic object, such as a ring or
matrix space. `size(A)` and `Array(A)` report the logical shape and entries,
and equality also compares the stored modulus.

For allocation on Metal, pass `storage = Metal.SharedStorage` or
`Metal.PrivateStorage` to choose a storage mode. Use `device = Metal.device()`
or another `Metal.MTLDevice` to select a device. CUDA uses its default storage
mode and accepts a `CUDA.CuDevice` or a one-based device index.

| Storage type | Maximum positive modulus | Backends |
| --- | ---: | --- |
| `Float16` | `2^11` | Metal, CUDA |
| `Float32` | `2^24` | Metal, CUDA |
| `Float64` | `2^53` | CUDA |

An oversized modulus raises `DomainError`. An unsupported storage type
raises `ArgumentError`.

- `zeros(GPUModMatrix{T}, rows, cols; modulus, backend)` and
  `rand(GPUModMatrix{T}, rows, cols; modulus, backend)` allocate zero or random
  residues. The vector forms take one dimension. These factories and host
  uploads round the storage dimensions up to multiples of
  `GPUFiniteFieldMatrices.TILE_WIDTH` (32) and zero the padding.
- `identity_matrix(MtlModMatrix{Float32}, n; modulus)` allocates an `n × n`
  identity. Use `CuModMatrix{Float32}` for CUDA.
- `similar(A)` creates a zero buffer, and `copy(A)` copies the logical
  entries into independent storage. Both preserve the backend, device, and
  storage mode. `GPUFiniteFieldMatrices.similar_with_modulus(A, q)` creates
  a zero buffer with modulus `q`.
- `copyto!(dest, A)` and `copy!(dest, A)` copy logical entries as-is
  into a destination of the same shape, leaving its padding and modulus
  intact. `fill!(A, value)` reduces `value` modulo `modulus(A)` and
  fills the logical region. `GPUFiniteFieldMatrices.zero!(A)` fills it with zero.

```@docs
GPUModArray
modulus
```

## Elementwise arithmetic and modulus changes

Modular arrays support allocating addition, subtraction, negation, scalar
multiplication, and division by a scalar invertible modulo the stored modulus.
For two array operands, use the same logical shape, modulus, backend, and
device.

The following methods return the destination. For mutating arithmetic with a
positive `modulus_override`, the calculation uses that modulus and the
destination retains its stored modulus.

| Call | Operation |
| --- | --- |
| `GPUFiniteFieldMatrices.add!(C, A, B)`, `GPUFiniteFieldMatrices.sub!(C, A, B)` | Write the sum or difference into `C`. |
| `GPUFiniteFieldMatrices.neg!(C, A)` | Write the negation of `A` into `C`. |
| `scalar_add!(C, A, x)`, `scalar_sub!(C, A, x)` | Add or subtract a scalar entrywise. |
| `elementwise_multiply!(C, A, B)` | Multiply corresponding entries into `C`. |
| `mod_elements!(A; modulus_override = nothing)` | Reduce the logical entries of `A` in place. |

`change_modulus(A, q)` allocates a copy with modulus `q`. It reduces the
entries if `q` is smaller than the stored modulus. For the in-place variant,
keep the wrapper returned by `GPUFiniteFieldMatrices.change_modulus!!(A, q)`.
It carries the new modulus and shares the old storage, so aliases see any
reduction. Use `mod(A, q)` to allocate and reduce regardless of the previous
modulus.

`GPUFiniteFieldMatrices.mod_inv(a, q)` returns the multiplicative inverse of
the integer residue `a` modulo `q`. It throws `LinearAlgebra.SingularException`
if the inverse is undefined.

```@docs
ModulusMismatchError
```

## Modular matrix and vector products

`A * B` and `A * x` allocate products. `LinearAlgebra.mul!` writes into
an existing modular matrix or vector of the product shape. Operands must be on
one GPU with matching floating element types, and the destination must use
separate storage. Metal products use MPS and require `Float32`. CUDA uses
cuBLAS and accepts `Float16`, `Float32`, and `Float64`.

The inputs must share a stored modulus. Matrix `mul!` also requires this
modulus on the destination. Vector `mul!` allows a positive
`modulus_override` for the calculation, with the destination retaining its
stored modulus. Use the qualified `GPUFiniteFieldMatrices.stripe_mul` and
`GPUFiniteFieldMatrices.stripe_mul!` for direct control of reduction and stripe
sizes.

Choose `input_bound` as an exclusive upper bound on every input entry, which
must be a nonnegative integer. The bound defaults to the input modulus and
must be an integer greater than one. The caller supplies it without a scan.
For a stripe of `s` terms and reduction modulus `q`, put
`w = (input_bound - 1)^2`. The accumulation budget requires
`(s + 1) * w <= 2^p - 1` and `s * w + q - 1 <= 2^p - 1`, using `p = 11`,
24, or 53 for the three storage types in order. Choose a smaller admissible
input bound if the stored modulus is large but the entries are small.

```@docs
stripe_mul
stripe_mul!
```

### Strided matrix and vector batches

A `GPUModMatrixBatch{T}` is a `GPUModArray{T,3}` with axes (row, column,
batch). A `GPUModVectorBatch{T}` has axes (entry, batch) and shares its type
with `GPUModMatrix{T}`. Use the explicit constructors to upload dense
host stacks, pack equal-shape host allocations, or wrap dense GPU storage.
`mul_batched!` processes corresponding slices of caller-provided stacks.

```@docs
mod_matrix_batch
mod_vector_batch
mul_batched!
```

## PLUQ, rank, and determinant

Use a prime modulus for factorization, rank, determinant, and inverse
operations. These routines take GPU modular matrices with floating-point
residue storage and a modulus that fits in `Int32`. Use `Float32` on Metal.
`PLUQOptions(check_prime = true)` checks primality at entry.

`pluq(A; options)` preserves `A` and `pluq!(A; options)` overwrites it with
packed factors. Both return a `PLUQ` whose `F.L` and `F.U` properties
materialize the factors on the GPU. The host permutations `F.p` and `F.q`
give the identity `Array(F.L * F.U) == Array(A_original)[F.p, F.q]` for
canonical residues. `F.rank` records the rank of a square or rectangular
input.

`LinearAlgebra.rank(A; options)` and `LinearAlgebra.det(A; options)` factor
the matrix. Pass an existing `PLUQ` to `rank(F)` or `det(F)` to reuse the
factors. The determinant applies to square matrices and is returned as a
residue modulo the stored prime.

```@docs
PLUQOptions
PLUQ
pluq
pluq!
```

### Complete pivoting with a rank hint

On Metal or CUDA, pass an `Int` estimate as `expected_rank` to `pluq` or
`pluq!`. The factorization uses complete pivoting and schedules the first
progress check around the estimate. The pivot search computes the exact rank
even with an inaccurate hint. Omit the hint to use blocked PLUQ.

## Inverses and batches

`inv(A; options)` returns a new square modular inverse. The default
`:pluq` strategy requires a safe floating product budget.
`PLUQOptions(inverse_strategy = :augmented)` selects GPU augmented elimination
when that budget is insufficient. `GPUFiniteFieldMatrices.inverse_pluq(A; options)`
selects the PLUQ inverse directly. Square inversion requires full rank,
`right_inverse(A; options)` requires full row rank, and
`left_inverse(A; options)` requires full column rank. For `A` of size
`m × n`, the one-sided inverses have size `n × m`.

On Metal, `trsm_mode = :warp` uses subgroup triangular solves for eligible
panels on supported devices. `:auto` also considers `trsm_warp_threshold`.
`:panel` uses the regular panel solve. The qualified triangular inverse
methods accept a square or wide triangular matrix with an invertible leading
square block and preserve the input.

```@docs
is_invertible
is_invertible_with_inverse
inverse_pluq
right_inverse
left_inverse
upper_triangular_inverse_no_copy
lower_triangular_inverse_no_copy
```

Batched routines take a vector of modular matrices and return results in
input order. Set `batch_streams = 1` for Metal. In the two-argument forms,
provide one distinct destination per input with the required shape and
matching modular storage.

```@docs
pluq_batched
pluq_batched!
inverse_batched
```

- `GPUFiniteFieldMatrices.pluq_batched_NxN!(mats)` factors a batch of
  same-size square matrices in place. The fixed-size entry points
  `pluq_batched_4x4!`, `pluq_batched_8x8!`, `pluq_batched_16x16!`, and
  `pluq_batched_32x32!` require the indicated square size. They are also
  qualified with `GPUFiniteFieldMatrices`.
- The qualified `inverse_batched_4x4!`, `inverse_batched_8x8!`,
  `inverse_batched_16x16!`, and `inverse_batched_32x32!` overwrite their
  inputs with `(mats)` or write into distinct destinations with
  `(dests, mats)`. Select `inverse_strategy = :augmented` in the options
  for the fixed-size augmented inverse kernel.

Invalid shapes raise `DimensionMismatch`, incompatible moduli raise
`GPUFiniteFieldMatrices.ModulusMismatchError`, and singular inverses raise
`LinearAlgebra.SingularException`. A modulus or product outside the
inverse arithmetic range can raise `OverflowError`.

## Karatsuba arrays

`KaratsubaMatrix` and `KaratsubaVector` are the two- and one-dimensional forms
of `KaratsubaArray`. Use `to_karatsuba(T, A; low_modulus, high_modulus, modulus)`
to split entries, or omit `T` to use the input element type. Wrap existing
components with `KaratsubaMatrix(low, high; low_modulus, high_modulus, modulus)`
or the corresponding `KaratsubaArray` or `KaratsubaVector` constructor.
The components must have the same concrete type and logical shape.

Reconstruction gives `low_part(K) + low_modulus(K) * high_part(K)` entrywise.
`Array(K)` reconstructs on the host using `BigInt` intermediates.
`from_karatsuba(T, K)` returns a native array on the components' backend and
device, or an `Array` for CPU components. GPU conversions use logical entries
and preserve the storage mode. Conversion that cannot represent an entry in
`T` raises `InexactError`. GPU output uses integer or floating storage up to
64 bits. For floating output on Metal, use `Float16` or `Float32`.

For floating components with `p` exact integer bits, the representation
modulus `M` must satisfy `M < 2^(p - 2)` on CPU and CUDA, or `M <= 2^p` on
Metal. Split moduli on modular components follow the storage limits above.

`zeros(KaratsubaMatrix{T}, rows, cols; backend, low_modulus, high_modulus, modulus)`
allocates a GPU buffer. For CPU components, use
`KaratsubaMatrix{T,Matrix{T}}` or `KaratsubaVector{T,Vector{T}}` in `zeros`.
The CPU forms support conversion and pointwise arithmetic. `copy(K)` copies
both components and creates a fresh workspace if the source has one.

```@docs
KaratsubaArray
low_part
high_part
low_modulus
high_modulus
```

### Karatsuba products

`A * B` and `A * x` allocate the product using the split and representation
modulus of `A`. Each product entry is a residue modulo the destination
capacity `low_modulus(dest) * high_modulus(dest)`, which must fit the exact
integer range of the working type for a nonempty product.
For `LinearAlgebra.mul!`, allocate an independent destination of the product
shape and call `GPUFiniteFieldMatrices.initialize_plan!` on each input and
the destination.
Allocating products manage their own workspace.

Metal products take native `MtlArray` or modular `MtlModArray` components
with `Float32` elements. CUDA products take `CuModArray` components with
matching `Float32` or `Float64` elements. Use a single GPU device for all
operands and their workspaces. The operands must share the same representation
modulus. Keep each digit in its own range, `[0, low_modulus)` or
`[0, high_modulus)`. Splitting preserves the high quotient, so pick a split
whose capacity covers all input entries.

- For matrix products, the inputs share a low radix. The destination may
  have a different low radix. The three component products each have a safe
  stripe budget.
- For matrix-vector products, all operands share a low radix `R` and the
  destination's high modulus divides `R`. Each whole dot product, component
  sum, and recombination must fit the exact integer range of the working
  type. `GPUFiniteFieldMatrices.karatsuba_gemv!(dest, A, x)` writes into its
  first argument under the same contract as `mul!`.
