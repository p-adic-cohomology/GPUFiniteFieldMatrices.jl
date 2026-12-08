const GPUModMatrixBatch{T} = GPUModArray{T,3}
const GPUModVectorBatch{T} = GPUModArray{T,2}

_batch_dense(::AbstractArray) = false
function _upload_mod_batch end

function _batch_host_values(::Type{T}, values, modulus, normalize) where {T}
    !normalize && values isa Array{T} && return values
    return _modular_host_values(T, values, modulus, normalize)
end

function _mod_batch(
    ::Type{T},
    values::AbstractArray;
    modulus::Integer,
    mod::Bool = true,
    new_size = nothing,
    backend = nothing,
    storage = :default,
    device = nothing,
) where {T}
    if _storage_backend(values) !== nothing
        _batch_dense(values) ||
            throw(ArgumentError("a batch requires dense native storage"))
        return _construct_modular_array(
            T,
            values;
            modulus,
            new_size,
            backend,
            storage,
            device,
        )
    end
    selected = _requested_backend(backend)
    _require_backend(selected)
    vendor = Val(selected)
    _validate_backend_storage(vendor, T, modulus)
    N = _validate_storage_modulus(T, modulus)
    dims = _normalize_logical_size(size(values), new_size)
    converted = _batch_host_values(T, values, N, mod)
    return _upload_mod_batch(vendor, convert(Array{T}, converted), dims, N; storage, device)
end

function _batch_item_shape(shape, rank)
    shape isa Tuple && length(shape) == rank && all(d -> d isa Integer && d >= 0, shape) ||
        throw(ArgumentError("expected $rank nonnegative integer item dimensions"))
    return Int.(shape)
end

function _pack_batch(
    ::Type{T},
    items,
    rank;
    shape = nothing,
    modulus::Integer,
    mod::Bool = true,
    kwargs...,
) where {T}
    dims = if shape === nothing
        isempty(items) && throw(ArgumentError("specify shape for an empty collection"))
        size(first(items))
    else
        _batch_item_shape(shape, rank)
    end
    all(item -> size(item) == dims, items) ||
        throw(DimensionMismatch("all batch items must have shape $dims"))
    all(item -> _storage_backend(item) === nothing, items) ||
        throw(ArgumentError("separate batch items must be host arrays"))
    N = _validate_storage_modulus(T, modulus)
    packed = Array{T}(undef, dims..., length(items))
    for (index, item) in enumerate(items)
        copyto!(selectdim(packed, rank + 1, index), _batch_host_values(T, item, N, mod))
    end
    return _mod_batch(T, packed; modulus = N, mod = false, kwargs...)
end

function _batch_pitches(spec, count, minimum)
    pitches = spec isa Integer ? (spec,) : spec
    (pitches isa AbstractVector || pitches isa Tuple) ||
        throw(ArgumentError("expected an integer pitch or a collection of pitches"))
    spec isa Integer ||
        length(pitches) == count ||
        throw(DimensionMismatch("one pitch is required per pointer"))
    all(pitch -> pitch isa Integer && pitch >= minimum, pitches) ||
        throw(ArgumentError("pitches must be integers ≥ $minimum"))
    return spec isa Integer ? fill(Int(spec), count) : collect(Int, pitches)
end

function _check_batch_pointers(pointers::AbstractVector{Ptr{S}}, active) where {S}
    isbitstype(S) && S <: Real ||
        throw(ArgumentError("CPU pointers must declare an inline real element type"))
    _storage_backend(pointers) === nothing ||
        throw(ArgumentError("the pointer list must be on the CPU"))
    if active && any(ptr -> ptr == C_NULL, pointers)
        throw(ArgumentError("nonempty batch items require non-null pointers"))
    end
    return nothing
end

function _batch_pointer_span(ptr::Ptr{S}, width, step, count) where {S}
    span = Base.Checked.checked_add(width, Base.Checked.checked_mul(step, count - 1))
    Base.Checked.checked_mul(span, sizeof(S))
    return unsafe_wrap(Vector{S}, ptr, span; own = false)
end

"""
    mod_matrix_batch(T, stack; modulus, backend=nothing, mod=true, storage=:default,
                    device=nothing, new_size=nothing)
    mod_matrix_batch(T, matrices; shape=nothing, kwargs...)
    mod_matrix_batch(T, pointers::AbstractVector{Ptr{S}}, (rows, cols);
                    leading_dims, kwargs...)

Construct a homogeneous GPU matrix batch with axes (row, column, batch) and
one modulus. Dense host arrays already in this layout upload as one stack.
Set `mod=false` for preconverted residues in a dense `Array{T,3}` to skip host
conversion. Compatible dense backend-native arrays wrap without copying or
normalizing; `new_size` may specify logical extents within the backing array.

An equal-shape collection of host matrices is packed before upload. Pass
`shape=(rows, cols)` for an empty collection. In the pointer form, each
`Ptr{S}` addresses a CPU column-major matrix of the declared shape.
`leading_dims` is a column pitch in elements, common to all matrices or
specified per pointer. Keep the pointed-to allocations valid and readable
through the call, using `GC.@preserve` for Julia-managed owners. Packing
keeps the batch dimension exact.
"""
mod_matrix_batch(::Type{T}, stack::AbstractArray{S,3}; kwargs...) where {T,S} =
    _mod_batch(T, stack; kwargs...)

mod_matrix_batch(
    ::Type{T},
    matrices::AbstractVector{<:AbstractMatrix};
    kwargs...,
) where {T} = _pack_batch(T, matrices, 2; kwargs...)

function mod_matrix_batch(
    ::Type{T},
    pointers::AbstractVector{Ptr{S}},
    shape::Tuple{Integer,Integer};
    leading_dims,
    modulus::Integer,
    mod::Bool = true,
    kwargs...,
) where {T,S}
    rows, cols = _batch_item_shape(shape, 2)
    active = rows > 0 && cols > 0
    _check_batch_pointers(pointers, active)
    pitches = _batch_pitches(leading_dims, length(pointers), rows)
    N = _validate_storage_modulus(T, modulus)
    packed = Array{T}(undef, rows, cols, length(pointers))
    if active
        for (index, ptr) in enumerate(pointers)
            pitch = pitches[index]
            source = _batch_pointer_span(ptr, rows, pitch, cols)
            for col = 1:cols
                offset = (col - 1) * pitch
                column = view(source, (offset+1):(offset+rows))
                copyto!(view(packed, :, col, index), _batch_host_values(T, column, N, mod))
            end
        end
    end
    return _mod_batch(T, packed; modulus = N, mod = false, kwargs...)
end

"""
    mod_vector_batch(T, stack; kwargs...)
    mod_vector_batch(T, vectors; shape=nothing, kwargs...)
    mod_vector_batch(T, pointers::AbstractVector{Ptr{S}}, entries; strides, kwargs...)

Construct a homogeneous GPU vector batch with axes (entry, batch). Supply
an `entries × batch` stack or an equal-length collection of host vectors.
Pass `shape=(entries,)` for an empty collection. For CPU pointers, `strides`
gives the entry step in elements, common to all vectors or specified per
pointer. The storage, normalization and lifetime rules match
[`mod_matrix_batch`](@ref). The result shares its type with `GPUModMatrix`.
"""
mod_vector_batch(::Type{T}, stack::AbstractMatrix; kwargs...) where {T} =
    _mod_batch(T, stack; kwargs...)

mod_vector_batch(
    ::Type{T},
    vectors::AbstractVector{<:AbstractVector};
    kwargs...,
) where {T} = _pack_batch(T, vectors, 1; kwargs...)

function mod_vector_batch(
    ::Type{T},
    pointers::AbstractVector{Ptr{S}},
    entries::Integer;
    strides,
    modulus::Integer,
    mod::Bool = true,
    kwargs...,
) where {T,S}
    (rows,) = _batch_item_shape((entries,), 1)
    _check_batch_pointers(pointers, rows > 0)
    pitches = _batch_pitches(strides, length(pointers), 1)
    N = _validate_storage_modulus(T, modulus)
    packed = Matrix{T}(undef, rows, length(pointers))
    if rows > 0
        for (index, ptr) in enumerate(pointers)
            pitch = pitches[index]
            source = _batch_pointer_span(ptr, 1, pitch, rows)
            column = view(source, 1:pitch:length(source))
            copyto!(view(packed, :, index), _batch_host_values(T, column, N, mod))
        end
    end
    return _mod_batch(T, packed; modulus = N, mod = false, kwargs...)
end
