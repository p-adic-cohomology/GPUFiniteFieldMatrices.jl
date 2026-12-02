import Pkg

length(ARGS) == 1 && only(ARGS) in ("metal", "cuda") ||
    error("Usage: julia --startup-file=no docs/doctest.jl <metal|cuda>")
backend = Symbol(only(ARGS))
vendor = backend === :metal ? "Metal" : "CUDA"

Pkg.activate(; temp = true)
Pkg.develop(path = dirname(@__DIR__))
Pkg.add(["Documenter", vendor])

using Documenter
using GPUFiniteFieldMatrices

if backend === :metal
    import Metal
    Metal.functional() || error("Metal doctests require a functional Metal device.")
else
    import CUDA
    CUDA.functional() ||
        error("CUDA doctests require a functional NVIDIA GPU and CUDA driver.")
end
set_default_backend!(backend)

tutorial = read(joinpath(@__DIR__, "src", "tutorial.md"), String)
if backend === :cuda
    # The `metal` label marks the doctest that needs a Metal device.
    tutorial = replace(tutorial, r"^```jldoctest metal\b[^\n]*\n.*?^```[ \t]*\r?$"ms => "")
end

mktempdir() do source
    write(joinpath(source, "tutorial.md"), tutorial)
    doctest(source, Module[]; testset = "Tutorial doctests ($backend)")
end
