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

mktempdir() do source
    cp(joinpath(@__DIR__, "src", "tutorial.md"), joinpath(source, "tutorial.md"))
    doctest(source, Module[]; testset = "Tutorial doctests ($backend)")
end
