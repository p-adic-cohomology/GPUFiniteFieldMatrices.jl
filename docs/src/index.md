# GPUFiniteFieldMatrices.jl

GPUFiniteFieldMatrices.jl provides exact modular matrix and vector arithmetic
on Metal and CUDA.

- [Tutorial](tutorial.md) for matrix products and PLUQ on a GPU.
- [API reference](api.md) for constructors, operations, and backend requirements.

## Build the manual

Run these commands from the repository root with Julia 1.12.

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs docs/make.jl
```

Open `docs/build/index.html` to read the manual. The build runs on the CPU.
Run the tutorial examples separately in Julia with the appropriate GPU backend.

For a pull request from a branch in this repository, the documentation check
links to a GitHub Pages preview.
