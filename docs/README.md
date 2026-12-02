# Build and test the manual

Run these commands from the repository root with Julia 1.12. The CPU build
needs only the documentation environment.

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs docs/make.jl
```

Open `docs/build/index.html` to read the manual. The documentation check for
a pull request from this repository links to its GitHub Pages preview.

Run the tutorial doctests on a machine with the corresponding GPU. Each
command uses a temporary Julia environment with the package checkout and the
selected backend.

```sh
julia --startup-file=no docs/doctest.jl metal
julia --startup-file=no docs/doctest.jl cuda
```

Metal runs all five examples, including the rank hint. CUDA runs the four
examples that apply to either backend. The command fails if the selected
backend is unavailable.
