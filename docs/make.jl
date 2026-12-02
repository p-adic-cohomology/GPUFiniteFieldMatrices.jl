using Documenter
using GPUFiniteFieldMatrices

@info "Building the CPU manual. Run docs/doctest.jl on a GPU to check the tutorial examples."
makedocs(
    sitename = "GPUFiniteFieldMatrices.jl",
    modules = [GPUFiniteFieldMatrices],
    format = Documenter.HTML(prettyurls = false),
    checkdocs = :public,
    doctest = false,
    pages = [
        "Home" => "index.md",
        "Tutorial" => "tutorial.md",
        "API reference" => "api.md",
    ],
)

if !isempty(get(ENV, "GITHUB_TOKEN", ""))
    deploydocs(
        repo = "github.com/p-adic-cohomology/GPUFiniteFieldMatrices.jl.git",
        devbranch = "main",
        push_preview = true,
    )
end
