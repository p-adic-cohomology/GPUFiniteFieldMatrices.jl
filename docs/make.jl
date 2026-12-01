using Documenter
using GPUFiniteFieldMatrices

makedocs(
    sitename = "GPUFiniteFieldMatrices.jl",
    modules = [GPUFiniteFieldMatrices],
    format = Documenter.HTML(prettyurls = false),
    checkdocs = :public,
    pages = [
        "Home" => "index.md",
        "Tutorial" => "tutorial.md",
        "API reference" => "api.md",
    ],
)
