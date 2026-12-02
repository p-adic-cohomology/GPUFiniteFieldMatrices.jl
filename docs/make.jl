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

if !isempty(get(ENV, "GITHUB_TOKEN", ""))
    deploydocs(
        repo = "github.com/p-adic-cohomology/GPUFiniteFieldMatrices.jl.git",
        devbranch = "main",
        push_preview = true,
    )
end
