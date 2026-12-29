# Build the documentation:
#
#     julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
#     julia --project=docs docs/make.jl
#
# The pages are written to docs/build; open docs/build/index.html in a browser, or serve
# them at http://localhost:8000 with
#
#     python3 -m http.server --directory docs/build 8000
#
# On GitHub, the Documentation workflow builds them and deploys them to the gh-pages branch.

using Documenter
using DeepMD
using Molly   # loads the Molly extension, whose docstrings are in the API reference

const MollyExt = Base.get_extension(DeepMD, :DeepMDMollyExt)

makedocs(;
    modules=[DeepMD, MollyExt],
    repo=Remotes.GitHub("rashidrafeek", "DeepMD.jl"),
    authors="Rashid Rafeek <rashidrafeek@gmail.com> and contributors",
    sitename="DeepMD.jl",
    format=Documenter.HTML(;
        canonical="https://rashidrafeek.github.io/DeepMD.jl",
        edit_link="main",
        prettyurls=get(ENV, "CI", "false") == "true",
    ),
    # Exported names must be documented. Internal docstrings in files that the Internals
    # page doesn't list are left out without failing the build.
    checkdocs=:exports,
    pages=[
        "Home" => "index.md",
        "Installation" => "installation.md",
        "Tutorials" => [
            "Getting started" => "tutorials/getting_started.md",
            "Molecular dynamics with Molly" => "tutorials/molly.md",
        ],
        "Guides" => [
            "Model files" => "guides/models.md",
            "Evaluating with arrays" => "guides/evaluate.md",
            "Training models" => "guides/training.md",
            "Performance" => "guides/performance.md",
            "Differences from deepmd-kit" => "guides/deepmd_kit.md",
            "Troubleshooting" => "guides/troubleshooting.md",
        ],
        "Reference" => [
            "Public API" => "api.md",
            "Internals" => "internals.md",
        ],
        "Citing" => "citing.md",
    ],
)

deploydocs(; repo="github.com/rashidrafeek/DeepMD.jl", devbranch="main")
