module CoarseGrainingEnergyFluxesSpecialFunctionsExt

using SpecialFunctions: SpecialFunctions
using CoarseGrainingEnergyFluxes: CoarseGrainingEnergyFluxes as CGEF

# `Jₙ(x)` from SpecialFunctions' host routines. Bessels.jl's method, on `AbstractFloat`, is the more specific, so a
# float takes it when both packages are loaded.
CGEF.Kernels._besselj(n::Integer, x::Real) = n == 1 ? SpecialFunctions.besselj1(x) : SpecialFunctions.besselj(n, x)

end # module
