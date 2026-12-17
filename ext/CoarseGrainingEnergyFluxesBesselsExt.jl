module CoarseGrainingEnergyFluxesBesselsExt

using Bessels: Bessels
using CoarseGrainingEnergyFluxes: CoarseGrainingEnergyFluxes as CGEF

# `Jₙ(x)` from Bessels.jl, pure Julia, so device kernels compile it too.
CGEF.Kernels._besselj(n::Integer, x::AbstractFloat) = n == 1 ? Bessels.besselj1(x) : Bessels.besselj(n, x)

end # module
