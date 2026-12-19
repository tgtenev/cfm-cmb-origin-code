"""The reference solution's expansion in the radiation era, for the bound of Section IV.E.

The paper's fit (band_power_fits-output.txt, part 2) in the flat form that the early epochs allow: at the days after
the expansion's extrapolated beginning that the bound concerns, and up to the surface, the closed shell's curvature
(Omega_K = -0.001) is negligible and the free-streaming species, one of 0.06 eV among them, are relativistic. The
radiation is the light at T0 with three species at the standard ratio (N_eff = 3.044), massless, and the matter is
the paper's share of 0.304 less the species' mass, so that its density is not counted twice.
"""
import math

from scipy.integrate import quad

H_LITTLE = 0.68004
OMBH2 = 0.02256
OM_SHARE = 0.304
MNU = 0.06                            # eV, counted in the matter share of today, left out of the early matter here
T0 = 2.72548
NNU = 3.044
Z_STAR = 1089.4                       # the surface of the paper's fit (band_power_fits-output.txt, part 4)
A_S = math.exp(3.05029) * 1e-10       # the curvature perturbation's strength and tilt at the paper's fit
N_S = 0.97020
C_KMS = 299792.458
T0_EV = 8.617333e-5 * T0              # the light's temperature today, eV
R_H = C_KMS / (100.0 * H_LITTLE)      # the Hubble radius, Mpc
T_H = 9.77792221e9 / H_LITTLE         # the Hubble time, yr
OG = 2.4728e-5 * (T0 / 2.7255) ** 4   # the light, in the critical density at h = 1
ORAD = OG * (1 + 0.22711 * NNU)
OM = OM_SHARE * H_LITTLE ** 2 - MNU / 93.14
ODE = H_LITTLE ** 2 - OM - ORAD                # so that the rate today is H0
R0 = 0.75 * OMBH2 / OG                # the gas's loading at a scale factor of one


def E(z):
    """The reference solution's expansion rate in units of today's."""
    return math.sqrt(OM * (1 + z) ** 3 + ORAD * (1 + z) ** 4 + ODE) / H_LITTLE


def eta(z):
    """The conformal time at z, in Mpc."""
    return R_H * quad(lambda u: math.exp(u) / E(math.expm1(u)), math.log1p(z), 60.0, epsabs=0, epsrel=1e-11, limit=400)[0]


def t_ref(z):
    """The reference solution's clock at z, in years."""
    return T_H * quad(lambda u: 1.0 / E(math.expm1(u)), math.log1p(z), 60.0, epsabs=0, epsrel=1e-11, limit=400)[0]
