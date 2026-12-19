"""The structures that the curvature perturbation binds, and the numbers of Section V.B and Table 5.

What it computes, at the paper's fit (band_power_fits.py: one species of 0.06 eV, the matter share held at 0.304):
  1. Table 5: the radius, the mass and the internal speed of the largest regions that have stopped growing with the
     fabric today, in linear theory, for an amplitude of the curvature perturbation f times the measured one. A region
     whose linear contrast is one has stopped growing; its mass is that of the mean matter within that radius, and its
     internal speed is sqrt(G M / R_v) with R_v the radius of a region 178 times the mean density.
  2. The share of a system's binding that its baryons alone supply, at the cosmic proportion of 5.36 parts of dark
     sessile mass to one of baryons and at the 6.6 parts of the systems above the mass threshold (Tenev 2026b, section 5.1),
     and the distance that unbound gas at 1,000 km/s moves in 6,000 years.
  3. The photons of the created bath per baryon.
  4. The time between close passages of stars near the Sun, about 0.1 star per cubic parsec at about 40 km/s, when the
     density of a galaxy goes as f^3 and its speeds as f^(1/2), so that close passages go as f^(7/2).

Inputs: none. Output: structure_scales-output.txt.
Command, from the repository root (under a minute):  python structure_scales.py
Needs numpy, scipy and CAMB (2.0.5 used).
"""
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402

P = cm.Output(os.path.join(cm.HERE, 'structure_scales-output.txt'))
# the paper's fit (band_power_fits-output.txt, part 2)
H_FIT, OMBH2, NS, LOGA, TAU = 0.68004, 0.02256, 0.97020, 3.05029, 0.06014
G_MPC = 4.30091e-9                 # Mpc (km/s)^2 per solar mass
RHO_CRIT = 2.775e11 * H_FIT ** 2   # solar masses per Mpc^3
KMS_PC_PER_YR = 1.0227e-6          # pc per yr at 1 km/s
AU_PC = 4.8481e-6


def main():
    import camb
    P('The structures that the curvature perturbation binds (structure_scales.py)')
    cp = camb.CAMBparams()
    cp.set_cosmology(H0=100 * H_FIT, ombh2=OMBH2, omch2=cm.OM_REF * H_FIT ** 2 - OMBH2 - cm.MNU / 93.14, omk=cm.OMK_REF,
                     mnu=cm.MNU, nnu=3.044, tau=TAU, TCMB=cm.T0, YHe=cm.Y_HE)
    cp.InitPower.set_params(As=math.exp(LOGA) * 1e-10, ns=NS)
    cp.set_matter_power(redshifts=[0.0], kmax=2000.0)
    res = camb.get_results(cp)
    kh, _, pkh = res.get_matter_power_spectrum(minkh=1e-4, maxkh=1500.0, npoints=3000)
    k, pk = kh * H_FIT, pkh[0] / H_FIT ** 3
    lnk = np.log(k)

    def sigma(r):
        x = k * r
        w = 3 * (np.sin(x) - x * np.cos(x)) / x ** 3
        return math.sqrt(np.trapezoid(k ** 3 * pk * w ** 2 / (2 * math.pi ** 2), lnk))

    P('')
    P('1. Table 5: the largest regions that have stopped growing with the fabric today, in linear theory')
    P(f'   linear rms contrast of the matter today within a sphere of 8 Mpc/h: {sigma(8 / H_FIT):.3f}')
    P(f'   amplitude of the curvature perturbation per logarithmic interval: {math.sqrt(math.exp(LOGA) * 1e-10):.2e}')
    rho_m = cm.OM_REF * RHO_CRIT
    for f in (0.1, 0.3, 1.0, 3.0, 10.0):
        r1 = brentq(lambda r: sigma(r) * f - 1, 2e-3, 3000.0)
        m = 4 * math.pi / 3 * rho_m * r1 ** 3
        v = math.sqrt(G_MPC * m / (r1 / 178 ** (1 / 3)))
        P(f'   f = {f:4.1f}: radius {r1:10.4f} Mpc, mass {m:.3e} solar masses, internal speed {v:9.2f} km/s')

    P('')
    P('2. The binding that the baryons of a system supply')
    for name, p in (('the cosmic proportion', 5.36), ('the systems above the mass threshold', 6.6)):
        P(f'   with {p} parts of dark mass to one of baryons ({name}): the baryons alone supply {1 / (1 + p):.3f} of the binding, '
          f'so gas at the temperature of the whole would be {1 + p:.2f} times too hot for them')
    P(f'   gas at 1,000 km/s moves {1000.0 * KMS_PC_PER_YR * 6000:.1f} pc in 6,000 yr')

    P('')
    P('3. The photons of the created bath per baryon')
    eta = 273.9e-10 * OMBH2 * (cm.T0 / 2.7255) ** -3
    P(f'   baryons per photon {eta:.3e}, so {1 / eta:.2e} photons to each baryon')

    P('')
    P('4. Close passages of stars near the Sun, for an amplitude f times the measured one')
    for f in (0.1, 1.0, 10.0):
        nv = 0.1 * f ** 3 * 40.0 * math.sqrt(f) * KMS_PC_PER_YR
        t = 1.0 / (nv * math.pi * (100.0 * AU_PC) ** 2)
        P(f'   f = {f:4.1f}: a star passes within 100 AU of a given star once every {t:.1e} yr')
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
