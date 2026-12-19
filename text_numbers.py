"""Numbers of the text that follow from the paper's fit and from the printed lines of two other scripts.

What it computes, at the paper's fit (band_power_fits.py, part 2) on the paper's expansion (matter share 0.304, closure
radius 31.6 Hubble radii), with the forest's least rates read from forest_bound-output.txt and the surface's distance
and conformal time from surface-output.txt and forest_bound-output.txt:
  1. The optical depth of gas whose hydrogen and helium are fully ionized out to z = 7.7, and of the same gas with its
     helium singly ionized above z = 3.5 (Section IV.A).
  2. The causal horizon at the last-scattering surface, the conformal time there over the surface's distance, as an
     angle, its radius and twice it (Section II.B).
  3. The primordial curvature perturbation's amplitude per logarithmic interval at a wavelength of 1 pc, for exact
     scale invariance, for the fitted tilt and for a tilt of one unit toward small scales (Section V.B).
  4. The tensor power of an expansion at the least rates that the forest admits, 2 H^2 / (pi^2 M_Pl^2) as General
     Relativity gives it for a nearly constant rate, and the rates at which the ratio of tensor to scalar power would
     reach 0.003, the Simons Observatory's target error, and 0.036, the BICEP/Keck bound (Section V.A).

Inputs: forest_bound-output.txt and surface-output.txt. Output: text_numbers-output.txt.
Command, from the repository root (a few seconds):  python text_numbers.py
Needs scipy.
"""
import math
import os
import re
import sys

from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402

P = cm.Output(os.path.join(cm.HERE, 'text_numbers-output.txt'))
FIT = dict(h=0.68004, ombh2=0.02256, ns=0.97020, logA=3.05029, tau=0.06014)
MPC_M = 3.0856775814913673e22
C_M = 299792458.0
G_SI = 6.67430e-11
SIGMA_T = 6.6524587321e-29          # m^2
HBAR_EV_S = 6.582119569e-16
M_PL_EV = 2.435e27                   # the reduced Planck mass
M_HE_OVER_M_H = 3.9715               # as CAMB counts helium
K_PIVOT = 0.05                       # per Mpc
Z_REION, Z_HE2 = 7.7, 3.5


def read(name, pattern):
    with open(os.path.join(cm.HERE, name), encoding='utf-8') as f:
        found = re.findall(pattern, f.read(), re.M)
    if not found:
        raise SystemExit(f'{name}: no line matches {pattern!r}; run the script that writes it first')
    return found


def main():
    h = FIT['h']
    h0 = 100.0 * h * 1e3 / MPC_M                                     # s^-1
    om, omk = cm.OM_REF, cm.OMK_REF
    orad = 2.4728e-5 * (1.0 + 0.22711 * 3.044) / h ** 2              # photons and massless species
    olam = 1.0 - om - omk - orad
    a_s = math.exp(FIT['logA']) * 1e-10
    P("Numbers of the text from the paper's fit and the printed lines of other scripts (text_numbers.py)")
    P(f"   the paper's fit: h = {h}, ombh2 {FIT['ombh2']}, ns {FIT['ns']}, ln(1e10 A_s) {FIT['logA']}; matter share {om}, "
      f"Omega_K {omk:.4f}")

    # 1. the optical depth of the gas ionized out to z = 7.7
    rho_crit = 3.0 * h0 ** 2 / (8.0 * math.pi * G_SI)
    n_h0 = (1.0 - cm.Y_HE) * FIT['ombh2'] / h ** 2 * rho_crit / cm.M_P
    f_he = cm.Y_HE / (M_HE_OVER_M_H * (1.0 - cm.Y_HE))

    def e_of(z):
        return math.sqrt(om * (1 + z) ** 3 + omk * (1 + z) ** 2 + orad * (1 + z) ** 4 + olam)

    def dtau(z, electrons_per_h):
        return SIGMA_T * C_M * n_h0 * (1 + z) ** 2 * electrons_per_h / (h0 * e_of(z))

    full = quad(dtau, 0.0, Z_REION, args=(1.0 + 2.0 * f_he,))[0]
    single = quad(dtau, 0.0, Z_HE2, args=(1.0 + 2.0 * f_he,))[0] + quad(dtau, Z_HE2, Z_REION, args=(1.0 + f_he,))[0]
    P('')
    P(f'1. The optical depth of gas ionized out to z = {Z_REION} (Section IV.A)')
    P(f'   hydrogen and helium fully ionized throughout: tau = {full:.4f}')
    P(f'   helium singly ionized above z = {Z_HE2}, doubly below: tau = {single:.4f}')

    # 2. the causal horizon at the last-scattering surface
    eta = float(read('forest_bound-output.txt', r'the surface at ([0-9.]+) Mpc')[0])
    dist = float(read('surface-output.txt', r'z\* = [0-9.]+, ([0-9.]+) Mpc')[0])
    rad = math.degrees(eta / dist)
    P('')
    P('2. The causal horizon at the last-scattering surface (Section II.B)')
    P(f'   conformal time at the surface {eta} Mpc (forest_bound-output.txt), distance {dist} Mpc (surface-output.txt):')
    P(f'   the horizon subtends {rad:.2f} degrees in radius and {2.0 * rad:.2f} degrees across')

    # 3. the curvature perturbation at a wavelength of 1 pc
    k_pc = 2.0 * math.pi / 1e-6                                       # per Mpc
    P('')
    P('3. The curvature perturbation per logarithmic interval at a wavelength of 1 pc (Section V.B)')
    for label, ns in (('exact scale invariance', 1.0), ('the fitted tilt', FIT['ns']), ('a tilt of one unit toward small scales', 2.0)):
        amp = math.sqrt(a_s * (k_pc / K_PIVOT) ** (ns - 1.0))
        P(f'   {label}, n_s = {ns}: {amp:.2e}')

    # 4. the tensor power of the rapid expansion
    rates = {s: float(v) for s, v in read('forest_bound-output.txt', r'^\s+s = (0|1): .*?the expansion rate ([0-9.e+]+) times')}
    P('')
    P('4. The tensor power of the rapid expansion at the least rates that the forest admits (Section V.A)')
    P(f'   tensor power 2 H^2 / (pi^2 M_Pl^2), M_Pl = {M_PL_EV:.3e} eV the reduced Planck mass; scalar amplitude {a_s:.4e}')
    for s in ('0', '1'):
        hh = rates[s] * h0 * HBAR_EV_S
        pt = 2.0 * hh ** 2 / (math.pi ** 2 * M_PL_EV ** 2)
        P(f'   s = {s}: {rates[s]:.3g} times today\'s rate, H = {hh:.3e} eV; tensor power {pt:.2e}, against the scalar {pt / a_s:.1e}')
    for r, what in ((0.003, "the Simons Observatory's target error"), (0.036, 'the BICEP/Keck bound')):
        hh = M_PL_EV * math.pi * math.sqrt(r * a_s / 2.0)
        P(f'   a ratio of tensor to scalar power of {r}, {what}, needs H = {hh:.2e} eV, {hh / (h0 * HBAR_EV_S):.1e} times today\'s rate')
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
