"""The atomic clock that the microwave pattern holds, and the times along the trajectory (Sections III.C and IV.C).

What it computes, at the paper's fit (band_power_fits.py: one species of 0.06 eV, the matter share held at 0.304), on the
expansion that CAMB computes for that fit on the closed shell:
  1. Planck's reading of the hydrogen atom's two-photon decay rate from the band powers, in Planck 2015 results XIII
     (Planck Collaboration 2016a, section 6.7.2, Eqs. 82b and 82d), against the theoretical rate of 8.2206 per second
     that Planck quotes.
  2. A three-level atom (Peebles 1968) with the case-B recombination coefficient and the fudge factor of Seager,
     Sasselov and Scott (1999), hydrogen only, with the matter at the light's temperature. A trajectory run F times
     faster than the atoms tick is modelled by dividing every atomic rate by F at the same expansion. The escape of the
     Lyman-alpha photons, an effect of the expansion, and the Thomson opacity per interval of redshift keep their
     regular values, as for light and sound that keep pace with the trajectory. The atom is run with the two-photon
     rate at the lower edge of Planck's two-standard-deviation range, the speed-up that moves the peak of the
     visibility as far is found, and the atom is run at the speed-up that would compress the trajectory up to the
     last-scattering surface into the surface's seen age, 6,000 years over 1 + z*.
  3. The spans of the recombination along the trajectory, from hydrogen 99 percent ionized to the late half-peak of the
     visibility, and the times of the surface and of today.
  4. The times along the trajectory: its redshift and the light's temperature 6,000 years after its beginning, its time
     at the redshifts of the first stars in standard cosmology, and at the Bullet Cluster's redshift, with the age at
     which Earth sees that system and the distance that its galaxies cross in that time.

Inputs: none. Output: atomic_clock-output.txt.
Command, from the repository root (under a minute):  python atomic_clock.py
Needs numpy, scipy and CAMB (2.0.5 used).
"""
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camb  # noqa: E402
import common as cm  # noqa: E402

P = cm.Output(os.path.join(cm.HERE, 'atomic_clock-output.txt'))
# the paper's fit (band_power_fits-output.txt, part 2)
FIT = dict(h=0.68004, ombh2=0.02256, ns=0.97020, logA=3.05029, tau=0.06014)

C_M = 2.99792458e8
K_B = 1.380649e-23
H_PL = 6.62607015e-34
M_E = 9.1093837015e-31
M_H = 1.6735575e-27
EV = 1.602176634e-19
SIGMA_T = 6.6524587321e-29
G_N = 6.67430e-11
MPC_M = 3.0856775814913673e22
B1 = 13.605693 * EV                  # hydrogen's ground-state binding
LAM_A = 121.5670e-9                  # the Lyman-alpha wavelength, m
A2S_THEORY = 8.2206                  # per s, the theoretical two-photon rate that Planck quotes
PLANCK_A2S = ((7.72, 0.60, 'the band powers alone (Eq. 82b)'), (7.75, 0.61, 'with the acoustic distances (Eq. 82d)'))
SPAN = 6000.0                        # yr, the young timeline's span; the surface is seen at an age of SPAN / (1 + z*)
N_H0 = (1.0 - cm.Y_HE) * FIT['ombh2'] * 3.0 * (1.0e5 / MPC_M) ** 2 / (8.0 * math.pi * G_N) / M_H
Z_START = 1800.0
ZGRID = np.linspace(0.0, Z_START, 36001)


class Trajectory:
    """The expansion of the paper's fit, from CAMB: the rate H(z) in 1/s and the time t(z) in yr."""

    def __init__(self):
        res = camb.get_results(cm.camb_shell(FIT, mnu=cm.MNU))
        self.res = res
        self.zstar = float(res.get_derived_params()['zstar'])
        zz = np.linspace(0.0, Z_START + 50.0, 18501)
        self._h = CubicSpline(zz, np.asarray(res.hubble_parameter(zz)) * 1.0e3 / MPC_M)

    def H(self, z):
        return float(self._h(z))

    def t(self, z):
        return float(self.res.physical_time(z)) * 1.0e9


def saha_x(z):
    T = cm.T0 * (1.0 + z)
    s = (2.0 * math.pi * M_E * K_B * T / H_PL ** 2) ** 1.5 * math.exp(-B1 / (K_B * T)) / (N_H0 * (1.0 + z) ** 3)
    return 0.5 * (-s + math.sqrt(s * s + 4.0 * s))


def dxdz(z, y, tr, F, a2s):
    """Peebles' three-level atom with every atomic rate divided by F."""
    x = min(max(y[0], 0.0), 1.0)
    T = cm.T0 * (1.0 + z)
    t4 = T / 1.0e4
    alpha_b = 1.14e-19 * 4.309 * t4 ** -0.6166 / (1.0 + 0.6703 * t4 ** 0.5300)
    therm = (2.0 * math.pi * M_E * K_B * T / H_PL ** 2) ** 1.5
    beta = alpha_b * therm * math.exp(-B1 / (K_B * T))
    beta2 = alpha_b * therm * math.exp(-B1 / (4.0 * K_B * T))
    alpha_b, beta, beta2, a2 = alpha_b / F, beta / F, beta2 / F, a2s / F
    nh = N_H0 * (1.0 + z) ** 3
    hz = tr.H(z)
    lya = 8.0 * math.pi * hz / (LAM_A ** 3 * max((1.0 - x) * nh, 1e-30))
    cc = (lya + a2) / (lya + a2 + beta2)
    return [cc * (x * x * nh * alpha_b - (1.0 - x) * beta) / ((1.0 + z) * hz)]


def run_atom(tr, F=1.0, a2s=A2S_THEORY):
    """The ionized share of hydrogen and the visibility over the redshift grid."""
    sol = solve_ivp(dxdz, (Z_START, 0.0), [saha_x(Z_START)], args=(tr, F, a2s), method='Radau', rtol=1e-9, atol=1e-13,
                    dense_output=True)
    x = np.clip(sol.sol(ZGRID)[0], 0.0, 1.0)
    hz = np.array([tr.H(z) for z in ZGRID])
    dtau = x * N_H0 * (1.0 + ZGRID) ** 3 * SIGMA_T * C_M / ((1.0 + ZGRID) * hz)
    tau = np.concatenate(([0.0], np.cumsum(0.5 * (dtau[1:] + dtau[:-1]) * np.diff(ZGRID))))
    g = np.exp(-tau) * dtau
    i = int(np.argmax(g))
    lo = np.interp(0.5 * g[i], g[:i + 1], ZGRID[:i + 1])
    hi = np.interp(-0.5 * g[i], -g[i:], ZGRID[i:])
    z_tau1 = float(np.interp(1.0, tau, ZGRID)) if tau[-1] > 1.0 else float('nan')
    high = ZGRID > 1000.0
    z99 = float(np.interp(0.99, x[high], ZGRID[high]))
    return dict(z_peak=float(ZGRID[i]), fwhm=float(hi - lo), half_lo=float(lo), half_hi=float(hi), z_tau1=z_tau1, z99=z99,
                x_star=float(np.interp(tr.zstar, ZGRID, x)))


def show(label, r, tr):
    P(f"   {label:<58} peak of the visibility at z {r['z_peak']:7.1f}, width {r['fwhm']:6.1f}; optical depth 1 at z "
      f"{r['z_tau1']:7.1f}; ionized share at z* = {tr.zstar:.1f}: {r['x_star']:.4f}")


def main():
    P('The atomic clock that the microwave pattern holds, and the times along the trajectory (atomic_clock.py)')
    tr = Trajectory()
    P(f"   the paper's fit on the closed shell: h {FIT['h']}, ombh2 {FIT['ombh2']}, one species of {cm.MNU} eV, the matter share "
      f"{cm.OM_REF}; helium by mass {cm.Y_HE}; z* = {tr.zstar:.1f}")
    P('')
    P("1. The two-photon decay rate that Planck reads from the band powers")
    for val, err, lab in PLANCK_A2S:
        P(f'   {lab}: {val:.2f} +- {err:.2f} per s, {val / A2S_THEORY:.3f} +- {err / A2S_THEORY:.3f} of the theoretical {A2S_THEORY} per s; '
          f'two standard deviations span {val - 2 * err:.2f} to {val + 2 * err:.2f} per s')

    P('')
    P('2. A three-level atom with the trajectory run F times faster than the atoms tick')
    ref = run_atom(tr)
    show(f'the regular trajectory, two-photon rate {A2S_THEORY} per s', ref, tr)
    lo_rate = PLANCK_A2S[0][0] - 2.0 * PLANCK_A2S[0][1]
    edge = run_atom(tr, a2s=lo_rate)
    show(f'two-photon rate {lo_rate:.2f} per s, the lower edge', edge, tr)
    dz = edge['z_peak'] - ref['z_peak']
    f_edge = brentq(lambda F: run_atom(tr, F=F)['z_peak'] - ref['z_peak'] - dz, 1.0001, 2.0, xtol=1e-4)
    P(f"   the lower edge moves the visibility's peak by {dz:+.2f} in redshift; a trajectory faster by {f_edge:.3f} moves it as far")
    seen = SPAN / (1.0 + tr.zstar)
    t_star = tr.t(tr.zstar)
    f_seen = t_star / seen
    show(f'the trajectory up to z* compressed into {seen:.2f} yr, faster by {f_seen:,.0f}', run_atom(tr, F=f_seen), tr)

    P('')
    P('3. The spans of the recombination along the trajectory, on its clock')
    t99, t_late = tr.t(ref['z99']), tr.t(ref['half_lo'])
    P(f'   the surface at z* = {tr.zstar:.1f}: {t_star:,.0f} yr; today: {tr.t(0.0) / 1e9:.3f} Gyr')
    P(f"   hydrogen 99 percent ionized at z = {ref['z99']:.0f}, {t99:,.0f} yr; the visibility above half its peak from z = "
      f"{ref['half_hi']:.0f} to {ref['half_lo']:.0f}, {tr.t(ref['half_hi']):,.0f} to {t_late:,.0f} yr")
    P(f"   from hydrogen 99 percent ionized to the visibility's late half-peak: {t_late - t99:,.0f} yr")

    P('')
    P('4. The times along the trajectory')
    lz = brentq(lambda u: tr.t(math.expm1(u)) - SPAN, math.log(1.0e3), math.log(1.0e6), xtol=1e-10)
    z6 = math.expm1(lz)
    P(f'   6,000 years after its beginning: 1 + z = {1.0 + z6:,.0f}, where the light is at {cm.T0 * (1.0 + z6):,.0f} K')
    P(f'   at z = 30 and z = 20, where the first stars form in standard cosmology: {tr.t(30.0) / 1e6:.0f} and {tr.t(20.0) / 1e6:.0f} Myr')
    zb = 0.296
    seen_b = SPAN / (1.0 + zb)
    pc = [v * 1.0e3 * seen_b * 3.15576e7 / 3.0856775814913673e16 for v in (1000.0, 3000.0)]
    P(f'   the Bullet Cluster, z = {zb}: the trajectory reaches it {tr.t(zb) / 1e9:.2f} Gyr after its beginning; Earth sees it at an age of '
      f'{seen_b:,.0f} yr, in which galaxies at 1,000 to 3,000 km/s cross {pc[0]:.1f} to {pc[1]:.1f} pc')
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
