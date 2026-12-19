"""The last-scattering surface, the ruler and the geometry of the seen sky (Sections II.B, III.B, III.C, III.E, IV.B and IV.C).

What it computes, at the paper's fit (band_power_fits.py: one species of 0.06 eV, the matter share held at 0.304), with
CAMB on the closed shell:
  1. The surface: the redshift where the optical depth reaches one, its distance, the light's temperature and the
     ionized share of hydrogen there against the share in Saha equilibrium, the median and the central 68 percent of
     the redshifts of last scattering and the surface's comoving thickness, the seen age of 6,000 years over 1 + z*,
     the time between a photon's scatterings and the recombination time there, and the distances from which the light
     that a scattering element sends to Earth set out.
  2. Gas laid in Saha equilibrium at the light's temperature: where its optical depth reaches one and its median of
     last scattering, and the sound horizon to each against the length that the measured acoustic angle subtends there.
  3. The ruler of Eq. (4) by quadrature, with the gas's inertia and without it, against CAMB; its proper length at the
     surface; the distance that sound covers in the seen age and in 10,000 years; the quadrupole that free streaming
     builds in the seen age from a flow of 1e-4 c on the ruler's scale.
  4. The peaks of the lensed temperature and polarization power.
  5. The acoustic angle with no free-streaming radiation, and the temperature at which a background of gravitational
     waves would hold the energy of three species at the standard ratio.
  6. The arrival delay of Eq. (2) for photons laid at the surface's distance and aimed at Earth, and the drift of the
     pattern at multipole 1,100 as Earth's present advances.
  7. The share of the hypersphere beyond Earth's horizon at closure radii of 31.6 and 23 Hubble radii, and the half
     circumferences.
  8. A pattern at rest in the fluid's depth: the factor by which the front's sweep squeezes it along the line of sight
     at the redshifts of the galaxies' clustering, and the power that a scale-free seed then shows along the line of
     sight over the power across it.

Inputs: none. Output: surface-output.txt.
Command, from the repository root (under a minute):  python surface.py
Needs numpy, scipy and CAMB (2.0.5 used).
"""
import math
import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camb  # noqa: E402
import common as cm  # noqa: E402

P = cm.Output(os.path.join(cm.HERE, 'surface-output.txt'))
# the paper's fit (band_power_fits-output.txt, part 2)
FIT = dict(h=0.68004, ombh2=0.02256, ns=0.97020, logA=3.05029, tau=0.06014)
THETA_MEASURED = 1.04110e-2          # Planck 2018's acoustic angle (Planck Collaboration 2020)
SPAN = 6000.0                        # yr, the young timeline; a place at redshift z is seen at an age of SPAN / (1 + z)
XI = (3.9e-14, 1.0e-9)               # the front's fractional lead over light: the lead's example and its upper bound
C_KMS = 299792.458
C_M = 2.99792458e8
YR = 3.15576e7
LY_PER_MPC = 3.26156e6
K_B = 1.380649e-23
H_PL = 6.62607015e-34
M_E = 9.1093837015e-31
M_P = 1.67262192369e-27
G_N = 6.67430e-11
SIGMA_T = 6.6524587321e-29
B_H = 13.598434 * 1.602176634e-19
MPC_M = 3.0856775814913673e22
RHO_C100 = 3.0 * (1.0e5 / MPC_M) ** 2 / (8.0 * math.pi * G_N)
OMEGA_GAMMA = 2.4728e-5 * (cm.T0 / 2.7255) ** 4


def n_h(z):
    """Hydrogen nuclei per m^3 at redshift z."""
    return (1.0 - cm.Y_HE) * FIT['ombh2'] * RHO_C100 / M_P * (1.0 + z) ** 3


def saha_xe(z):
    """The ionized share of hydrogen in Saha equilibrium at the light's temperature, helium neutral."""
    T = cm.T0 * (1.0 + z)
    s = (2.0 * math.pi * M_E * K_B * T / H_PL ** 2) ** 1.5 * math.exp(-B_H / (K_B * T)) / n_h(z)
    return 0.5 * (-s + math.sqrt(s * s + 4.0 * s))


def crests(d, lo=60, hi=2100, half=40):
    return [el for el in range(lo, hi) if d[el] == d[el - half:el + half + 1].max()]


def main():
    P('The last-scattering surface, the ruler and the geometry of the seen sky (surface.py)')
    h = FIT['h']
    res = camb.get_results(cm.camb_shell(FIT, mnu=cm.MNU))
    der = res.get_derived_params()
    zs = float(der['zstar'])
    r_h = C_KMS / (100.0 * h)                                    # the Hubble radius, Mpc
    zz = np.linspace(0.0, 3000.0, 60001)
    hz = CubicSpline(zz, np.asarray(res.hubble_parameter(zz)))   # km/s/Mpc
    P(f"   the paper's fit on the closed shell: h {h}, ombh2 {FIT['ombh2']}, one species of {cm.MNU} eV, the matter share {cm.OM_REF}; "
      f'Hubble radius {r_h:.1f} Mpc')

    # ---- 1. the surface
    P('')
    P('1. The surface')
    d_s = float(res.comoving_radial_distance(zs))
    xe_camb = float(res.get_background_redshift_evolution([zs], ['x_e'], format='array')[0, 0])
    P(f'   the optical depth reaches one at z* = {zs:.1f}, {d_s:.1f} Mpc or {d_s / r_h:.3f} Hubble radii away, where the light is at '
      f'{cm.T0 * (1 + zs):,.0f} K and the ionized share is {xe_camb:.3f}, against {saha_xe(zs):.4f} in Saha equilibrium')
    zv = np.linspace(700.0, 1800.0, 2201)                         # the visibility over recombination, normalized on this range
    ev = res.get_background_redshift_evolution(zv, ['visibility'], format='array')[:, 0]
    eta = np.asarray(res.conformal_time(zv))
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (ev[1:] + ev[:-1]) * np.abs(np.diff(eta)))])
    cum /= cum[-1]
    z16, z50, z84 = (float(np.interp(q, cum, zv)) for q in (0.16, 0.5, 0.84))
    thick = float(np.interp(z16, zv, eta) - np.interp(z84, zv, eta))
    P(f'   half of the light last scattered beyond z = {z50:.1f}, the central 68 percent between z = {z16:.1f} and {z84:.1f}, '
      f'a comoving thickness of {thick:.1f} Mpc')
    seen = SPAN / (1.0 + zs)
    ne = xe_camb * n_h(zs)
    t_sc = 1.0 / (ne * SIGMA_T * C_M) / YR
    alpha_b = 2.6e-19 * (cm.T0 * (1 + zs) / 1.0e4) ** -0.7      # m^3/s, the case-B coefficient
    P(f'   the seen age at the surface {seen:.2f} yr; a photon there scatters once every {t_sc:.3g} yr; the recombination time '
      f'1 / (alpha_B n_e) is {1.0 / (alpha_b * ne) / YR:,.0f} yr')
    frac = (1.0 - (seen / 100.0 - 1.0)) / 2.0
    P(f'   light reaching a scattering element at its seen age from an angle theta to the Earthward line set out c tau / (1 + cos theta) '
      f'away: {seen / 2:.2f} ly toward Earth, {seen:.2f} ly across, under 100 ly over {frac:.1%} of the element\'s sky')

    # ---- 2. gas in Saha equilibrium
    P('')
    P('2. Gas laid in Saha equilibrium at the light\'s temperature, on the same expansion')
    zg = np.linspace(200.0, 3000.0, 14001)
    dtau = np.array([saha_xe(z) * n_h(z) * SIGMA_T * C_M / (hz(z) * 1.0e3 / MPC_M * (1.0 + z)) for z in zg])
    tau = np.concatenate([[0.0], np.cumsum(0.5 * (dtau[1:] + dtau[:-1]) * np.diff(zg))])
    g = dtau * np.exp(-tau)
    cg = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(zg))])
    cg /= cg[-1]
    z_t1 = float(np.interp(1.0, tau, zg))
    z_med = float(np.interp(0.5, cg, zg))

    def sound(z_lo, loaded=True):
        """Eq. (4) from z_lo upward, Mpc, on CAMB's expansion; beyond z = 3000 radiation and matter alone."""
        def f(u):
            z = math.expm1(u)
            R = 0.75 * FIT['ombh2'] / OMEGA_GAMMA / (1.0 + z) if loaded else 0.0
            if z <= 3000.0:
                H = float(hz(z))
            else:
                H = float(hz(3000.0)) * math.sqrt((cm.OM_REF * h * h * (1 + z) ** 3 + OMEGA_GAMMA * (1 + 0.22711 * 3.044) * (1 + z) ** 4)
                                                  / (cm.OM_REF * h * h * 3001.0 ** 3 + OMEGA_GAMMA * (1 + 0.22711 * 3.044) * 3001.0 ** 4))
            return C_KMS / math.sqrt(3.0 * (1.0 + R)) * (1.0 + z) / H
        return quad(f, math.log1p(z_lo), 40.0, epsabs=0, epsrel=1e-10, limit=400)[0]

    for lab, z in (('optical depth one', z_t1), ('median of last scattering', z_med)):
        dm = float(res.angular_diameter_distance(z)) * (1.0 + z)
        rs = sound(z)
        P(f'   {lab} at z = {z:.1f}: sound horizon {rs:.2f} Mpc against the measured angle times the distance, {THETA_MEASURED * dm:.2f} Mpc '
          f'({rs / (THETA_MEASURED * dm) - 1:+.1%})')

    # ---- 3. the ruler and the sound
    P('')
    P('3. The ruler of Eq. (4) and the sound at the surface')
    zd = float(der['zdrag'])
    rd_q, rd_light = sound(zd), sound(zd, loaded=False)
    P(f"   the drag epoch at z = {zd:.1f}; CAMB's ruler r_d = {der['rdrag']:.2f} Mpc and r* = {der['rstar']:.2f} Mpc at z*")
    P(f'   Eq. (4) by quadrature: {rd_q:.2f} Mpc with the gas\'s inertia, {rd_light:.2f} Mpc for light alone ({rd_q / rd_light - 1:+.1%})')
    lam = der['rdrag'] / (1.0 + zs) * LY_PER_MPC
    R_s = 0.75 * FIT['ombh2'] / OMEGA_GAMMA / (1.0 + zs)
    cs = 1.0 / math.sqrt(3.0 * (1.0 + R_s))
    P(f'   the ruler\'s proper length at the surface: {lam:,.0f} ly; the sound speed there {cs:.4f} c (R = {R_s:.3f})')
    P(f'   sound covers {cs * seen / lam:.1e} of it in the seen age and {cs * 1.0e4 / lam:.1%} in 10,000 years')
    kct = 2.0 * math.pi * seen / lam
    P(f'   free streaming in the seen age: k c t = {kct:.2e} on the ruler\'s scale, so a flow of 1e-4 c builds a quadrupole of order {kct * 1e-4:.0e}')

    # ---- 4. the peaks
    P('')
    P('4. The peaks of the lensed power')
    tot = res.get_cmb_power_spectra(CMB_unit='muK', lmax=cm.LMAX)['total']
    P('   temperature: ' + ', '.join(str(el) for el in crests(tot[:, 0])))
    P('   E-mode polarization: ' + ', '.join(str(el) for el in crests(tot[:, 1])))

    # ---- 5. free-streaming radiation
    P('')
    P('5. Free-streaming radiation')
    q = dict(FIT, nnu=0.02)
    th0 = camb.get_background(cm.camb_shell(q, mnu=0.0)).get_derived_params()['thetastar'] / 100.0
    P(f"   with none, the acoustic angle is 100 theta* = {100 * th0:.5f}, {th0 / THETA_MEASURED - 1:+.1%} against the measured "
      f"{100 * THETA_MEASURED:.5f}; with three species at the standard ratio, {der['thetastar']:.5f}")
    share = 3.044 * 7.0 / 8.0 * (4.0 / 11.0) ** (4.0 / 3.0)
    P(f'   three species at the standard ratio hold {share:.4f} of the photons\' energy, which a background of gravitational waves holds '
      f'at {share ** 0.25:.3f} of the photons\' temperature')

    # ---- 6. arrival delays and the drift
    P('')
    P('6. Light laid at the surface\'s distance and aimed at Earth, and the drift of the pattern')
    d_ly = d_s * LY_PER_MPC
    for xi in XI:
        t = xi * d_ly
        P(f'   a lead of xi = {xi:.1e}: arrival {t * 365.25:.2f} d, {t:.3g} yr after closure (Eq. 2)')
    P(f'   arrival within one day for a lead below {1.0 / 365.25 / d_ly:.1e}')
    for dt in (50.0, SPAN):
        P(f'   over {dt:,.0f} yr the surface recedes {dt:,.0f} ly of comoving distance, so the pattern at multipole 1,100 moves by '
          f'{1100.0 * dt / d_ly:.2g}')

    # ---- 7. the share beyond the horizon
    P('')
    P('7. The share of the hypersphere beyond Earth\'s horizon')
    eta0 = float(res.conformal_time(0.0))
    P(f'   Earth\'s horizon, c times the conformal time today: {eta0:.1f} Mpc, {eta0 / r_h:.3f} Hubble radii')
    for rc in (31.6, 23.1):
        x = eta0 / r_h / rc
        inside = (x - math.sin(x) * math.cos(x)) / math.pi
        P(f'   closure radius {rc} Hubble radii: half circumference {math.pi * rc:.1f} Hubble radii; the shell beyond the horizon '
          f'{1 - inside:.4%} of the hypersphere')

    # ---- 8. a pattern in the fluid's depth
    P('')
    P('8. A pattern at rest in the fluid\'s depth, swept by the front')
    e = lambda z: float(hz(z)) / (100.0 * h)
    zmin = brentq(lambda z: (e(z + 1e-4) / (1 + z + 1e-4) - e(z - 1e-4) / (1 + z - 1e-4)), 0.1, 2.0)
    for lab, z in (('z = 0.38', 0.38), ('z = 0.61', 0.61), (f'z = {zmin:.2f}, the least', zmin)):
        s = cm.R_C * e(z) / (1.0 + z)
        P(f'   {lab}: the shell crosses the fluid at s = {s:.1f} c; a pattern in the depth is squeezed {math.sqrt(1 + s * s):.1f} times '
          f'along the line of sight, and a scale-free seed shows {(1 + s * s) ** 1.5:.2e} times the power along it that it shows across it')
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
