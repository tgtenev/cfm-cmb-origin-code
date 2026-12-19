"""The checks of the requirement of a structured initial state on the radiation bath and on the light's paths (Section II.B).

What it computes, on the paper's expansion (matter share 0.304, closure radius 31.6 Hubble radii, the Hubble constant of
the paper's fit, band_power_fits.py) and the young timeline of 6,000 years:
  1. Sources that would make the bath after space forms: starlight emitted over 6,000 years as a share of the
     extragalactic light that about 10 Gyr would build, and a bath released in proportion to the expansion rate,
     T = T0 E(z)^(1/4), at the redshift of a carbon-monoxide absorber, against T0 (1 + z).
  2. The bath's geometry: the excitation of carbon monoxide's J = 1-0 line in a blackbody field of dilution W, and the
     share of an absorber's sky from which light laid only near the nucleation pole reaches it, found by tracing the
     absorber's past rays to where they meet the front; and the cluster's inverse-Compton signal of an isotropic bath,
     with its null near 217 GHz, against that of a beam along the line of sight.
  3. The stability of the pattern without an opaque gas: if Earth's past light cone ran back to the creation front, the
     sphere that it meets there would grow with Earth's present, and a scale-invariant pattern on it would keep a
     coherence x K1(x), x = l dt / t_E, between two epochs dt apart (flat-sky limit), checked against the exact
     integral of spherical Bessel functions.

Inputs: none. Output: requirement-output.txt.
Command, from the repository root (under a minute):  python requirement.py
Needs numpy and scipy.
"""
import math
import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import k1, spherical_jn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402

P = cm.Output(os.path.join(cm.HERE, 'requirement-output.txt'))
H_FIT = 0.68004                      # the paper's fit (band_power_fits-output.txt, part 2)
SPAN = 6000.0                        # yr, the young timeline
XI = (3.9e-14, 1.0e-9)               # the front's fractional lead over light: the lead's example and its upper bound
K_B = 1.380649e-23
H_PL = 6.62607015e-34
NU_CO = 115.2712018e9                # Hz, carbon monoxide J = 1-0
MEC2_EV = 0.51099895e6
RH_LY = 299792.458 / (100.0 * H_FIT) * 3.26156e6
RC_LY = cm.R_C * RH_LY
D_ETA = SPAN / RC_LY                 # the seen age of every depth, in radians of the hypersphere
ABSORBERS = ((1.7293, 7.5), (2.6896, 10.5))   # z and the measured excitation temperature, K (Noterdaeme et al. 2011)


def e_of(z):
    return math.sqrt((1.0 - cm.OM_REF) + cm.OM_REF * (1.0 + z) ** 3)


def chi(z):
    """Comoving distance in Hubble radii."""
    return quad(lambda x: math.exp(x) / e_of(math.expm1(x)), 0.0, math.log1p(z), limit=400)[0]


def t_ex(t_rad, w_dil, nu):
    """The excitation temperature of a two-level system in a blackbody field of dilution w_dil, radiative limit."""
    nbar = w_dil / math.expm1(H_PL * nu / (K_B * t_rad))
    return (H_PL * nu / K_B) / math.log1p(1.0 / nbar)


def ray_age(th_a, mu, lam, xi):
    """The fabric's age (radians) along a past ray from an absorber at colatitude th_a (Earth at 0, the nucleation pole
    at pi), leaving in the direction mu (cosine to the outward direction), at the arc length lam; and the colatitude."""
    p0 = math.cos(lam) * math.cos(th_a) - math.sin(lam) * math.sin(th_a) * mu
    p1 = math.cos(lam) * math.sin(th_a) + math.sin(lam) * math.cos(th_a) * mu
    p2 = math.sin(lam) * math.sqrt(max(0.0, 1.0 - mu * mu))
    th = math.atan2(math.hypot(p1, p2), p0)
    return D_ETA - lam + (th - th_a) / (1.0 + xi), th


def front_meeting(th_a, mu, xi):
    """The colatitude at which the past ray first meets the front, where the fabric's age reaches zero."""
    f = lambda lam: ray_age(th_a, mu, lam, xi)[0]
    grid = sorted([D_ETA * 0.01 * k for k in range(1, 400)] + [(math.pi - th_a) * k / 4000.0 for k in range(1, 4401)])
    prev = 1e-30
    for lam in grid:
        if f(lam) <= 0.0:
            return ray_age(th_a, mu, brentq(f, prev, lam, xtol=1e-22, rtol=1e-15, maxiter=400), xi)[1]
        prev = lam
    return math.nan


def pole_cone(th_a, within, xi):
    """The half-angle around the pole's direction within which the absorber's past rays meet the front no farther
    than `within` (radians) from the nucleation pole, and the share of the absorber's sky it covers."""
    lo, hi = 1e-8, 0.3
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if math.pi - front_meeting(th_a, math.cos(mid), xi) < within:
            lo = mid
        else:
            hi = mid
    return lo, (1.0 - math.cos(lo)) / 2.0


def main():
    P('The checks of the requirement on the radiation bath and on the light\'s paths (requirement.py)')
    P(f'   the expansion: matter share {cm.OM_REF}, closure radius {cm.R_C} Hubble radii, Hubble radius {RH_LY / 1e9:.3f} Gly; t_E = {SPAN:,.0f} yr')
    P('')
    P('1. Sources that would make the bath after space forms')
    P(f'   starlight emitted over {SPAN:,.0f} yr against the extragalactic light of about 10 Gyr: {SPAN / 1.0e10:.0e} of it')
    for z, meas in ABSORBERS:
        P(f'   a bath released in proportion to the expansion rate, T0 E(z)^(1/4), at z = {z}: {cm.T0 * e_of(z) ** 0.25:.2f} K, against '
          f'T0 (1 + z) = {cm.T0 * (1 + z):.2f} K and the measured {meas} K')
    P('')
    P('2. The bath\'s geometry')
    for z, meas in ABSORBERS:
        tz = cm.T0 * (1 + z)
        P(f'   carbon monoxide at z = {z} in a field at T0 (1 + z) = {tz:.3f} K: ' + ', '.join(f'W = {wd:g}: {t_ex(tz, wd, NU_CO):.3f} K'
                                                                                         for wd in (1.0, 1e-2, 1e-4, 1e-6)))
    P('   light laid only within a tenth of the pole\'s path of the nucleation pole reaches an absorber along past rays near the')
    P('   pole\'s direction:')
    for z, meas in ABSORBERS:
        th_a = chi(z) / cm.R_C
        for xi in XI:
            a_c, share = pole_cone(th_a, 0.1 * math.pi, xi)
            P(f'      z = {z}, a lead of {xi:.1e}: half-angle {a_c:.2e} rad, {share:.2g} of the absorber\'s sky; carbon monoxide at '
              f'{t_ex(cm.T0 * (1 + z), share, NU_CO):.3f} K against the measured {meas} K')
    kte, yy = 8.0, 1e-4
    tau_e = yy * MEC2_EV / (kte * 1e3)
    P(f'   a rich cluster, kT_e = {kte} keV, y = {yy:g}: the change of the bath\'s temperature for an isotropic bath, and for a beam along the')
    P('   line of sight:')
    for ghz in (30.0, 150.0, 217.0, 353.0):
        x = H_PL * ghz * 1e9 / (K_B * cm.T0)
        iso = yy * (x / math.tanh(x / 2) - 4.0) * cm.T0 * 1e3
        pencil = -tau_e * math.expm1(x) / (x * math.exp(x)) * cm.T0 * 1e3
        P(f'      {ghz:5.0f} GHz: {iso:+8.3f} mK against {pencil:+8.3f} mK')
    P('')
    P('3. A pattern on the creation front, seen without an opaque gas')
    for dt in (1.0, 5.0):
        P(f'   coherence over {dt:g} yr: ' + ', '.join(f'l = {el}: {el * dt / SPAN * k1(el * dt / SPAN):.3f}' for el in (100, 300, 500, 700, 1100, 2000)))
    for el, eps in ((50, 0.02), (100, 0.01)):
        kk = np.linspace(max(1e-3, el - 6.0 * el ** (1 / 3)), 60.0 * el, 400001)
        num = np.trapezoid(spherical_jn(el, kk) * spherical_jn(el, kk * (1 + eps)) / kk, kk)
        den = np.trapezoid(spherical_jn(el, kk) ** 2 / kk, kk)
        P(f'   check at l = {el}, a growth of {eps}: the exact integral {num / den:.4f}, the flat-sky form {el * eps * k1(el * eps):.4f}')
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
