"""Where the lensing of the microwave background comes from, and how it depends on the distance of its source (Section III.D).

What it computes, at the paper's fit (band_power_fits.py: one species of 0.06 eV, the matter share held at 0.304), on the
closed shell, with the Limber integral of the convergence,
    C_L = int_0^chi_s dchi W(chi)^2 / f_K(chi)^2 P((L + 1/2) / f_K(chi), z),
    W(chi) = (3/2) Om H0^2 (1 + z) f_K(chi) f_K(chi_s - chi) / f_K(chi_s),   f_K(chi) = R_c sin(chi / R_c),
and CAMB's nonlinear matter power (HMcode-2020):
  1. the shares of the power at L = 200 that come from beyond redshifts of 2.3 and 10;
  2. the power over L = 40 to 400 for sources nearer or farther than the surface at z*, as the factor by which an
     amplitude fitted to the measured lensing power would change, and the change of the field's amplitude, the square
     root of the power's; a source can lie no farther than Earth's horizon.

Inputs: none. Output: lensing_depth-output.txt.
Command, from the repository root (under a minute):  python lensing_depth.py
Needs numpy, scipy and CAMB (2.0.5 used).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camb  # noqa: E402
import common as cm  # noqa: E402

P = cm.Output(os.path.join(cm.HERE, 'lensing_depth-output.txt'))
# the paper's fit (band_power_fits-output.txt, part 2)
FIT = dict(h=0.68004, ombh2=0.02256, ns=0.97020, logA=3.05029, tau=0.06014)
C_KMS = 299792.458


def main():
    P('Where the lensing of the microwave background comes from (lensing_depth.py)')
    h = FIT['h']
    cp = cm.camb_shell(FIT, mnu=cm.MNU)
    cp.NonLinearModel.set_params(halofit_version='mead2020')
    cp.set_matter_power(redshifts=list(np.geomspace(1, 1201, 60)[::-1] - 1.0), kmax=50.0, nonlinear=True)
    res = camb.get_results(cp)
    pk = res.get_matter_power_interpolator(nonlinear=True, hubble_units=False, k_hunit=False, extrap_kmax=1e3)
    zs = float(res.get_derived_params()['zstar'])
    r_h = C_KMS / (100.0 * h)
    rc = cm.R_C * r_h
    chi_s = float(res.comoving_radial_distance(zs))
    fk = lambda x: rc * np.sin(x / rc)
    H0 = 100.0 * h / C_KMS                                       # 1/Mpc
    chi = np.linspace(1.0, chi_s + 0.6 * r_h, 6000)
    z = np.asarray(res.redshift_at_comoving_radial_distance(chi))
    zmax_pk = 1200.0

    def integrand(L, chi_src):
        sel = chi < chi_src
        c, zz = chi[sel], z[sel]
        w = 1.5 * cm.OM_REF * H0 ** 2 * (1 + zz) * fk(c) * fk(chi_src - c) / fk(chi_src)
        k = (L + 0.5) / fk(c)
        p = pk.P(np.minimum(zz, zmax_pk), k, grid=False)
        return c, zz, w ** 2 / fk(c) ** 2 * p

    eta0 = float(res.conformal_time(0.0))
    P(f'   the surface at z* = {zs:.1f}, {chi_s:.1f} Mpc away, {chi_s / r_h:.3f} Hubble radii; Earth\'s horizon {eta0 / r_h:.3f} Hubble radii')
    P('')
    P('1. The shares of the lensing power at L = 200 by redshift')
    c, zz, f = integrand(200.0, chi_s)
    tot = np.trapezoid(f, c)
    for zc in (1.0, 2.3, 5.0, 10.0):
        s = zz > zc
        P(f'   from beyond z = {zc:g}: {np.trapezoid(f[s], c[s]) / tot:.1%}')
    P('')
    P('2. The power over L = 40 to 400 for a source nearer or farther than the surface, and the fitted amplitude\'s change')
    def cl(L, chi_src):
        c_, _, f_ = integrand(L, chi_src)
        return np.trapezoid(f_, c_)

    ells = np.geomspace(40.0, 400.0, 25)
    base = np.array([cl(L, chi_s) for L in ells])
    for d in (+0.06, -0.10, -0.22, -0.47):
        cs = chi_s + d * r_h
        alt = np.array([cl(L, cs) for L in ells])
        ratio = float(np.mean(alt / base))
        P(f'   a source {abs(d):.2f} Hubble radii {"farther" if d > 0 else "nearer"}: power {ratio:.3f} of the surface\'s; a fitted '
          f'power amplitude changes by {1 / ratio - 1:+.1%}, the field\'s amplitude by {ratio ** -0.5 - 1:+.1%}')
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
