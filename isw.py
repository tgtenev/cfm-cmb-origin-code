"""The temperature-galaxy correlation if the field prescribed for matter not yet reached did not change (Section III.D).

What it computes. A ray reaching Earth rides a few thousand light-years behind the front, so the matter nearer Earth than
the ray, inside the sphere of the ray's radius chi, is not yet initialized when the ray passes, and its field at the ray
is a prescribed field. At multipole l and wavenumber k the potential at that radius is the sum of the parts of the
matter outside and inside the sphere,
    Phi_l(k, chi) = -(4 pi G rho a^2 delta / k) chi [ j_(l-1)(k chi) + j_(l+1)(k chi) ] / (2 l + 1),
the first term from the matter already initialized and the second from the matter not yet reached; their sum is the
whole potential, -(4 pi G rho a^2 delta) j_l(k chi) / k^2. The standard rate of change of the potential is
-a H (1 - f) Phi, with f the growth rate. If the prescribed field of the unreached matter did not change, only the first
term would change, at the standard rate. The script gives the cross-spectrum of the temperature's Integrated
Sachs-Wolfe signal with galaxies over the standard one for five samples of galaxies, without the Limber approximation,
weighted as the amplitude's estimator weights the multipoles 2 to 100, (2 l + 1) C_Tg^2 / (C_TT C_gg), and the distance
of four measured amplitudes from the mean of the five in their standard deviations: 0.89 +- 0.31, 1.00 +- 0.25,
1.38 +- 0.32 and 1.51 +- 0.30 (Giannantonio et al. 2012; Planck Collaboration 2016b; Stolzner et al. 2018).

The samples' redshift distributions are smooth forms: 2MASS photometric, z = 0.08 +- 0.04; WISE x SuperCOSMOS,
z = 0.2 +- 0.07; luminous red galaxies, z = 0.5 +- 0.1; radio sources, z exp[-(z/0.8)^1.3]; quasars, z = 1.5 +- 0.5.
The matter power is CAMB's linear power today at the paper's fit (band_power_fits.py: one species of 0.06 eV, the matter
share held at 0.304), and the growth and the distances are those of the matter era's shape at that matter share.

Inputs: none. Output: isw-output.txt.
Command, from the repository root (under a minute):  python isw.py
Needs numpy, scipy and CAMB (2.0.5 used).
"""
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import spherical_jn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camb  # noqa: E402
import common as cm  # noqa: E402

P = cm.Output(os.path.join(cm.HERE, 'isw-output.txt'))
# the paper's fit (band_power_fits-output.txt, part 2)
FIT = dict(h=0.68004, ombh2=0.02256, ns=0.97020, logA=3.05029, tau=0.06014)
MEASURED = ((0.89, 0.31), (1.00, 0.25), (1.38, 0.32), (1.51, 0.30))
SAMPLES = (('2MASS photometric, z = 0.08 +- 0.04', lambda z: np.exp(-0.5 * ((z - 0.08) / 0.04) ** 2)),
           ('WISE x SuperCOSMOS, z = 0.2 +- 0.07', lambda z: np.exp(-0.5 * ((z - 0.20) / 0.07) ** 2)),
           ('luminous red galaxies, z = 0.5 +- 0.1', lambda z: np.exp(-0.5 * ((z - 0.50) / 0.10) ** 2)),
           ('radio sources, broad, median near 1', lambda z: z ** 1.0 * np.exp(-(z / 0.8) ** 1.3)),
           ('quasars, z = 1.5 +- 0.5', lambda z: np.exp(-0.5 * ((z - 1.5) / 0.5) ** 2)))
ELLS = [2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 65, 80, 100]
C_KMS = 299792.458


def main():
    P('The temperature-galaxy correlation if the prescribed field of unreached matter did not change (isw.py)')
    h, om = FIT['h'], cm.OM_REF
    cp = cm.camb_shell(FIT, mnu=cm.MNU)
    cp.set_matter_power(redshifts=[0.0], kmax=2.0)
    cp.NonLinear = camb.model.NonLinear_none
    res = camb.get_results(cp)
    kh, _, pkh = res.get_matter_power_spectrum(minkh=2e-5, maxkh=0.3, npoints=420)
    k = kh * h
    p0 = pkh[0] / h ** 3
    ctt_all = res.get_cmb_power_spectra(CMB_unit='muK', lmax=200)['total'][:, 0]
    P(f"   the paper's fit: h {h}, ombh2 {FIT['ombh2']}, one species of {cm.MNU} eV, the matter share {om}")

    def grow(lna, y):
        z = math.exp(-lna) - 1.0
        omz = om * (1 + z) ** 3 / ((1.0 - om) + om * (1 + z) ** 3)
        return [y[1], -(2.0 - 1.5 * omz) * y[1] + 1.5 * omz * y[0]]

    gsol = solve_ivp(grow, [math.log(1e-3), 0.0], [1e-3, 1e-3], dense_output=True, rtol=1e-9, atol=1e-13)
    zf = np.linspace(0.0, 6.0, 6001)
    ef = np.sqrt((1.0 - om) + om * (1 + zf) ** 3)
    chif = np.concatenate([[0.0], np.cumsum(0.5 * (1 / ef[1:] + 1 / ef[:-1]) * np.diff(zf))]) * (C_KMS / (100.0 * h))
    chig = np.linspace(5.0, chif[-1], 6000)
    zg = np.interp(chig, chif, zf)
    yy = gsol.sol(-np.log1p(zg))
    dg = yy[0] / gsol.sol(0.0)[0]
    fg = yy[1] / yy[0]
    eg = np.interp(zg, zf, ef)
    w_t = eg * (1.0 - fg) * dg                               # the standard rate of change, per unit comoving distance
    dzdchi = eg / (C_KMS / (100.0 * h))
    wg = []
    for _, nz in SAMPLES:
        nn = nz(zg) * dzdchi
        wg.append(nn / np.trapezoid(nn, chig) * dg)
    res_a = np.zeros((len(SAMPLES), len(ELLS)))
    sn = np.zeros_like(res_a)
    worst = 0.0
    xq = np.outer(k, chig)
    lnk = np.log(k)
    for il, ell in enumerate(ELLS):
        jl, jm, jp = spherical_jn(ell, xq), spherical_jn(ell - 1, xq), spherical_jn(ell + 1, xq)
        t_std = np.trapezoid(w_t * jl, chig, axis=1) / k ** 2
        t_out = np.trapezoid(w_t * chig * jm, chig, axis=1) / ((2 * ell + 1) * k)
        t_in = np.trapezoid(w_t * chig * jp, chig, axis=1) / ((2 * ell + 1) * k)
        worst = max(worst, float(np.max(np.abs(t_out + t_in - t_std)) / np.max(np.abs(t_std))))
        ctt = ctt_all[ell] * 2 * math.pi / (ell * (ell + 1.0))
        for i in range(len(SAMPLES)):
            g = np.trapezoid(wg[i] * jl, chig, axis=1)
            c_std = np.trapezoid(k ** 3 * p0 * t_std * g, lnk)
            c_a = np.trapezoid(k ** 3 * p0 * t_out * g, lnk)
            c_gg = np.trapezoid(k ** 3 * p0 * g * g, lnk)
            res_a[i, il] = c_a / c_std
            sn[i, il] = (2 * ell + 1) * c_std ** 2 / (ctt * c_gg)
    P(f'   check: the two parts sum to the whole potential to {worst:.1e} of its largest value')
    P('   the cross-spectrum over the standard one, at l = 2, 5, 10, 20, 50 and 100, and weighted over 2 to 100:')
    lall = np.arange(2, 101)
    weighted = []
    for i, (lab, _) in enumerate(SAMPLES):
        ra = np.interp(lall, ELLS, res_a[i])
        ss = np.exp(np.interp(np.log(lall), np.log(ELLS), np.log(sn[i])))
        weighted.append(float(np.sum(ss * ra) / np.sum(ss)))
        P(f"   {lab:40s} {', '.join(f'{res_a[i, ELLS.index(l_)]:.2f}' for l_ in (2, 5, 10, 20, 50, 100))}   weighted {weighted[-1]:.2f}")
    mean = float(np.mean(weighted))
    P(f'   the five weighted values run from {min(weighted):.2f} to {max(weighted):.2f}, with a mean of {mean:.3f}')
    P('   the measured amplitudes above that mean: ' + ', '.join(f'{v:.2f} +- {e:.2f}: {(v - mean) / e:.2f} standard deviations' for v, e in MEASURED))
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
