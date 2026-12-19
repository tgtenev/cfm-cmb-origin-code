"""The band powers' bounds on a scatter of the waves' phases and of the ruler across the sky (Sections II.B and IV.C, Figure 8).

What it computes, at the paper's fit (band_power_fits.py: one species of 0.06 eV, the matter share held at 0.304), on the
closed shell, against the 613 band powers of Plik lite with the release's priors:
  (a) every wave's phase scattered by one angle of deviation sigma, the same for every octave. A Gaussian scatter delta
      of a wave's phase x leaves <cos^2(x + delta)> = (1 + exp(-2 sigma^2) cos 2x) / 2, which is the power convolved in
      the multipole with a Gaussian of width sigma l_A / pi, where l_A = pi / theta* is the spacing of the peaks;
  (b) the ruler scattered from wave to wave by the fraction epsilon, a scatter x epsilon of the phase, which is the power
      convolved in the logarithm of the multipole with a Gaussian of width epsilon;
  (c) the scatter of (a) with the lensing power scaled by a factor A_L;
  (d) the scatter of (b) with the lensing power scaled by A_L.
The scatter is applied to the unlensed spectra of the fit, as ratios that each refit holds; each refit's unlensed spectra
then take those ratios and are lensed by CAMB's lensing of that refit, and the five free numbers of the fit and the
calibration are refitted. The bounds are where chi^2 rises by 3.84 above its least, the one-sided 95 percent level.
The lensing is computed here from the unlensed spectra to multipole 3,500, so the chi^2 at no scatter differs slightly
from that of band_power_fits.py, and every difference is taken within this machinery.

Inputs: data/plik_lite/ (data/README.md). Output: phase_bounds-output.txt.
Command, from the repository root (about ten minutes):  python phase_bounds.py
Needs numpy, scipy and CAMB (2.0.5 used).
"""
import math
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camb  # noqa: E402
from camb import correlations  # noqa: E402
import common as cm  # noqa: E402

P = cm.Output(os.path.join(cm.HERE, 'phase_bounds-output.txt'))
# the paper's fit (band_power_fits-output.txt, part 2), with the calibration A
FIT = dict(h=0.68004, ombh2=0.02256, ns=0.97020, logA=3.05029, tau=0.06014, A=1.00077)
NAMES = ['h', 'ombh2', 'ns', 'logA', 'tau', 'A']
STEP = dict(h=0.0008, ombh2=4e-5, ns=0.002, logA=0.006, tau=0.003, A=0.0005)
LMAX = 3500


def params(q):
    cp = cm.camb_shell(q, mnu=cm.MNU)
    cp.set_for_lmax(LMAX, lens_potential_accuracy=1)
    return cp


class Like:
    def __init__(self):
        self.lk = cm.plk.PlikLite()
        self.wchol = np.linalg.cholesky(self.lk.icov)

    def binned_from_unlensed(self, unl, pp):
        """unl: raw C_l (muK^2) of TT, EE, TE at l = 0..LMAX; pp: CAMB's [L(L+1)]^2 C_L^pp / 2 pi."""
        L = np.arange(LMAX + 1)
        fac = L * (L + 1.0) / (2 * math.pi)
        D = np.zeros((LMAX + 1, 4))
        D[:, 0], D[:, 1], D[:, 3] = unl[:, 0] * fac, unl[:, 1] * fac, unl[:, 2] * fac
        lens = correlations.lensed_cls(D, pp)
        n = lens.shape[0]
        f = np.zeros(n)
        f[2:] = 2 * math.pi / (np.arange(2, n) * (np.arange(2, n) + 1.0))
        cl = lens * f[:, None]
        return self.lk.bin(cl[:, 0], cl[:, 3], cl[:, 1], lmin_of_arrays=0)

    def resid(self, m, A, tau):
        return np.concatenate([self.wchol.T @ (self.lk.X - m / A ** 2), [(A - 1.0) / cm.plk.APL_SIGMA],
                               [(tau - cm.TAU_PRIOR[0]) / cm.TAU_PRIOR[1]]])


class Refit:
    """The five numbers and the calibration refitted with the scatter's ratios held; CAMB's runs are cached."""

    def __init__(self, like, rat, alens=1.0):
        self.like, self.rat, self.alens = like, rat, alens
        self.cache = {}

    def binned(self, q):
        key = tuple(round(q[n], 10) for n in NAMES[:5])
        if key not in self.cache:
            res = camb.get_results(params(q))
            unl = res.get_unlensed_scalar_cls(lmax=LMAX, CMB_unit='muK', raw_cl=True)
            pp = res.get_lens_potential_cls(lmax=LMAX)[:, 0] * self.alens
            rTT, rEE, dTE = self.rat
            c3 = np.stack([unl[:, 0] * rTT, unl[:, 1] * rEE, unl[:, 3] + dTE * np.sqrt(unl[:, 0] * unl[:, 1])], axis=1)
            self.cache[key] = self.like.binned_from_unlensed(c3, pp)
        return self.cache[key]

    def resid(self, q):
        return self.like.resid(self.binned(q), q['A'], q['tau'])

    def fit(self, start, maxit=12, tol=0.02):
        q = dict(start)
        r = self.resid(q)
        tot = float(r @ r)
        lam = 1e-3
        for _ in range(maxit):
            J = np.zeros((r.size, len(NAMES)))
            for i, n in enumerate(NAMES):
                qp = dict(q)
                qp[n] += STEP[n]
                J[:, i] = (self.resid(qp) - r) / STEP[n]
            F = J.T @ J
            g = -J.T @ r
            improved, gain = False, 0.0
            for _ in range(8):
                dp = np.linalg.solve(F + lam * np.diag(np.diag(F)), g)
                qn = {n: q[n] + dp[i] for i, n in enumerate(NAMES)}
                qn['tau'] = min(max(qn['tau'], 0.01), 0.2)
                rn = self.resid(qn)
                totn = float(rn @ rn)
                if totn < tot:
                    gain = tot - totn
                    q, r, tot = qn, rn, totn
                    lam = max(lam / 5.0, 1e-7)
                    improved = True
                    break
                lam *= 8.0
            if not improved or gain < tol:
                break
        return q, tot


def smear_ell(D, sig):
    """D_l convolved in the multipole with a Gaussian of deviation sig."""
    if sig <= 0:
        return D.copy()
    half = int(math.ceil(5 * sig))
    x = np.arange(-half, half + 1)
    ker = np.exp(-0.5 * (x / sig) ** 2)
    ker /= ker.sum()
    out = D.copy()
    out[2:] = np.convolve(np.pad(D[2:], half, mode='reflect'), ker, mode='valid')
    return out


def smear_lnell(D, sig):
    """D_l convolved in the logarithm of the multipole with a Gaussian of deviation sig."""
    if sig <= 0:
        return D.copy()
    x = np.log(np.arange(2, LMAX + 1))
    dx = sig / 8.0
    xg = np.arange(x[0] - 6 * sig, x[-1] + 6 * sig, dx)
    Ds = gaussian_filter1d(np.interp(xg, x, D[2:]), 8.0, mode='nearest')
    out = D.copy()
    out[2:] = np.interp(x, xg, Ds)
    return out


def main():
    P('The band powers\' bounds on a scatter of the waves\' phases and of the ruler (phase_bounds.py)')
    like = Like()
    res = camb.get_results(params(FIT))
    der = res.get_derived_params()
    theta = der['thetastar'] / 100.0
    l_a = math.pi / theta
    rstar = float(der['rstar'])
    unl = res.get_unlensed_scalar_cls(lmax=LMAX, CMB_unit='muK', raw_cl=True)
    c3 = np.stack([unl[:, 0], unl[:, 1], unl[:, 3]], axis=1)
    L = np.arange(LMAX + 1)
    D3 = c3 * (L * (L + 1.0) / (2 * math.pi))[:, None]
    unit = (np.ones(LMAX + 1), np.ones(LMAX + 1), np.zeros(LMAX + 1))
    qb, totb = Refit(like, unit).fit(FIT)
    P(f"   the paper's fit refitted in this machinery: chi^2 with priors {totb:.2f} (h {qb['h']:.5f}, baryons {qb['ombh2']:.5f}, tilt {qb['ns'] - 1:+.4f}); "
      f'the peaks\' spacing l_A = {l_a:.1f}; the sound horizon at the surface r* = {rstar:.2f} Mpc')

    def rat_of(S):
        rTT, rEE, dTE = np.ones(LMAX + 1), np.ones(LMAX + 1), np.zeros(LMAX + 1)
        rTT[2:] = S[0][2:] / D3[2:, 0]
        rEE[2:] = S[1][2:] / D3[2:, 1]
        dTE[2:] = (S[2][2:] - D3[2:, 2]) / np.sqrt(D3[2:, 0] * D3[2:, 1])
        return rTT, rEE, dTE

    def profile(smear, sigs, label):
        sg, dc = [0.0], [0.0]
        for s in sigs:
            q, tot = Refit(like, rat_of([smear(D3[:, i], s) for i in range(3)])).fit(qb)
            sg.append(s)
            dc.append(tot - totb)
            P(f"      {label(s)}: chi^2 {tot - totb:+7.2f} refitted (h {q['h']:.5f}, baryons {q['ombh2']:.5f}, tilt {q['ns'] - 1:+.4f})")
        spl = CubicSpline(np.array(sg), np.array(dc))
        fine = np.linspace(0.0, sg[-1], 4001)
        vals = spl(fine)
        i = int(np.argmin(vals))
        up = brentq(lambda x: float(spl(x)) - vals[i] - 3.84, fine[i], sg[-1])
        return fine[i], float(vals[i]), up

    P('')
    P('(a) every wave\'s phase scattered by one angle sigma (the power convolved in the multipole):')
    b, gain, up = profile(smear_ell, (2.0, 4.0, 6.0, 8.0, 10.0, 12.0),
                          lambda s: f'a width of {s:4.1f} in the multipole, sigma = {math.pi * s / l_a:.3f} rad')
    P(f'      least chi^2 at sigma = {math.pi * b / l_a:.4f} rad ({gain:+.2f} against none); chi^2 rises by 3.84 above its least at '
      f'sigma = {math.pi * up / l_a:.4f} rad, {up / (2 * l_a):.2%} of a cycle')
    P('')
    P('(b) the ruler scattered from wave to wave by the fraction epsilon (the power convolved in the logarithm of the multipole):')
    b, gain, up = profile(smear_lnell, (0.002, 0.004, 0.006, 0.008, 0.010, 0.013),
                          lambda s: f'epsilon = {s:.4f}, {s * rstar:.2f} Mpc of r*')
    P(f'      least chi^2 at epsilon = {b:.4f} ({gain:+.2f} against none); chi^2 rises by 3.84 above its least at epsilon = {up:.4f}, '
      f'{up * rstar:.2f} Mpc of {rstar:.1f} Mpc')
    P('')
    P('(c) the phase scatter with the lensing power scaled by A_L, refitted; chi^2 against no scatter at A_L = 1:')
    for alens in (1.0, 1.1, 1.2, 1.3):
        row = []
        for wdt in (0.0, 3.0, 6.0, 9.0):
            rat = rat_of([smear_ell(D3[:, i], wdt) for i in range(3)])
            row.append((Refit(like, rat, alens).fit(qb)[1] - totb, math.pi * wdt / l_a))
        P(f'      A_L = {alens:.1f}: ' + ', '.join(f'{d:+.2f} at sigma = {s:.3f} rad' for d, s in row))
    P('')
    P('(d) the ruler\'s scatter with the lensing power scaled by A_L, refitted; chi^2 against no scatter at A_L = 1:')
    for alens in (1.0, 1.1, 1.2, 1.3):
        row = []
        for eps in (0.0, 0.004, 0.008, 0.012):
            rat = rat_of([smear_lnell(D3[:, i], eps) for i in range(3)])
            row.append((Refit(like, rat, alens).fit(qb)[1] - totb, eps))
        P(f'      A_L = {alens:.1f}: ' + ', '.join(f'{d:+.2f} at epsilon = {e:.3f}' for d, e in row))
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
