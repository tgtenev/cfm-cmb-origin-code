"""The pieces that the fits to the band powers share: the data, the background, CAMB's parameters and the fit.

The background is the paper's (Sections II.A and IV.A). Space is a closed shell of radius R_c, at the reference
radius of 31.6 Hubble radii, so Omega_K = -1/31.6^2. Its matter era follows E^2 = (1 - Om) + Om (1+z)^3, with the
matter share Om held at 0.304, the value of the expansion history that the paper adopts. The created radiation bath
has T0 = 2.72548 K, the free-streaming radiation is at the standard ratio (N_eff = 3.044), with one species of
0.06 eV where a fit says so, and helium is 0.245 by mass. The free numbers are the Hubble constant, the baryons, the
amplitude and tilt of the primordial curvature perturbation, the optical depth and the calibration of the Planck maps.
The spectra are CAMB's lensed TT, TE and EE, compared with the 613 band powers of Plik lite (planck_plik_lite.py), with
the release's priors on the calibration (1 +- 0.0025) and on the optical depth (0.054 +- 0.007).

The thirteen acoustic distances of DESI DR2 enter in two ways: with the ruler h r_d free, as the distances measure
it, and with the ruler that CAMB computes for a fit.
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camb
import planck_plik_lite as plk

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
C_KMS = 299792.458
T0 = 2.72548
Y_HE = 0.245
R_C = 31.6
OMK_REF = -1.0 / R_C ** 2
OM_REF, OM_REF_ERR = 0.304, 0.008
TAU_PRIOR = (0.054, 0.007)
LMAX = 2600
MNU = 0.06
RHO_CRIT_100 = 1.878342e-26        # kg m^-3 for h = 1
M_P = 1.67262192369e-27
N_GAMMA = 2.0 * 1.2020569031595942 / math.pi ** 2 * (1.380649e-23 * T0 / (1.054571817e-34 * 2.99792458e8)) ** 3
DH_MEASURED = (2.527e-5, 0.030e-5)  # Cooke, Pettini and Steidel 2018
YP_MEASURED = (0.2453, 0.0034)      # Aver et al. 2021


class Output:
    """Lines printed and written to the script's output file as they come."""

    def __init__(self, path):
        self.path, self.lines, self.t0 = path, [], time.time()
        sys.stdout.reconfigure(encoding='utf-8')

    def __call__(self, s=''):
        self.lines.append(s)
        print(s, flush=True)
        with open(self.path, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n'.join(self.lines) + '\n')

    def elapsed(self):
        return time.time() - self.t0


# ---- the acoustic distances of DESI DR2 ----------------------------------------------------------------------------------
class Desi:
    """The thirteen distances, on the matter era's shape with the curvature omk (flat by default)."""

    def __init__(self, omk=0.0):
        d = os.path.join(DATA, 'desi')
        self.omk = omk
        self.z, self.val, self.kind = [], [], []
        with open(os.path.join(d, 'desi_dr2_mean.txt'), encoding='utf-8') as fh:
            for ln in fh:
                if ln.startswith('#') or not ln.strip():
                    continue
                a, b, c = ln.split()
                self.z.append(float(a))
                self.val.append(float(b))
                self.kind.append(c)
        self.val = np.array(self.val)
        self.icov = np.linalg.inv(np.loadtxt(os.path.join(d, 'desi_dr2_cov.txt')))
        self.chol = np.linalg.cholesky(self.icov)       # icov = chol chol^T, so chi^2 = |chol^T r|^2

    def shape(self, om):
        """The thirteen distances in units of R_H."""
        from scipy.integrate import quad
        ok = self.omk
        e = lambda x: math.sqrt((1.0 - om - ok) + om * (1.0 + x) ** 3 + ok * (1.0 + x) ** 2)
        out = []
        for zz, kd in zip(self.z, self.kind):
            dc = quad(lambda x: 1.0 / e(x), 0.0, zz)[0]
            dm = math.sin(math.sqrt(-ok) * dc) / math.sqrt(-ok) if ok < 0 else dc
            dh = 1.0 / e(zz)
            out.append(dm if kd.startswith('DM') else dh if kd.startswith('DH') else (zz * dm * dm * dh) ** (1.0 / 3.0))
        return np.array(out)

    def ruler(self, om):
        """The ruler that the distances measure with its length free: h r_d in Mpc, its error, and chi^2."""
        m = self.shape(om)
        q = float(m @ self.icov @ self.val) / float(m @ self.icov @ m)
        qe = 1.0 / math.sqrt(float(m @ self.icov @ m))
        r = self.val - q * m
        return C_KMS / 100.0 / q, C_KMS / 100.0 / q * qe / q, float(r @ self.icov @ r)

    def resid(self, om, hrd):
        """Whitened residuals with the ruler set to h r_d (Mpc)."""
        q = C_KMS / 100.0 / hrd
        return self.chol.T @ (self.val - q * self.shape(om))


# ---- theory ------------------------------------------------------------------------------------------------------------
def camb_standard(p):
    """The standard flat model with a cosmological constant, one neutrino of 0.06 eV and N_eff = 3.046."""
    cp = camb.CAMBparams()
    cp.set_cosmology(cosmomc_theta=p['theta'] / 100.0, ombh2=p['ombh2'], omch2=p['omch2'], mnu=0.06, nnu=3.046, tau=p['tau'])
    cp.InitPower.set_params(As=math.exp(p['logA']) * 1e-10, ns=p['ns'])
    cp.set_for_lmax(LMAX, lens_potential_accuracy=1)
    return cp


def camb_shell(p, omk=OMK_REF, mnu=0.0):
    """The paper's background: the closed shell, the matter share om (0.304 unless fitted), free-streaming species."""
    h = p['h']
    om = p.get('om', OM_REF)
    omnu = mnu / 93.14
    cp = camb.CAMBparams()
    cp.set_cosmology(H0=100.0 * h, ombh2=p['ombh2'], omch2=om * h * h - p['ombh2'] - omnu, omk=omk, mnu=mnu,
                     nnu=p.get('nnu', 3.044), tau=p['tau'], TCMB=T0, YHe=Y_HE)
    cp.InitPower.set_params(As=math.exp(p['logA']) * 1e-10, ns=p['ns'])
    cp.set_for_lmax(LMAX, lens_potential_accuracy=1)
    return cp


class Model:
    """A parameter set, the routine that builds CAMB's parameters, and the terms of chi^2 beside the band powers."""

    def __init__(self, name, names, start, steps, build, tau_prior=True, om_prior=False, desi=None):
        self.name, self.names, self.start, self.steps, self.build = name, names, dict(start), steps, build
        self.tau_prior, self.om_prior, self.desi = tau_prior, om_prior, desi
        self.ncalls = 0

    def run(self, p):
        res = camb.get_results(self.build(p))
        self.ncalls += 1
        cl = res.get_cmb_power_spectra(CMB_unit='muK', lmax=LMAX, raw_cl=True)['total']
        return res, cl

    def residuals(self, lk, wchol, p):
        res, cl = self.run(p)
        m = lk.bin(cl[:, 0], cl[:, 3], cl[:, 1], lmin_of_arrays=0)
        A = p['A']
        parts = [wchol.T @ (lk.X - m / A ** 2), np.array([(A - 1.0) / plk.APL_SIGMA])]
        if self.tau_prior:
            parts.append(np.array([(p['tau'] - TAU_PRIOR[0]) / TAU_PRIOR[1]]))
        if self.om_prior:
            parts.append(np.array([(p['om'] - OM_REF) / OM_REF_ERR]))
        if self.desi is not None:
            der = res.get_derived_params()
            parts.append(self.desi.resid(p.get('om', OM_REF), der['rdrag'] * p['h']))
        return np.concatenate(parts), res, m


def fit(model, lk, wchol, tol=0.01, maxit=14):
    """Levenberg-Marquardt on the whitened residuals, with central differences."""
    names = model.names + ['A']
    steps = dict(model.steps, A=1.0e-3)
    p = dict(model.start, A=1.0)
    r, res, m = model.residuals(lk, wchol, p)
    tot = float(r @ r)
    lam = 1e-3
    F = None
    for _ in range(maxit):
        J = np.zeros((r.size, len(names)))
        for i, n in enumerate(names):
            pp_, pm_ = dict(p), dict(p)
            pp_[n] += steps[n]
            pm_[n] -= steps[n]
            J[:, i] = (model.residuals(lk, wchol, pp_)[0] - model.residuals(lk, wchol, pm_)[0]) / (2.0 * steps[n])
        F = J.T @ J
        g = -J.T @ r
        improved, gain = False, 0.0
        for _ in range(10):
            dp = np.linalg.solve(F + lam * np.diag(np.diag(F)), g)
            pn = {n: p[n] + dp[i] for i, n in enumerate(names)}
            for k in p:
                pn.setdefault(k, p[k])
            pn['tau'] = min(max(pn['tau'], 0.01), 0.30)
            rn, resn, mn = model.residuals(lk, wchol, pn)
            totn = float(rn @ rn)
            if totn < tot:
                gain = tot - totn
                p, r, res, m, tot = pn, rn, resn, mn, totn
                lam = max(lam / 4.0, 1e-6)
                improved = True
                break
            lam *= 6.0
        if not improved or gain < tol:
            break
    cov = np.linalg.inv(F)
    model.cov, model.cov_names = cov, names
    err = {n: math.sqrt(cov[i, i]) for i, n in enumerate(names)}
    return p, err, tot, res, m


def baryons_per_photon(ombh2):
    return RHO_CRIT_100 * ombh2 / M_P / N_GAMMA


def report(P, label, model, lk, desi, p, err, tot, res, m):
    """Print a fit: the band powers by spectrum, the parameters, the derived numbers and the acoustic ruler."""
    c = lk.chi2(m, p['A'])
    parts = lk.chi2_parts(m, p['A'])
    pa = ((p['A'] - 1.0) / plk.APL_SIGMA) ** 2
    pt = ((p['tau'] - TAU_PRIOR[0]) / TAU_PRIOR[1]) ** 2 if model.tau_prior else 0.0
    der = res.get_derived_params()
    cp = res.Params
    h = cp.H0 / 100.0
    om = (cp.ombh2 + cp.omch2 + cp.omnuh2) / h ** 2
    P(f'   {label}')
    P(f"      chi^2 = {c:.2f} on 613 band powers (TT {parts['TT']:.1f}, TE {parts['TE']:.1f}, EE {parts['EE']:.1f}, each with its own block),"
      f' priors {pa:.2f} (calibration) + {pt:.2f} (optical depth), total of all terms {tot:.2f}')
    txt = ', '.join(f'{n} {p[n]:.5f} +- {err[n]:.5f}' for n in model.names + ['A'])
    P(f'      {txt}')
    hrd = der['rdrag'] * h
    hrd_m, hrd_e, c_free = desi.ruler(om)
    rd = desi.resid(om, hrd)
    c_comp = float(rd @ rd)
    P(f"      H0 = {cp.H0:.2f} km/s/Mpc, matter share {om:.4f}, 100 theta* = {der['thetastar']:.5f}, z* = {der['zstar']:.1f},"
      f" redshift of equal energy {der['zeq']:.0f}, baryons per photon {baryons_per_photon(cp.ombh2) * 1e10:.3f}e-10")
    P(f"      acoustic ruler: computed h r_d = {hrd:.2f} Mpc (r_d = {der['rdrag']:.2f} Mpc); the thirteen acoustic distances at this matter"
      f' share measure {hrd_m:.2f} +- {hrd_e:.2f} Mpc with the ruler free (chi^2 {c_free:.1f}); difference {hrd / hrd_m - 1:+.2%},'
      f' {(hrd - hrd_m) / hrd_e:+.1f} of its error; the distances with the computed ruler give chi^2 {c_comp:.1f}')
    return dict(c=c, tot=tot, p=dict(p), err=err, H0=cp.H0, om=om, hrd=hrd, ombh2=cp.ombh2, der=der, res=res, c_desi=c_comp,
                parts=parts)


def run(P, label, names, start, steps, build, lk, wchol, desi, joint=None, maxit=14, **kw):
    """Fit one model and report it, with the polarization band powers, dark sessile mass over baryons and the tilt."""
    model = Model(label, names, start, steps, build, desi=joint, **kw)
    p, err, tot, res, m = fit(model, lk, wchol, maxit=maxit)
    r = report(P, label, model, lk, desi, p, err, tot, res, m)
    cp = res.Params
    P(f"      the 398 polarization band powers: {r['parts']['TE'] + r['parts']['EE']:.1f}; dark sessile mass over baryons "
      f"{cp.omch2 / cp.ombh2:.3f}; tilt {p['ns'] - 1.0:+.4f} +- {err['ns']:.4f}; CAMB runs {model.ncalls}, time so far {P.elapsed():.0f} s")
    r['model'] = model
    return r
