"""The fits of the growing-mode reference solution to the 613 band powers of Planck 2018 (Sections IV.A to IV.C).

What it computes, in five parts:
  1. Known answers: Plik lite at the release's reference spectrum (chi^2 = 582.6696), and the refit of the standard
     flat model with six parameters in the same machinery.
  2. The fits on the closed shell of 31.6 Hubble radii, with every free-streaming species massless and with one species
     of 0.06 eV: the matter share held at 0.304; the matter share free; the band powers with the thirteen acoustic
     distances of DESI DR2, the ruler computed; and the amount of free-streaming radiation free. For each, the acoustic
     ruler that the fit computes against the one that the thirteen distances measure, and dark sessile mass over baryons.
  3. The light elements at the baryons of the paper's fit, from the three tables of nuclear rates that CAMB bundles,
     against the measured helium (Aver et al. 2021) and deuterium (Cooke, Pettini and Steidel 2018).
  4. The last-scattering surface and the times of the paper's fit.
  5. The multipoles below 30, which Plik lite leaves out, against Planck's published spectra and the standard model's
     best fit, by two statistics: the full-sky form for a spectrum limited by cosmic variance, with f_sky = 0.86, and a
     sum of squared differences over the published errors.

The paper's fit is the one with one species of 0.06 eV and the matter share held at 0.304.
Inputs: data/plik_lite/, data/desi/, data/planck_spectra/ (data/README.md). Output: band_power_fits-output.txt.
Command, from the repository root (about two minutes):  python band_power_fits.py
Needs numpy, scipy and CAMB (2.0.5 used).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camb
import common as cm

OUT = cm.Output(os.path.join(cm.HERE, 'band_power_fits-output.txt'))
P = OUT
LMAX_LOW = 29
F_SKY = 0.86
SPECTRA = os.path.join(cm.DATA, 'planck_spectra')


def read_low(name, cols=(1, 2, 3)):
    a = np.loadtxt(os.path.join(SPECTRA, name))
    return {int(r[0]): tuple(r[c] for c in cols) for r in a if r[0] <= LMAX_LOW}


def wishart_tt(model, tt):
    return sum((2 * ell + 1) * F_SKY * (tt[ell][0] / model[ell][0] + math.log(model[ell][0] / tt[ell][0]) - 1.0)
               for ell in range(2, LMAX_LOW + 1))


def chi2_low(model, data, col):
    tot = 0.0
    for ell in range(2, LMAX_LOW + 1):
        d, lo, hi = data[ell]
        m = model[ell][col]
        err = lo if m < d else hi
        tot += ((m - d) / err) ** 2
    return tot


def main():
    P('The fits of the growing-mode reference solution to the band powers of Planck 2018 (band_power_fits.py)')
    lk = cm.plk.PlikLite()
    wchol = np.linalg.cholesky(lk.icov)
    desi = cm.Desi()
    start = dict(h=0.681, ombh2=0.0224, ns=0.965, logA=3.045, tau=0.055)
    steps = dict(h=4.0e-4, ombh2=1.0e-4, ns=3.0e-3, logA=1.0e-2, tau=5.0e-3, om=1.5e-3, nnu=0.05)
    five = ['h', 'ombh2', 'ns', 'logA', 'tau']
    six = five + ['om']
    massive = lambda p: cm.camb_shell(p, mnu=cm.MNU)

    P('')
    P('1. Known answers')
    d = np.loadtxt(os.path.join(cm.plk.DATA, 'Dl_planck2015fit.dat'))
    ell = d[:, 0]
    fac = ell * (ell + 1) / (2 * math.pi)
    c2 = lk.chi2(lk.bin(d[:, 1] / fac, d[:, 2] / fac, d[:, 3] / fac, lmin_of_arrays=int(ell[0])), 1.0)
    P(f"   Plik lite at the release's reference spectrum: chi^2 = {c2:.4f} against the release's 582.6696")
    std = cm.Model('standard', ['ombh2', 'omch2', 'theta', 'ns', 'logA', 'tau'],
                   dict(ombh2=0.02237, omch2=0.1200, theta=1.04092, ns=0.9649, logA=3.044, tau=0.0544),
                   dict(ombh2=1.0e-4, omch2=1.0e-3, theta=2.0e-4, ns=3.0e-3, logA=1.0e-2, tau=5.0e-3), cm.camb_standard)
    r_std = cm.report(P, 'the standard flat model with six parameters, one neutrino of 0.06 eV, N_eff = 3.046', std, lk, desi,
                      *cm.fit(std, lk, wchol))
    P(f"      the 398 polarization band powers: {r_std['parts']['TE'] + r_std['parts']['EE']:.1f}; CAMB runs {std.ncalls}, time so far {P.elapsed():.0f} s")
    std_c = r_std['c']

    P('')
    P('2. The fits on the closed shell of 31.6 Hubble radii')
    P('   every free-streaming species massless:')
    a = cm.run(P, 'massless, the matter share held at 0.304', five, start, steps, cm.camb_shell, lk, wchol, desi)
    b = cm.run(P, 'massless, the matter share free', six, dict(start, om=0.310), steps, cm.camb_shell, lk, wchol, desi)
    P('   one free-streaming species of 0.06 eV:')
    f = cm.run(P, 'the paper\'s fit: one species of 0.06 eV, the matter share held at 0.304', five, start, steps, massive, lk, wchol, desi)
    h = cm.run(P, 'one species of 0.06 eV, the matter share free', six, dict(start, om=0.312), steps, massive, lk, wchol, desi)
    j = cm.run(P, 'one species of 0.06 eV, the band powers fitted with the thirteen acoustic distances, the ruler computed',
               six, dict(start, om=0.306), steps, massive, lk, wchol, desi, joint=desi)
    g = cm.run(P, 'as the paper\'s fit, with the amount of free-streaming radiation free', five + ['nnu'], dict(start, nnu=3.044), steps,
               massive, lk, wchol, desi)
    k_nu = 7.0 / 8.0 * (4.0 / 11.0) ** (4.0 / 3.0)
    P(f"      free-streaming radiation at {g['p']['nnu'] * k_nu:.3f} +- {g['err']['nnu'] * k_nu:.3f} of the photons' energy "
      f"(N_eff = {g['p']['nnu']:.2f} +- {g['err']['nnu']:.2f}), against the 0.691 of three species at the standard ratio")
    P('   differences on the 613 band powers')
    P(f"      the paper's fit less the standard model's {std_c:.2f}: {f['c'] - std_c:+.2f}, with one free parameter fewer")
    P(f"      the matter share free less the standard model: {h['c'] - std_c:+.2f}, at equal numbers of free parameters")
    P(f"      the species' mass at the held matter share: {f['c'] - a['c']:+.2f}; with the matter share free: {h['c'] - b['c']:+.2f}")
    P(f"      holding the matter share at 0.304 with the massive species: {f['c'] - h['c']:+.2f}")
    for key, r in (('matter share free', h), ('with the acoustic distances', j)):
        om, e = r['p']['om'], r['err']['om']
        P(f"      {key}: matter share {om:.4f} +- {e:.4f}, {(om - cm.OM_REF) / math.hypot(e, cm.OM_REF_ERR):+.1f} standard deviations from "
          f"the {cm.OM_REF} +- {cm.OM_REF_ERR} of the adopted expansion history")
    P(f"      with the acoustic distances: they cost {j['c_desi']:.1f} on 13 points with the computed ruler; the band powers rise by "
      f"{j['c'] - h['c']:+.2f} from the fit with the matter share free")
    P(f"      the paper's fit: Hubble constant {f['H0']:.2f} +- {100 * f['err']['h']:.2f} km/s/Mpc, baryons {f['p']['ombh2']:.5f} +- "
      f"{f['err']['ombh2']:.5f}, amplitude per logarithmic interval {math.sqrt(math.exp(f['p']['logA']) * 1e-10):.3e}, optical depth "
      f"{f['p']['tau']:.3f}")
    onu = cm.MNU / 93.14
    for key, r in (("the paper's fit", f), ('the matter share free', h)):
        mod = r['model']
        names = mod.cov_names
        hh_, ob_ = r['p']['h'], r['p']['ombh2']
        om_ = r['p'].get('om', cm.OM_REF)
        ratio = (om_ * hh_ ** 2 - ob_ - onu) / ob_
        grad = {'h': 2 * om_ * hh_ / ob_, 'ombh2': -(om_ * hh_ ** 2 - onu) / ob_ ** 2, 'om': hh_ ** 2 / ob_}
        idx = [names.index(n) for n in grad if n in names]
        J = np.array([grad[names[i]] for i in idx])
        s_fit = math.sqrt(float(J @ mod.cov[np.ix_(idx, idx)] @ J))
        line = (f"      dark sessile mass over baryons, {key}: {ratio:.3f} +- {s_fit:.3f}; the cosmic proportion 5.36 lies "
                f"{(5.36 - ratio) / s_fit:+.1f} of that error away")
        if 'om' not in names:
            s_all = math.hypot(s_fit, hh_ ** 2 / ob_ * cm.OM_REF_ERR)
            line += (f"; with the held matter share's own error of {cm.OM_REF_ERR} included, +- {s_all:.3f}, and 5.36 lies "
                     f"{(5.36 - ratio) / s_all:+.1f} of it away")
        P(line)

    P('')
    P('3. The light elements at the baryons of the paper\'s fit')
    from camb import bbn
    ob, oe = f['p']['ombh2'], f['err']['ombh2']
    P(f'   baryons {ob:.5f} +- {oe:.5f} of the critical density at h = 1, {cm.baryons_per_photon(ob) * 1e10:.3f}e-10 per photon')
    P(f'   measured: helium by mass {cm.YP_MEASURED[0]:.4f} +- {cm.YP_MEASURED[1]:.4f}, deuterium to hydrogen '
      f'({cm.DH_MEASURED[0] * 1e5:.3f} +- {cm.DH_MEASURED[1] * 1e5:.3f})e-5')
    for table in ('PRIMAT_Yp_DH_ErrorMC_2024.dat', 'PArthENoPE_880.2_standard.dat', 'PArthENoPE_880.2_marcucci.dat'):
        pred = bbn.BBN_table_interpolator(table)
        yp, dh = float(pred.Y_p(ob, 0.0)), float(pred.DH(ob, 0.0))
        P(f'   {table}: helium by mass {yp:.4f} ({(yp - cm.YP_MEASURED[0]) / cm.YP_MEASURED[1]:+.1f} of the measured error), '
          f'deuterium to hydrogen {dh * 1e5:.3f}e-5 ({100 * (dh / cm.DH_MEASURED[0] - 1):+.1f} percent, '
          f'{(dh - cm.DH_MEASURED[0]) / cm.DH_MEASURED[1]:+.1f} of the measured error)')

    P('')
    P('4. The last-scattering surface and the times of the paper\'s fit')
    res, der = f['res'], f['der']
    zs = der['zstar']
    d_rh = res.comoving_radial_distance(zs) * f['H0'] / cm.C_KMS
    P(f"   z* = {zs:.1f}, redshift of equal energy {der['zeq']:.0f}, 100 theta* = {der['thetastar']:.5f}, r_d = {der['rdrag']:.2f} Mpc")
    P(f'   time along the reference solution at z*: {res.physical_time(zs) * 1e9:.4g} yr; today {res.physical_time(0.0):.3f} Gyr')
    P(f'   comoving distance to z*: {res.comoving_radial_distance(zs):.1f} Mpc, {d_rh:.3f} Hubble radii; '
      f'the horizon today, c times the conformal time: {res.conformal_time(0.0):.1f} Mpc')
    P(f"   the same for the massless fit: z* = {a['der']['zstar']:.1f}, today {a['res'].physical_time(0.0):.3f} Gyr, "
      f"distance {a['res'].comoving_radial_distance(a['der']['zstar']):.1f} Mpc, horizon {a['res'].conformal_time(0.0):.1f} Mpc")

    P('')
    P('5. The multipoles below 30 at the paper\'s fit, against Planck\'s published spectra')
    p = f['p']
    hh = p['h']
    cp = camb.CAMBparams()
    cp.set_cosmology(H0=100.0 * hh, ombh2=p['ombh2'], omch2=cm.OM_REF * hh * hh - p['ombh2'] - cm.MNU / 93.14, omk=cm.OMK_REF,
                     mnu=cm.MNU, nnu=3.044, tau=p['tau'], TCMB=cm.T0, YHe=cm.Y_HE)
    cp.InitPower.set_params(As=math.exp(p['logA']) * 1e-10, ns=p['ns'])
    cp.set_for_lmax(200, lens_potential_accuracy=1)
    cl = camb.get_results(cp).get_cmb_power_spectra(cp, CMB_unit='muK', raw_cl=False)['total']
    model = {ell: (cl[ell, 0], cl[ell, 3], cl[ell, 1]) for ell in range(2, LMAX_LOW + 1)}       # TT, TE, EE
    tt = read_low('COM_PowerSpect_CMB-TT-full_R3.01.txt')
    ee = read_low('COM_PowerSpect_CMB-EE-full_R3.01.txt')
    te = read_low('COM_PowerSpect_CMB-TE-full_R3.01.txt')
    stdm = read_low('COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt')
    s_m = (wishart_tt(model, tt), chi2_low(model, tt, 0), chi2_low(model, ee, 2), chi2_low(model, te, 1))
    s_s = (wishart_tt(stdm, tt), chi2_low(stdm, tt, 0), chi2_low(stdm, ee, 2), chi2_low(stdm, te, 1))
    P(f'   the paper\'s fit less the standard model\'s best fit, over 28 multipoles each: TT {s_m[0] - s_s[0]:+.2f} in the full-sky form '
      f'and {s_m[1] - s_s[1]:+.2f} by the errors; EE {s_m[2] - s_s[2]:+.2f}; TE {s_m[3] - s_s[3]:+.2f}')
    P(f'   the quadrupole: measured {tt[2][0]:,.0f}, the paper\'s fit {model[2][0]:,.0f}, the standard model {stdm[2][0]:,.0f} microkelvin '
      f'squared; the measured value is {tt[2][0] / model[2][0]:.2f} of the paper\'s fit')
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
