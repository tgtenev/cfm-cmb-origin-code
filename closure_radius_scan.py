"""The closure radius that the band powers and the acoustic distances admit (Section IV.B).

What it computes. The 613 band powers of Planck 2018 are fitted jointly with the thirteen acoustic distances of
DESI DR2, the distances computed on the closed shell with the ruler that CAMB gives each fit, at closure radii from
4 Hubble radii to a flat background, with one free-streaming species of 0.06 eV and the matter share free. The rise of
the total chi^2 above the best of the scan, interpolated linearly in 1/R_c^2, gives the radii that the data admit at
the one-sided 95 percent level (a rise of 2.71) and at three standard deviations (a rise of 9).

Inputs: data/plik_lite/, data/desi/ (data/README.md). Output: closure_radius_scan-output.txt.
Command, from the repository root (about four minutes):  python closure_radius_scan.py
Needs numpy, scipy and CAMB (2.0.5 used).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402

P = cm.Output(os.path.join(cm.HERE, 'closure_radius_scan-output.txt'))


def main():
    P('The closure radius that the band powers and the acoustic distances admit (closure_radius_scan.py)')
    lk = cm.plk.PlikLite()
    wchol = np.linalg.cholesky(lk.icov)
    steps = dict(h=4.0e-4, ombh2=1.0e-4, ns=3.0e-3, logA=1.0e-2, tau=5.0e-3, om=1.5e-3)
    six = ['h', 'ombh2', 'ns', 'logA', 'tau', 'om']
    base = dict(ombh2=0.0224, ns=0.965, logA=3.045, tau=0.055)
    P('')
    P('The band powers with the thirteen acoustic distances on the closed shell, one species of 0.06 eV, the matter share free')
    scan = []
    for rc in (4.0, 10.0, 15.0, 20.0, 31.6, 50.0, 100.0, float('inf')):
        omk = 0.0 if math.isinf(rc) else -1.0 / rc ** 2
        desi = cm.Desi(omk)
        build = (lambda omk_: (lambda p: cm.camb_shell(p, omk=omk_, mnu=cm.MNU)))(omk)
        lab = 'flat' if math.isinf(rc) else f'R_c = {rc:g} R_H'
        r = cm.run(P, f'{lab}, Omega_K = {omk:.5f}', six, dict(base, h=0.675, om=0.30), steps, build, lk, wchol, desi,
                   joint=desi, maxit=20)
        scan.append((lab, rc, r['tot'], r['c'], r['c_desi'], r['om'], r['H0'], r['hrd']))
    best = min(s[2] for s in scan)
    P('   summary: total of all terms, its rise above the best of the scan, band powers, distances, matter share, H0, ruler')
    for lab, rc, tot, cbp, cd, om, h0_, hrd in scan:
        P(f'   {lab:16s} total {tot:8.2f}  rise {tot - best:+8.2f}  band powers {cbp:8.2f}  distances {cd:7.1f}  matter share {om:.4f}'
          f'  H0 {h0_:.2f}  h r_d {hrd:.2f} Mpc')
    xs = np.array([0.0 if math.isinf(s[1]) else 1.0 / s[1] ** 2 for s in scan])
    ys = np.array([s[2] - best for s in scan])
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    for level, name in ((2.71, 'the one-sided 95 percent level, a rise of 2.71'), (9.0, 'three standard deviations, a rise of 9')):
        x = float(np.interp(level, ys, xs))
        P(f'   {name}: R_c = {1.0 / math.sqrt(x):.1f} R_H')
    ref = [s for s in scan if s[1] == 31.6][0]
    r50 = [s for s in scan if s[1] == 50.0][0]
    P(f'   the reference radius: rise {ref[2] - best:+.2f}, {math.sqrt(max(ref[2] - best, 0.0)):.1f} standard deviations from the best of the '
      f'scan; the band powers fall by {ref[3] - r50[3]:.2f} from the reference radius to 50 R_H')
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
