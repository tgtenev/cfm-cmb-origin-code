r"""The Planck 2018 high-multipole likelihood in its foreground-marginalized form, Plik lite.

The data are 613 band powers at multipoles 30 to 2508 in temperature (TT) and 30 to 1996 in the two polarization
spectra (TE and EE): 215 in TT, 199 in TE and 199 in EE, in units of C_l in muK^2, with their full covariance. A theory
spectrum is binned with the release's weights, divided by the square of the calibration A_planck, and compared by
    chi^2 = (X_data - X_model / A_planck^2)^T C^-1 (X_data - X_model / A_planck^2).
The fits add the release's Gaussian prior on A_planck, 1 +- 0.0025, as a separate term.

Known answer. At the reference spectrum Dl_planck2015fit.dat, the release's Plik lite code returns
ln L = -291.33481235418, that is chi^2 = 582.6696 on the 613 band powers with A_planck = 1, and so must this module.

The module is the reader of release 1.0.6 of the code of the dark-matter papers (doi:10.5281/zenodo.25392931,
web/peaks_likelihood.py, MIT License), with the data folder of this repository.
Inputs: data/plik_lite/ (cl_cmb_plik_v22.dat, c_matrix_plik_v22.dat, blmin.dat, blmax.dat, bweight.dat, Dl_planck2015fit.dat).
Run alone, from the repository root, it checks the known answer and writes planck_plik_lite-output.txt (a few seconds):
    python planck_plik_lite.py
Needs numpy.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data', 'plik_lite')
NTT, NTE, NEE = 215, 199, 199
NBIN = NTT + NTE + NEE
PLMIN, PLMAX = 30, 2508
APL_SIGMA = 0.0025
REF_LNL = -291.33481235418026


def read_fortran_record(path, n):
    """One unformatted sequential record of n float64 values, with its 4-byte length markers."""
    raw = np.fromfile(path, dtype=np.uint8)
    head = int(np.frombuffer(raw[:4].tobytes(), dtype='<i4')[0])
    if head != 8 * n:
        raise ValueError(f'unexpected record length {head} in {path}')
    vals = np.frombuffer(raw[4:4 + 8 * n].tobytes(), dtype='<f8')
    tail = int(np.frombuffer(raw[4 + 8 * n:8 + 8 * n].tobytes(), dtype='<i4')[0])
    if tail != head or raw.size != 8 * n + 8:
        raise ValueError(f'unexpected record trailer in {path}')
    return vals.copy()


class PlikLite:
    def __init__(self, data_dir=DATA):
        d = np.loadtxt(os.path.join(data_dir, 'cl_cmb_plik_v22.dat'))
        self.bval, self.X, self.sig = d[:, 0], d[:, 1], d[:, 2]
        blmin = np.loadtxt(os.path.join(data_dir, 'blmin.dat')).astype(int)
        blmax = np.loadtxt(os.path.join(data_dir, 'blmax.dat')).astype(int)
        w = np.loadtxt(os.path.join(data_dir, 'bweight.dat'))
        self.blmin, self.blmax, self.w = blmin, blmax, w
        M = read_fortran_record(os.path.join(data_dir, 'c_matrix_plik_v22.dat'), NBIN * NBIN).reshape(NBIN, NBIN)
        # the release fills one triangle; the other is mirrored, as in the release's own reader
        C = np.tril(M) + np.tril(M, -1).T
        self.cov = C
        self.icov = np.linalg.inv(C)
        self.icov = 0.5 * (self.icov + self.icov.T)
        # a binning matrix acting on C_l at l = 30..2508
        nl = PLMAX - PLMIN + 1
        Bm = np.zeros((max(NTT, NTE), nl))
        for i in range(max(NTT, NTE)):
            Bm[i, blmin[i]:blmax[i] + 1] = w[blmin[i]:blmax[i] + 1]
        self.Btt = Bm[:NTT]
        self.Bpol = Bm[:NTE]
        self.nl = nl

    def bin(self, cl_tt, cl_te, cl_ee, lmin_of_arrays=0):
        """Binned model vector (613) from C_l arrays (muK^2) whose first entry is multipole lmin_of_arrays."""
        o = PLMIN - lmin_of_arrays
        tt = np.asarray(cl_tt)[o:o + self.nl]
        te = np.asarray(cl_te)[o:o + self.nl]
        ee = np.asarray(cl_ee)[o:o + self.nl]
        return np.concatenate([self.Btt @ tt, self.Bpol @ te, self.Bpol @ ee])

    def chi2(self, Xm, A_planck=1.0):
        r = self.X - Xm / A_planck ** 2
        return float(r @ self.icov @ r)

    def chi2_parts(self, Xm, A_planck=1.0):
        r = self.X - Xm / A_planck ** 2
        parts = {}
        for name, s in (('TT', slice(0, NTT)), ('TE', slice(NTT, NTT + NTE)), ('EE', slice(NTT + NTE, NBIN))):
            rs = r[s]
            parts[name] = float(rs @ np.linalg.inv(self.cov[s, s]) @ rs)
        return parts


def main():
    lines = ['The Planck 2018 high-multipole likelihood, Plik lite (planck_plik_lite.py)']
    lk = PlikLite()
    d = np.loadtxt(os.path.join(DATA, 'Dl_planck2015fit.dat'))
    ell = d[:, 0]
    fac = ell * (ell + 1) / (2 * math.pi)
    Xm = lk.bin(d[:, 1] / fac, d[:, 2] / fac, d[:, 3] / fac, lmin_of_arrays=int(ell[0]))
    c2 = lk.chi2(Xm, 1.0)
    lines.append(f'{NBIN} band powers: {NTT} TT at multipoles {PLMIN} to {PLMAX}, {NTE} TE and {NEE} EE at {PLMIN} to 1996')
    lines.append(f'known answer, the reference spectrum Dl_planck2015fit.dat at A_planck = 1: chi^2 = {c2:.6f}, ln L = {-0.5 * c2:.8f};'
                 f' the release gives ln L = {REF_LNL:.8f}; reproduced: {"yes" if abs(c2 + 2 * REF_LNL) < 1e-3 else "NO"}')
    for s in lines:
        print(s)
    with open(os.path.join(HERE, 'planck_plik_lite-output.txt'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
