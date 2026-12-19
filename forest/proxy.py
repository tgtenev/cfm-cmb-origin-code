"""The forest's stand-in and the table of the initialized states, for the bound of Section IV.E.

The stand-in. The one-dimensional flux power of the Lyman-alpha forest at the redshift z_f follows, in linear theory,
the matter's power behind a filter of the gas's pressure,
    P_1D(k_par) proportional to int_{k_par} q P(q) (1 + beta k_par^2 / q^2)^2 exp(-q^2 / k_p^2) dq,
with the flux's redshift-space factor beta and the filter's scale k_p. An initialization at rest changes the matter's
power at the wavenumber q by the factor r(q), and the stand-in's excess at k_par is the mean of r - 1 under that weight.
The cap. The forest's flux power of Irsic et al. (2024), at redshifts 4.2, 4.6 and 5.0, was fitted by Garcia-Gallego et
al. (2026, arXiv:2603.04401) with an added white-noise isocurvature component, Delta_iso^2 = f_iso^2 A_s (k/k*)^(n_iso-1)
T_iso^2 with n_iso = 4 and k* = 0.05 per Mpc. Without its three smallest scales the fit bounds f_iso below 0.0078 at
95 percent. The excess that this bound leaves in the stand-in on the three smallest scales that remain, 0.063, 0.079
and 0.1 s/km, is the excess that the forest's well-measured scales admit.

The table. The cold mass's amplitude at the surface over the reference solution's, for initializations in the two
starting states of forest/solver.py at the times T_GRID and the wavenumbers K_GRID, interpolated in ln k and ln tau_s.
"""
import math
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solver as sv  # noqa: E402

Z_FOREST = 4.6                            # the middle redshift of the three bins of Irsic et al. (2024)
KV_MID = (0.063, 0.079, 0.1)              # s/km: the three smallest scales that remain when the fit cuts at 0.1 s/km
F_ISO_NO_TOP = 0.0078                     # Garcia-Gallego et al. (2026), without the three smallest scales, 95 percent
K_STAR_ISO, N_ISO = 0.05, 4.0             # the same: the pivot per Mpc and the white-noise index
KP_FILTER = 15.0                          # per Mpc, the filter of the gas's pressure
BETA_K = 1.0                              # the flux's redshift-space factor
T_GRID = (0.03, 0.06, 0.12, 0.24, 0.48)   # Mpc: initialization times of the table
K_GRID = (1.5, 2.5, 4.0, 6.0, 9.0, 13.0, 18.0, 25.0, 35.0, 50.0, 70.0, 100.0)   # per Mpc


def solve(job):
    """One run of the solver: the reference, or an initialization in one of the two states."""
    kind, k, ts = job
    if kind == 'reference':
        return sv.reference_at_surface(k)
    return sv.at_surface(k, ts, start=sv.start_count if kind == 'count' else sv.start_timing)


class Table:
    """ln of a power ratio, by Pchip in ln k at each initialization time and linear in ln tau_s between them."""

    def __init__(self, tab):
        self.lk = np.log(K_GRID)
        self.lt = np.log(T_GRID)
        self.rows = [PchipInterpolator(self.lk, np.log(row)) for row in tab]
        self.slope = [(math.log(row[-1]) - math.log(row[-2])) / (self.lk[-1] - self.lk[-2]) for row in tab]
        self.tab = tab

    def _row(self, i, lq):
        out = np.empty_like(lq)
        lo, hi = lq < self.lk[0], lq > self.lk[-1]
        mid = ~(lo | hi)
        out[mid] = self.rows[i](lq[mid])
        out[lo] = math.log(self.tab[i][0]) * np.exp(2.0 * (lq[lo] - self.lk[0]))     # the excess falls as k^2 toward long waves
        out[hi] = math.log(self.tab[i][-1]) + self.slope[i] * (lq[hi] - self.lk[-1])
        return out

    def __call__(self, q, ts):
        lq = np.log(np.asarray(q, float))
        lt = min(max(math.log(ts), self.lt[0] - 1.5), self.lt[-1] + 0.7)
        i = int(np.clip(np.searchsorted(self.lt, lt) - 1, 0, len(self.lt) - 2))
        w = (lt - self.lt[i]) / (self.lt[i + 1] - self.lt[i])
        # a time off the grid keeps the product k tau_s: shift ln k by the difference in ln tau_s
        a = self._row(i, lq + (lt - self.lt[i]))
        b = self._row(i + 1, lq + (lt - self.lt[i + 1]))
        return np.exp((1.0 - w) * a + w * b)
