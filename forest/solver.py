r"""Linear perturbations from an initialization at rest, in the conformal Newtonian gauge (Ma and Bertschinger 1995).

The contents are initialized at the conformal time tau_s of the reference solution, each at rest and in one proportion,
and their own laws run from then on. The constraints of General Relativity set the total density and the total
momentum on the initialization's slice from its geometry, and the curvature perturbation zeta lies in one of two places
(Section IV.E):

  In the empty-shell expansion's e-fold count. The slice has one rate of growth and no shear, so phi = psi = -zeta
  with no velocity and no higher moment, and the energy constraint gives the density contrasts,
  k^2 phi = -4 pi G a^2 sum rho_i delta_i, shared in one proportion (a time-delay fraction s = 0).

  In the initialization's timing. The fabric is stretched evenly and the initialization falls later by dt(x) from
  place to place, which curves the slice by zeta = dt / t_e with t_e the e-folding time. In the Newtonian gauge the
  state is phi = psi = 0 with a common velocity theta = -k^2 zeta / (a H) and contrasts of 3 (1 + w_i) zeta (s = 1).

The signs are Ma and Bertschinger's, ds^2 = a^2 [-(1 + 2 psi) dtau^2 + (1 - 2 phi) dx^2]. The comoving curvature is
phi + a H theta / k^2, and both states start with it at -1; a mixture of the two is the state of a share s. Both tend
to the reference solution as k tau_s falls.

The modes hold the cold mass, the light and the gas as one tightly coupled fluid with the gas's loading, and massless
free-streaming radiation as a hierarchy of moments. The scale factor is stepped in the solver's state, so that the
background stays consistent with the rate. Photon diffusion and the gas's release from the light are left out, so the
solver serves for the cold mass up to the surface and for the light's waves before they damp. The reference solution
is run as an initialization at k tau = 0.01 or earlier in the state of s = 0.
"""
import math
import os
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import background as bg  # noqa: E402

H = bg.H_LITTLE
H0 = 1.0 / bg.R_H                          # per Mpc
O_G = bg.OG / H ** 2                       # the light
O_R = bg.ORAD / H ** 2                     # the light and the free-streaming radiation
O_N = O_R - O_G
O_B = bg.OMBH2 / H ** 2
O_M = bg.OM / H ** 2
O_C = O_M - O_B
O_L = 1.0 - O_M - O_R
R_NU = O_N / O_R
R0 = bg.R0
LMAX = 64                                  # moments of the free-streaming radiation
TAU_STAR = bg.eta(bg.Z_STAR)
K_PIV = 0.05
TS0 = 1e-3                                 # the initialization for the light's waves, deep in the radiation era, Mpc


def strength(k):
    """The curvature perturbation's strength in each logarithmic interval of wavenumber."""
    return bg.A_S * (k / K_PIV) ** (bg.N_S - 1.0)


def hub(a):
    return H0 * math.sqrt(O_R / a ** 4 + O_M / a ** 3 + O_L)


_LA = np.linspace(math.log(1e-13), math.log(2e-2), 60001)
_A = np.exp(_LA)
_F = 1.0 / (_A * H0 * np.sqrt(O_R / _A ** 4 + O_M / _A ** 3 + O_L))        # d tau / d ln a
_TAU = _A[0] / (H0 * math.sqrt(O_R)) + cumulative_trapezoid(_F, _LA, initial=0.0)
_LN_A_OF_TAU = PchipInterpolator(_TAU, _LA)


def a_of(tau):
    return math.exp(float(_LN_A_OF_TAU(tau)))


def z_of_tau(tau):
    return 1.0 / a_of(tau) - 1.0


# The state is phi, the cold mass's contrast and velocity, the light's contrast and the velocity that it shares with the
# gas, the free-streaming radiation's contrast and velocity, its moments F_2 .. F_LMAX, and ln a.
def blank(tau):
    y = np.zeros(7 + (LMAX - 1) + 1)
    y[-1] = float(_LN_A_OF_TAU(tau))
    return y


def rhs(tau, y, k):
    a = math.exp(y[-1])
    hh = a * hub(a)
    g_g = 1.5 * H0 ** 2 * O_G / a ** 2
    g_n = 1.5 * H0 ** 2 * O_N / a ** 2
    g_b = 1.5 * H0 ** 2 * O_B / a
    g_c = 1.5 * H0 ** 2 * O_C / a
    phi, d_c, t_c, d_g, t_g, d_n, t_n = y[:7]
    f = y[7:-1]                                            # F_2 .. F_LMAX
    k2 = k * k
    psi = phi - 2.0 * g_n * f[0] / k2
    dphi = -hh * psi + ((4.0 / 3.0) * (g_g * t_g + g_n * t_n) + g_b * t_g + g_c * t_c) / k2
    r = R0 * a
    out = np.empty_like(y)
    out[0] = dphi
    out[1] = -t_c + 3.0 * dphi
    out[2] = -hh * t_c + k2 * psi
    out[3] = -(4.0 / 3.0) * t_g + 4.0 * dphi
    out[4] = (-hh * r * t_g + k2 * d_g / 4.0) / (1.0 + r) + k2 * psi
    out[5] = -(4.0 / 3.0) * t_n + 4.0 * dphi
    out[6] = k2 * (d_n / 4.0 - f[0] / 2.0) + k2 * psi
    df = out[7:-1]
    df[0] = (8.0 / 15.0) * t_n - 0.6 * k * f[1]
    ell = np.arange(3, LMAX)
    df[1:-1] = k / (2 * ell + 1) * (ell * f[:-2] - (ell + 1) * f[2:])
    df[-1] = k * f[-2] - (LMAX + 1) / tau * f[-1]
    out[-1] = hh
    return out


def constraint(tau, y, k):
    """The energy constraint's residual over its largest term."""
    a = math.exp(y[-1])
    hh = a * hub(a)
    g = dict(g=1.5 * H0 ** 2 * O_G / a ** 2, n=1.5 * H0 ** 2 * O_N / a ** 2, b=1.5 * H0 ** 2 * O_B / a, c=1.5 * H0 ** 2 * O_C / a)
    d = rhs(tau, y, k)
    psi = y[0] - 2.0 * g['n'] * y[7] / (k * k)
    lhs = k * k * y[0] + 3.0 * hh * (d[0] + hh * psi)
    src = g['g'] * y[3] + g['n'] * y[5] + g['b'] * 0.75 * y[3] + g['c'] * y[1]
    return (lhs + src) / max(abs(lhs), abs(src), abs(3.0 * hh * d[0]), 1e-300)


def start_count(k, tau):
    """zeta in the e-fold count (s = 0): phi = psi = -1, no velocity, the energy constraint's contrasts."""
    y = blank(tau)
    a = math.exp(y[-1])
    g_r = 1.5 * H0 ** 2 * O_R / a ** 2
    g_m = 1.5 * H0 ** 2 * O_M / a
    y[0] = -1.0
    delta = k * k / (g_r + 0.75 * g_m)
    y[3] = y[5] = delta
    y[1] = 0.75 * delta
    return y


def start_timing(k, tau):
    """zeta in the initialization's timing (s = 1): one density on the slice, each content at rest on it, curvature -1."""
    y = blank(tau)
    a = math.exp(y[-1])
    hh = a * hub(a)
    y[1] = 3.0
    y[3] = y[5] = 4.0
    y[2] = y[4] = y[6] = -k * k / hh
    return y


def run(k, tau0, y0, tau1, dense=False, rtol=1e-8):
    atol = np.full(y0.shape, 1e-13 * (1.0 + np.abs(y0[:-1]).max()))
    atol[-1] = 1e-12                                       # ln a
    sol = solve_ivp(rhs, (tau0, tau1), y0, method='DOP853', args=(k,), rtol=rtol, atol=atol, dense_output=dense)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def cold_mass(y, k):
    """The cold mass's contrast in its own rest frame."""
    a = math.exp(y[-1])
    return y[1] + 3.0 * a * hub(a) * y[2] / (k * k)


def tau_first(k):
    """The early initialization that stands for the reference solution: k tau at most 0.01."""
    return min(0.01 / k, 2e-3)


def at_surface(k, tau_s, start=start_count, rtol=1e-8):
    sol = run(k, tau_s, start(k, tau_s), TAU_STAR, rtol=rtol)
    return cold_mass(sol.y[:, -1], k)


def reference_at_surface(k):
    return at_surface(k, tau_first(k))


def light_amplitude(k, tau0, y0, tau_a, tau_b):
    """Half the swing of the light's contrast between two times."""
    sol = run(k, tau0, y0, tau_b, dense=True)
    t = np.linspace(tau_a, tau_b, 4000)
    d = sol.sol(t)[3]
    return 0.5 * (d.max() - d.min())


def amp_pair(x, start):
    """The light's amplitude for an initialization at k tau_s = x, and for the reference at k tau = 0.01."""
    k = x / TS0
    span = 2 * math.pi * math.sqrt(3) / k
    ti = 0.01 / k
    a_ref = light_amplitude(k, ti, start_count(k, ti), TS0 + 8 * span, TS0 + 10 * span)
    a_rel = light_amplitude(k, TS0, start(k, TS0), TS0 + 8 * span, TS0 + 10 * span)
    return a_rel, a_ref
