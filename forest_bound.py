"""The bound that the Lyman-alpha forest sets on an initialization at rest (Section IV.E).

What it computes, on the paper's fit in the flat form of the radiation era (forest/background.py). The contents are
initialized at rest at the conformal time tau_s, with the share s of the curvature perturbation in the initialization's
timing and the rest in the empty-shell expansion's e-fold count (forest/solver.py):
  1. checks: the solver's cold mass at the surface for the reference solution against CAMB's, and the energy
     constraint along a run;
  2. the cold mass's amplitude at the surface over the reference solution's, for the two starting states on a grid of
     initialization times and wavenumbers, and a mixed start run directly against the mixture of the table;
  3. the forest's stand-in at z = 4.6 and the excess that the well-measured scales admit (forest/proxy.py);
  4. by the share s, the latest initialization that the well-measured scales admit, in days after the expansion's
     extrapolated beginning on the reference solution's clock, with the light's temperature and the expansion rate
     there in units of today's;
  5. the light's amplitude at multipole 2,500 against the reference solution's, at those initializations.

Inputs: none. Output: forest_bound-output.txt.
Command, from the repository root (a few minutes on eight processes):  python forest_bound.py
Needs numpy, scipy and CAMB (2.0.5 used).
"""
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'forest'))
import background as bg  # noqa: E402
import solver as sv  # noqa: E402
import proxy as px  # noqa: E402

SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
LO_TS, HI_TS = 0.012, 1.2                 # Mpc, the initialization times searched


def table():
    """The cold mass's amplitude at the surface over the reference solution's, with its sign, for the two states."""
    jobs = [('reference', k, 0.0) for k in px.K_GRID]
    for kind in ('count', 'timing'):
        jobs += [(kind, k, ts) for ts in px.T_GRID for k in px.K_GRID]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as pool:
        vals = list(pool.map(px.solve, jobs, chunksize=4))
    res = dict(zip(jobs, vals))
    return {kind: np.array([[res[(kind, k, ts)] / res[('reference', k, 0.0)] for k in px.K_GRID] for ts in px.T_GRID])
            for kind in ('count', 'timing')}


def main():
    import camb
    import common as cm
    P = cm.Output(os.path.join(HERE, 'forest_bound-output.txt'))
    P('The bound that the Lyman-alpha forest sets on an initialization at rest (forest_bound.py)')
    P(f"   the paper's fit in the flat form of the radiation era: h = {bg.H_LITTLE}, ombh2 {bg.OMBH2}, early matter {bg.OM:.5f}, "
      f'N_eff = {bg.NNU} massless; {sv.LMAX} moments of the free-streaming radiation; the surface at {sv.TAU_STAR:.1f} Mpc of conformal time')

    def flat_params(k_max=30.0, z=bg.Z_STAR):
        cp = camb.CAMBparams()
        cp.set_cosmology(H0=100.0 * bg.H_LITTLE, ombh2=bg.OMBH2, omch2=bg.OM - bg.OMBH2, mnu=0.0, nnu=bg.NNU, tau=0.06014, TCMB=bg.T0)
        cp.InitPower.set_params(As=bg.A_S, ns=bg.N_S)
        cp.set_matter_power(redshifts=[z], kmax=k_max)
        cp.set_accuracy(AccuracyBoost=2.0)
        cp.WantCls = False
        return cp

    # ---- 1. checks
    P('')
    P('1. Checks')
    td = camb.get_results(flat_params()).get_matter_transfer_data()
    kc = td.transfer_data[0, :, 0] * bg.H_LITTLE
    camb_c = PchipInterpolator(np.log(kc), td.transfer_data[1, :, 0] * kc ** 2)
    ks = (0.01, 0.05, 0.2, 1.0, 3.0, 6.8, 15.0)
    ratio = [sv.reference_at_surface(k) / float(camb_c(math.log(k))) for k in ks]
    P('   the reference solution\'s cold mass at the surface, this solver over CAMB, by wavenumber per Mpc: '
      + ', '.join(f'{k:g}: {r:.4f}' for k, r in zip(ks, ratio)))
    P('   (the solver leaves out photon diffusion and the gas\'s release from the light)')
    for name, start, ts in (('s = 0', sv.start_count, 0.1225), ('s = 1', sv.start_timing, 0.0952)):
        k = 10.0 * bg.H_LITTLE
        sol = sv.run(k, ts, start(k, ts), sv.TAU_STAR, dense=True)
        tt = np.exp(np.linspace(math.log(ts), math.log(sv.TAU_STAR), 120))
        worst = max(abs(sv.constraint(float(t), sol.sol(float(t)), k)) for t in tt)
        P(f'   the energy constraint along a run from {ts} Mpc to the surface at {k:.2f} per Mpc, {name}: residual below {worst:.1e} of its largest term')

    # ---- 2. the table
    P('')
    P('2. The cold mass\'s amplitude at the surface over the reference solution\'s')
    amp = table()
    for kind, lab in (('count', 's = 0'), ('timing', 's = 1')):
        P(f'   {lab}: from {amp[kind].min():+.3f} to {amp[kind].max():+.3f} on the grid')
    assert amp['count'].min() > 0 and amp['timing'].min() > 0, 'a ratio changes sign'
    tab = {kind: px.Table(t ** 2) for kind, t in amp.items()}

    def amp_of(kind, q, ts):
        return np.sqrt(tab[kind](q, ts))

    chk = []
    for k, ts, s in ((20.0, 0.1, 0.5), (40.0, 0.17, 0.25), (10.0, 0.25, 0.75)):
        mix = (lambda kk, tau, s=s: (1.0 - s) * sv.start_count(kk, tau) + s * sv.start_timing(kk, tau))
        direct = sv.at_surface(k, ts, start=mix) / sv.reference_at_surface(k)
        tabled = (1.0 - s) * float(amp_of('count', np.array([k]), ts)[0]) + s * float(amp_of('timing', np.array([k]), ts)[0])
        chk.append(f'{k:g} per Mpc at {ts} Mpc, s = {s:g}: {tabled:.3f} against {direct:.3f}')
    P('   a mixed start run directly against the mixture of the table: ' + ';  '.join(chk))

    # ---- 3. the stand-in
    P('')
    P(f'3. The forest\'s stand-in at z = {px.Z_FOREST}')

    def run_mode(mode):
        cp = flat_params(k_max=300.0, z=px.Z_FOREST)
        cp.scalar_initial_condition = mode
        return camb.get_results(cp)

    res_ad = run_mode('initial_adiabatic')
    td_a = res_ad.get_matter_transfer_data()
    td_i = run_mode('initial_iso_CDM').get_matter_transfer_data()
    k_t = td_a.transfer_data[0, :, 0] * bg.H_LITTLE
    t_ratio = td_i.transfer_data[6, :, 0] / td_a.transfer_data[6, :, 0]
    ln_tr = PchipInterpolator(np.log(k_t), np.log(np.abs(t_ratio)))
    tr_slope = (math.log(abs(t_ratio[-1])) - math.log(abs(t_ratio[-20]))) / (math.log(k_t[-1]) - math.log(k_t[-20]))
    kh, _, pk_h = res_ad.get_matter_power_spectrum(minkh=1e-4, maxkh=250.0 / bg.H_LITTLE, npoints=600)
    ln_pk = PchipInterpolator(np.log(kh * bg.H_LITTLE), np.log(pk_h[0] / bg.H_LITTLE ** 3))
    k_top = float(kh[-1] * bg.H_LITTLE)
    pk_slope = float(ln_pk.derivative()(math.log(k_top * 0.98)))
    lq = np.linspace(math.log(0.05), math.log(600.0), 9001)
    q = np.exp(lq)
    p_ad = np.where(q <= k_top, np.exp(ln_pk(np.minimum(lq, math.log(k_top)))), math.exp(float(ln_pk(math.log(k_top)))) * (q / k_top) ** pk_slope)
    tr = np.where(q <= k_t[-1], np.exp(ln_tr(np.minimum(lq, math.log(k_t[-1])))), abs(t_ratio[-1]) * (q / k_t[-1]) ** tr_slope)
    conv = 100.0 * bg.H_LITTLE * bg.E(px.Z_FOREST) / (1.0 + px.Z_FOREST)          # km/s per Mpc
    kpar_mid = [kv * conv for kv in px.KV_MID]

    def excess(r, kpar):
        m = q >= kpar
        wgt = q[m] ** 2 * p_ad[m] * (1.0 + px.BETA_K * (kpar / q[m]) ** 2) ** 2 * np.exp(-(q[m] / px.KP_FILTER) ** 2)
        return float(np.trapezoid(wgt * r[m], lq[m]) / np.trapezoid(wgt, lq[m])) - 1.0

    def mean_mid(r):
        return float(np.mean([excess(r, kk) for kk in kpar_mid]))

    cap = mean_mid(1.0 + px.F_ISO_NO_TOP ** 2 * (q / px.K_STAR_ISO) ** (px.N_ISO - bg.N_S) * tr * tr)
    P(f'   the well-measured scales, {", ".join(f"{v}" for v in px.KV_MID)} s/km, at {", ".join(f"{v:.2f}" for v in kpar_mid)} per Mpc; '
      f'the filter at {px.KP_FILTER:g} per Mpc, beta = {px.BETA_K:g}')
    P(f'   the excess that they admit, that of white noise at f_iso = {px.F_ISO_NO_TOP}: {cap:.1%}')

    # ---- 4. the bound
    P('')
    P('4. The latest initialization that the well-measured scales admit, by the share s in the timing')

    def one_pattern(ts, s):
        return ((1.0 - s) * amp_of('count', q, ts) + s * amp_of('timing', q, ts)) ** 2

    def days_of(ts):
        return bg.t_ref(sv.z_of_tau(ts)) * 365.25

    bound = {}
    for s in SHARES:
        f = lambda lt, s=s: mean_mid(one_pattern(math.exp(lt), s)) - cap
        ts = math.exp(brentq(f, math.log(LO_TS), math.log(HI_TS), xtol=1e-5))
        z = sv.z_of_tau(ts)
        rate = bg.E(z)
        bound[s] = ts
        P(f'   s = {s:g}: tau_s = {ts:.4f} Mpc, {days_of(ts):.1f} days after the beginning; 1 + z = {1 + z:.3g}, the light at {bg.T0 * (1 + z):.3g} K, '
          f'{bg.T0_EV * (1 + z):,.0f} eV; the expansion rate {rate:.3g} times today\'s, an e-folding time of {bg.T_H * 365.25 / rate:.1f} days')
    lat = [days_of(bound[s]) for s in SHARES]
    rat = [bg.E(sv.z_of_tau(bound[s])) for s in SHARES]
    P(f'   across the family: initialization no later than {min(lat):.1f} to {max(lat):.1f} days, and a rate of at least {min(rat):.3g} to {max(rat):.3g} times today\'s')

    # ---- 5. the remnant at multipole 2,500
    P('')
    P('5. The light\'s amplitude at multipole 2,500 against the reference solution\'s, at those initializations')
    d_star = bg.eta(0.0) - sv.TAU_STAR
    for s, start in ((0.0, sv.start_count), (1.0, sv.start_timing)):
        x = 2500.0 / d_star * bound[s]
        a_rel, a_ref = sv.amp_pair(x, start)
        P(f'   s = {s:g}: k tau_s = {x:.4f}, the amplitude departs by {a_rel / a_ref - 1.0:+.4%}')
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    main()
