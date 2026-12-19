"""The pattern that the kinetics of a front would leave behind it (Section III.C).

What it computes. If the advancing front made the curvature perturbation kinetically as it solidified the fabric, the
perturbation would hold the trace of the front's own kinetics. The script runs a two-dimensional front with long-ranged
elasticity, driven through quenched disorder or annealed noise, and fits the spectrum of the record that it leaves
behind it. The perturbation that the band powers measure needs a spectrum falling as k^-gamma with
gamma = 3 - (n_s - 1) at the paper's fit (band_power_fits.py), the same along the sweep as across it.

Command, from the repository root:
    python rim_kinetics.py            the full set, about 50 minutes on 8 processes
    python rim_kinetics.py --quick    a small set for testing, under a minute
Output: rim_kinetics-output.txt (rim_kinetics-quick-output.txt with --quick). Needs numpy and scipy.

THE MODEL.  The front is a surface h(x, t) over a periodic L x L lattice of places x. It
moves along the sweep, whose coordinate is r, so the front passes the place (x, r) when
h(x, t) = r.

    dh/dt = M (v t - <h>)  -  kappa (|grad| h)  +  eta

The first term is a uniform force that holds the front's mean position <h> at v t, so the
front advances at the mean speed v. The second is the long-ranged elastic kernel,
-kappa |q| in Fourier space, the kernel of a contact line and of a crack front; kappa has
the dimension of a speed. The third is either
  a quenched force eta(x, h), piecewise linear in h between independent values at the
    integer levels (uniform, of standard deviation sigma), or
  an annealed white noise of strength D.
Units: the lattice spacing is 1 across the front and along the sweep, and kappa = 1, so
speeds are in units of kappa.

THE RECORD.  T(x, r) is the time at which the front first passes the cell r at the place
x, averaged over the cell's unit length along the sweep, and u(x, r) = -v [T - (r + 1/2)/v]
is the same record as a displacement. Averaging over the cell keeps waves shorter than two
cells from being counted as longer ones. The power spectrum P(q, k_r) of u is taken over
the wavevector q across the sweep and the wavenumber k_r along it. A record that could
serve as the seed must have
    P = B / (q^2 + A^2 k_r^2)^(gamma/2)   with   gamma = 3 - (n_s - 1) = 3.03   and   A = 1.
gamma = 3 is equal variance in every logarithmic interval of scale, and A = 1 is a record
that is the same along the sweep and across it. A < 1 is a record squeezed along the sweep,
and 1/A is the factor of the squeeze.

KNOWN ANSWERS.  With annealed white noise the equation is linear, and its record is
    P = D v / (v^2 k_r^2 + kappa^2 q^2),   so gamma = 2 and A = v / kappa   exactly.
Section 1 returns that answer before any quenched run is read.
"""
import math
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy import fft as sfft
from scipy.optimize import least_squares

KAPPA = 1.0
M_SPRING = 1.0
NB = 16
K_FIT = 0.6               # the fit uses wavenumbers up to this, in both directions
M1 = np.uint64(0x9E3779B97F4A7C15)
M2 = np.uint64(0xBF58476D1CE4E5B9)
M3 = np.uint64(0x94D049BB133111EB)
S30, S27, S31, S11 = (np.uint64(s) for s in (30, 27, 31, 11))
NS_MEASURED = 0.97020     # the tilt at the paper's fit (band_power_fits-output.txt, part 2)
NS_ERROR = 0.00297


def level_values(site_key, n, amp):
    """Independent uniform values in [-amp, amp] for the places `site_key` at the integer levels `n`.

    A counter-based generator (the finalizer of SplitMix64), so the disorder needs no stored array
    and has no limit along the sweep.
    """
    z = site_key + n.astype(np.uint64) * M2
    z ^= z >> S30
    z *= M2
    z ^= z >> S27
    z *= M3
    z ^= z >> S31
    return amp * ((z >> S11).astype(np.float64) * (2.0 / 9007199254740992.0) - 1.0)


def run(cfg):
    """One front. Returns a dictionary of its record's measures."""
    t_wall = time.time()
    L, Nr, v = cfg['L'], cfg['Nr'], cfg['v']
    sigma, D, seed = cfg.get('sigma', 0.0), cfg.get('D', 0.0), cfg.get('seed', 1)
    rng = np.random.default_rng(seed)
    qx = 2.0 * np.pi * np.fft.fftfreq(L)
    qy = 2.0 * np.pi * np.fft.rfftfreq(L)
    qabs_r = np.sqrt(qx[:, None] ** 2 + qy[None, :] ** 2)       # for the half transform of the stepping
    kern = -KAPPA * qabs_r
    amp = sigma * math.sqrt(3.0)
    stiff = KAPPA * math.pi * math.sqrt(2.0) + 2.0 * amp          # steepest slope of the kernel and of the disorder
    dt = min(0.8 / stiff, 0.2 / max(v, 1e-9))
    t_transient = 5.0 * L / (2.0 * np.pi * KAPPA)                 # five relaxation times of the longest wave
    r0 = 32 + int(math.ceil(t_transient * v))

    h = np.zeros((L, L))
    site_key = np.arange(L * L, dtype=np.uint64).reshape(L, L) * M1 + np.uint64(1000003 * seed + 17)
    ncur = np.full((L, L), -(10 ** 9), dtype=np.int64)
    g0 = np.zeros((L, L))
    g1 = np.zeros((L, L))
    TS = np.zeros((L, L, Nr))
    hmax = np.zeros((L, L))
    t = 0.0
    steps = 0
    n_snap = 16
    snap_levels = [r0 + (j + 1) * Nr / (n_snap + 1) for j in range(n_snap)]
    snap_i = 0
    s2_sum = np.zeros((L, L // 2 + 1))
    w2_sum = 0.0
    drive_sum = 0.0
    drive_n = 0
    noise_amp = math.sqrt(2.0 * D / dt) if D > 0 else 0.0
    last = float(r0 + Nr)

    while True:
        hk = sfft.rfft2(h)
        vel = sfft.irfft2(kern * hk, s=(L, L))
        hbar = h.mean()
        drive = M_SPRING * (v * t - hbar)
        vel += drive
        if sigma > 0:
            n = np.floor(h).astype(np.int64)
            ch = n != ncur
            if ch.any():
                nn = n[ch]
                sk = site_key[ch]
                g0[ch] = level_values(sk, nn, amp)
                g1[ch] = level_values(sk, nn + 1, amp)
                ncur[ch] = nn
            vel += g0 + (g1 - g0) * (h - n)
        if D > 0:
            vel += noise_amp * rng.standard_normal((L, L))
        hn = h + dt * vel

        if snap_i < n_snap and hbar >= snap_levels[snap_i]:
            s2_sum += np.abs(hk) ** 2
            w2_sum += h.var()
            snap_i += 1
        if hbar >= r0:
            drive_sum += drive
            drive_n += 1

        # the record: the time of first passage, averaged over each cell of unit length along the sweep
        adv = hn > hmax
        if adv.any():
            ii, jj = np.nonzero(adv)
            a = hmax[ii, jj]
            b = hn[ii, jj]
            h0 = h[ii, jj]
            dh = b - h0
            while True:
                la = np.floor(a)
                e = np.minimum(b, la + 1.0)
                wgt = e - a
                ridx = la.astype(np.int64) - r0
                ok = (ridx >= 0) & (ridx < Nr) & (wgt > 0)
                if ok.any():
                    tm = t + dt * (0.5 * (a[ok] + e[ok]) - h0[ok]) / dh[ok]
                    TS[ii[ok], jj[ok], ridx[ok]] += wgt[ok] * tm
                rem = e < b
                if not rem.any():
                    break
                ii, jj, a, b, h0, dh = ii[rem], jj[rem], e[rem], b[rem], h0[rem], dh[rem]
            hmax[adv] = hn[adv]
        h = hn
        t += dt
        steps += 1
        if steps % 64 == 0 and hmax.min() >= last:
            break
        if steps > cfg.get('max_steps', 8_000_000):
            return dict(cfg=cfg, failed='the front did not finish in the allowed steps', steps=steps)

    levels = np.arange(Nr) + r0 + 0.5
    u = -v * (TS - levels[None, None, :] / v)                     # the record as a displacement
    u -= u.mean(axis=(0, 1), keepdims=True)                       # the front's mean position is the drive's, not the record's
    res = analyse(u, L, Nr)
    snaps = max(snap_i, 1)
    s2 = s2_sum / snaps / (L * L)
    res.update(equal_time(s2, qabs_r, L))
    res.update(cfg=cfg, dt=dt, steps=steps, r0=r0, width=math.sqrt(w2_sum / snaps),
               drive=drive_sum / max(drive_n, 1), wall=time.time() - t_wall, snaps=snap_i,
               u_rms=float(u.std()))
    return res


def analyse(u, L, Nr):
    """The record's spectrum over (q, k_r), its fit to B / (q^2 + A^2 k_r^2)^(gamma/2), and its two axes."""
    w = np.hanning(Nr)
    w /= math.sqrt((w ** 2).mean())
    fk = np.fft.rfftn(u * w[None, None, :], axes=(0, 1, 2))
    P = (np.abs(fk) ** 2) / (L * L * Nr)
    qx = 2.0 * np.pi * np.fft.fftfreq(L)
    qabs = np.sqrt(qx[:, None] ** 2 + qx[None, :] ** 2)
    kr = 2.0 * np.pi * np.arange(Nr // 2 + 1) / Nr
    eq = np.geomspace(2.0 * np.pi / L * 1.5, np.pi, NB + 1)
    ek = np.geomspace(2.0 * np.pi / Nr * 1.5, np.pi, NB + 1)
    iq = np.digitize(qabs, eq) - 1                                # lateral bin of every (qx, qy)
    ik = np.digitize(kr, ek) - 1                                  # radial bin of every k_r
    qc = np.full(NB, np.nan)                                      # the bins' centres, by the geometric mean of their modes
    kc = np.full(NB, np.nan)
    nq = np.zeros(NB)
    nk = np.zeros(NB)
    for a in range(NB):
        sel = iq == a
        nq[a] = sel.sum()
        if nq[a] > 0:
            qc[a] = math.exp(np.log(qabs[sel]).mean())
    for b in range(NB):
        sel = np.nonzero(ik == b)[0]
        nk[b] = sel.size
        if nk[b] > 0:
            kc[b] = math.exp(np.log(kr[sel]).mean())
    Pb = np.full((NB, NB), np.nan)
    for b in range(NB):
        sel_k = np.nonzero(ik == b)[0]
        if sel_k.size == 0:
            continue
        Pk = P[:, :, sel_k].mean(axis=2)                          # mean over the radial bin
        for a in range(NB):
            if nq[a] > 0:
                Pb[a, b] = Pk[iq == a].mean()
    cnt = nq[:, None] * nk[None, :]
    Q, K = np.meshgrid(qc, kc, indexing='ij')
    q_lo, k_lo = 2.0 * np.pi / L * 3.0, 2.0 * np.pi / Nr * 3.0
    good = (cnt > 0) & (Q >= q_lo) & (Q <= K_FIT) & (K >= k_lo) & (K <= K_FIT) & np.isfinite(Pb) & (Pb > 0)
    lq, lk, lp = Q[good], K[good], np.log(Pb[good])
    wt = np.minimum(np.sqrt(cnt[good]), 30.0)                     # no bin outweighs the others by more than its systematics allow

    def resid(p):
        b0, loga, gam = p
        return wt * (b0 - 0.5 * gam * np.log(lq ** 2 + math.exp(2.0 * loga) * lk ** 2) - lp)

    best = None
    for loga0 in (0.0, -1.5, -3.0, 1.0):
        for gam0 in (2.0, 3.0):
            sol = least_squares(resid, [lp.mean(), loga0, gam0], bounds=([-80, -9.0, 0.0], [80, 5.0, 8.0]))
            if best is None or sol.cost < best.cost:
                best = sol
    b0, loga, gam = best.x
    rms = math.sqrt(np.sum((resid(best.x) / wt) ** 2) / lp.size) / math.log(10.0)

    # the two axes: the slope across the sweep at the longest waves along it, and along it at the longest waves across it
    def slope(x, y, lo):
        m = np.isfinite(y) & np.isfinite(x) & (y > 0) & (x >= lo) & (x <= K_FIT)
        if m.sum() < 3:
            return float('nan')
        return float(np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0])

    kfirst = [b for b in range(NB) if nk[b] > 0 and kc[b] >= k_lo][:2]
    qfirst = [a for a in range(NB) if nq[a] > 0 and qc[a] >= q_lo][:2]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)           # bins that hold no mode stay empty
        lat = np.nanmean(Pb[:, kfirst], axis=1)
        rad = np.nanmean(Pb[qfirst, :], axis=0)
    s_lat = slope(qc, lat, q_lo)
    s_rad = slope(kc, rad, k_lo)
    # the same power on the two axes at a wavenumber near 0.3: 1 for a record that is the same along and across
    a_i = int(np.nanargmin(np.abs(np.log(qc / 0.3))))
    b_i = int(np.nanargmin(np.abs(np.log(kc / 0.3))))
    ratio = lat[a_i] / rad[b_i] if rad[b_i] > 0 else float('nan')
    return dict(gamma=gam, A=math.exp(loga), rms_dex=rms, s_lat=s_lat, s_rad=s_rad, ratio=ratio,
                table=(qc, kc, Pb), npts=int(lp.size))


def equal_time(s2, qabs_r, L):
    """The spectrum of the front at one moment, <|h_q|^2>, with its slope."""
    eq = np.geomspace(2.0 * np.pi / L * 1.5, np.pi, NB + 1)
    iq = np.digitize(qabs_r, eq) - 1
    qs, ss = [], []
    for a in range(NB):
        sel = iq == a
        if sel.sum() == 0:
            continue
        qs.append(math.exp(np.log(qabs_r[sel]).mean()))
        ss.append(s2[sel].mean())
    qs, ss = np.array(qs), np.array(ss)
    m = (qs >= 2.0 * np.pi / L * 3.0) & (qs <= K_FIT)
    slope2 = float(np.polyfit(np.log(qs[m]), np.log(ss[m]), 1)[0])
    return dict(slope2=slope2, s2_q=qs, s2_s=ss)


def configs(quick):
    if quick:
        return [
            dict(tag='annealed', L=96, Nr=96, v=0.5, D=0.002, seed=1),
            dict(tag='annealed', L=96, Nr=96, v=1.0, D=0.002, seed=2),
            dict(tag='weak', L=96, Nr=96, v=1.0, sigma=0.3, seed=3),
            dict(tag='strong', L=96, Nr=96, v=1.0, sigma=2.0, seed=4),
            dict(tag='strong', L=96, Nr=96, v=0.1, sigma=2.0, seed=5),
            dict(tag='strong', L=96, Nr=96, v=0.02, sigma=2.0, seed=6),
        ]
    out = []
    for i, v in enumerate((0.25, 0.5, 1.0, 2.0)):
        out.append(dict(tag='annealed', L=256, Nr=256, v=v, D=0.002, seed=11 + i))
    for i, v in enumerate((0.25, 1.0)):
        out.append(dict(tag='weak', L=256, Nr=256, v=v, sigma=0.3, seed=21 + i))
    for i, v in enumerate((4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01)):
        out.append(dict(tag='strong', L=256, Nr=256, v=v, sigma=2.0, seed=31 + i))
    for i, v in enumerate((1.0, 0.25, 0.05, 0.02)):
        out.append(dict(tag='stronger', L=256, Nr=256, v=v, sigma=4.0, seed=51 + i))
    for i, v in enumerate((1.0, 0.1, 0.02)):
        out.append(dict(tag='strong, second seed', L=256, Nr=256, v=v, sigma=2.0, seed=71 + i))
    # the longest runs first, so that the pool finishes together
    out.sort(key=lambda c: -(c['L'] ** 2) * c['Nr'] / min(c['v'], 1.0) * (1.0 + c.get('sigma', 0.0)))
    return out


def main():
    quick = '--quick' in sys.argv
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(here, 'rim_kinetics-quick-output.txt' if quick else 'rim_kinetics-output.txt')
    cfgs = configs(quick)
    t0 = time.time()
    nproc = min(8, len(cfgs))
    with Pool(processes=nproc) as pool:
        results = pool.map(run, cfgs, chunksize=1)
    lines = []
    p = lines.append
    p('The pattern that the kinetics of a two-dimensional front with long-ranged elasticity leave behind it')
    p('rim_kinetics.py' + (' --quick' if quick else ''))
    p('Units: lattice spacing 1 across the front and along the sweep; kappa = 1, so speeds are in units of kappa.')
    p('The record is fitted to P = B / (q^2 + A^2 k_r^2)^(gamma/2) over q and k_r from three waves in the box to %.1f.' % K_FIT)
    p('A seed needs gamma = 3 - (n_s - 1) = %.3f +/- %.3f and A = 1.' % (3.0 - (NS_MEASURED - 1.0), NS_ERROR))
    p('')

    def row(r):
        c = r['cfg']
        if 'failed' in r:
            return '%-20s L=%3d v=%5.2f  FAILED: %s' % (c['tag'], c['L'], c['v'], r['failed'])
        noise = 'D=%.3f' % c['D'] if c.get('D', 0) > 0 else 'sigma=%.1f' % c['sigma']
        return ('%-20s %-9s L=%3d v=%5.2f | gamma=%5.2f  A=%8.4f  A/v=%7.3f  rms=%.3f dex | '
                'across %6.2f  along %6.2f  ratio %9.3g | one moment %6.2f | drive %6.3f  width %5.2f | '
                'steps %7d  %5.0f s'
                % (c['tag'], noise, c['L'], c['v'], r['gamma'], r['A'], r['A'] / c['v'], r['rms_dex'],
                   r['s_lat'], r['s_rad'], r['ratio'], r['slope2'], r['drive'], r['width'], r['steps'], r['wall']))

    order = ['annealed', 'weak', 'strong', 'strong, second seed', 'stronger']
    heads = {
        'annealed': '1. Known answer: annealed white noise. Exact: gamma = 2 and A = v/kappa, so A/v = 1; one moment -1.',
        'weak': '2. Weak quenched disorder, sigma = 0.3. Perturbation theory: the same record as the annealed front.',
        'strong': '3. Strong quenched disorder, sigma = 2, from a fast front to a front near its threshold.',
        'strong, second seed': '4. The same with a second seed, for the scatter.',
        'stronger': '5. Stronger disorder, sigma = 4.',
    }
    p('Columns: gamma and A of the fit, with its residual; the slope of P across the sweep (at the longest waves along it)')
    p('and along the sweep (at the longest waves across it); the ratio of the power on the two axes at a wavenumber of 0.3;')
    p('the slope of the front\'s spectrum at one moment; the mean drive and the front\'s width.')
    p('')
    for tag in order:
        rs = [r for r in results if r['cfg']['tag'] == tag]
        if not rs:
            continue
        rs.sort(key=lambda r: -r['cfg']['v'])
        p(heads[tag])
        for r in rs:
            p(row(r))
        p('')

    # 6. the two conditions together
    p('6. The two conditions together, over the quenched runs.')
    p('   A seed needs gamma within %.2f +/- 0.10 and A within a factor of 1.05 of 1 at once.' % (3.0 - (NS_MEASURED - 1.0)))
    hits = 0
    nq = 0
    for r in sorted(results, key=lambda r: (r['cfg'].get('sigma', 0), -r['cfg']['v'])):
        c = r['cfg']
        if 'failed' in r or c.get('D', 0) > 0:
            continue
        nq += 1
        flat = abs(r['gamma'] - (3.0 - (NS_MEASURED - 1.0))) <= 0.10
        iso = abs(math.log(r['A'])) <= math.log(1.05)
        if flat and iso:
            hits += 1
        p('   %-20s sigma=%.1f v=%5.2f : gamma %5.2f (%s), A %8.4f (%s), tilt n_s - 1 = %+5.2f, squeeze along the sweep %8.1f'
          % (c['tag'], c['sigma'], c['v'], r['gamma'], 'flat' if flat else 'not flat',
             r['A'], 'same along and across' if iso else 'not the same', 3.0 - r['gamma'], 1.0 / r['A']))
    p('   Runs that meet both: %d of %d.' % (hits, nq))
    p('')

    # 7. the front at one moment near threshold: the drift of q^2 S, the sign of the tilt on a sphere about Earth
    p('7. The front at one moment, for the slow runs under strong disorder: q^2 S(q) against q.')
    p('   A rise toward large q is a blue tilt on the sky, a fall a red one. The measured tilt is %+.3f.' % (NS_MEASURED - 1.0))
    for r in sorted(results, key=lambda r: (r['cfg'].get('sigma', 0), -r['cfg']['v'])):
        c = r['cfg']
        if 'failed' in r or c.get('D', 0) > 0 or c['v'] > 0.051 or c.get('sigma', 0) < 1.0:
            continue
        qs, ss = r['s2_q'], r['s2_s']
        m = (qs >= 2.0 * np.pi / c['L'] * 3.0) & (qs <= K_FIT)
        drift = float(np.polyfit(np.log(qs[m]), np.log(qs[m] ** 2 * ss[m]), 1)[0])
        p('   %-20s sigma=%.1f v=%5.2f : d ln(q^2 S) / d ln q = %+.3f over q = %.3f to %.3f'
          % (c['tag'], c['sigma'], c['v'], drift, qs[m][0], qs[m][-1]))
        p('      q      : ' + ' '.join('%8.4f' % x for x in qs))
        p('      q^2 S  : ' + ' '.join('%8.4f' % x for x in qs ** 2 * ss))
    p('')

    # 8. the binned record of two runs, for the reader who wants the shape
    p('8. The binned record P(q, k_r) of two strong runs (rows: q across the sweep; columns: k_r along it).')
    wants = (1.0, 0.02)
    for want in wants:
        for r in results:
            c = r['cfg']
            if 'failed' in r or c['tag'] != 'strong' or abs(c['v'] - want) > 1e-9:
                continue
            qc, kc, Pb = r['table']
            p('   sigma=%.1f v=%.2f' % (c['sigma'], c['v']))
            p('   k_r:      ' + ' '.join('%9.4f' % x for x in kc))
            for a in range(qc.size):
                if np.isfinite(qc[a]):
                    p('   q=%7.4f ' % qc[a] + ' '.join('%9.3e' % x for x in Pb[a, :]))
    p('')
    p('Wall time %.0f s on %d processes.' % (time.time() - t0, nproc))
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
