r"""The lensing of the microwave background and the cosmic shear at the paper's fit (Section IV.D, Figure 9).

What it computes. The lensing power of the microwave background against the lensing band powers of Planck 2018 (9
bins) and ACT DR6 (10 bins), and the cosmic shear against the 225 points of KiDS-1000, for the standard model at the
paper's fit and for the paper's model, in the halo model of the dark-matter papers (Tenev 2026b, section 4.2 and
Appendix A). For each data set it gives the predicted power over the measured power, the inverse of the amplitude
fitted to the data, with the chi^2 at unit amplitude, and for the shear also the chi^2 with the amplitude fitted.

The machinery is release 1.0.6 of the code of the dark-matter papers (doi:10.5281/zenodo.24533732), imported
unchanged: its CAMB template of the matter power with HMcode-2020 (lensing_common.Template), its Limber grids and
likelihoods (samples.Web) and its halo model (halo_model.Model and WebGrid), with the baryons outside bodies on the
capped pattern of the dark sessile mass (web_bodies.capped_baryons), as in that release's model of the web. The release
computes on the Planck 2018 background. This script sets the background's constants to the paper's fit before the
release's modules read them, so that the standard power, the distances, the lensing kernels, the baryons' share and the
pattern's cap are those of the fit. The halo model's tables and the ambient field at its fixed point stay those of the
release's runs on the Planck 2018 background: the model's power is the standard power at the fit times the tables'
ratio of the model's power to the standard power at each wavenumber and redshift (halo_model.WebGrid.power). The
release's machinery is flat, and so is the background here, where the paper's closed shell has Omega_K = -0.001.

Two runs of the release hold the systems above the mass threshold of 1e13 solar masses: web-model at 7.6 times their
baryons, the mass fitted to the groups' stacked lensing and the clusters' X-ray profiles (Tenev 2026b, section 5.1),
and web-model-cosmic at the cosmic proportion. Three backgrounds are computed, each in a process of its own, since the
release's modules read the background when they are imported:
    planck2018   the release's own background, the standard model's Planck 2018 fit, and the known answer: the
                 statistics that the runs store in their stage 5, and the shear's chi^2 with the amplitude fitted that
                 the release's web/shear_fitted_amplitude-results.txt gives;
    massless     the fit on the closed shell with every free-streaming species massless (band_power_fits-output.txt, part 2);
    paper        the paper's fit, one species of 0.06 eV (band_power_fits-output.txt, part 2).

Inputs: a copy of release 1.0.6, named by the environment variable CFM_DME_CODE or found beside this repository as
../cfm-dme-code, with its runs web-model and web-model-cosmic, which its run order makes after its runs base and edges
(its README, about an hour and a half in all); and the release's data, in the copy's data/ (its data/README.md) unless
another folder is given as the first argument: planck2018-lensing/, act-dr6/v1.2/ and kids1000/xipm_k1000.fits.
Output: lensing_and_shear-output.txt.
Command, from the repository root (under a minute):  python lensing_and_shear.py [data folder of the release]
Needs numpy, scipy, astropy and CAMB (2.0.5 used).
"""
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DME = os.path.abspath(os.environ.get('CFM_DME_CODE', os.path.join(os.path.dirname(HERE), 'cfm-dme-code')))
OUTFILE = os.path.join(HERE, 'lensing_and_shear-output.txt')

# the fits on the closed shell with the matter share held at 0.304 (band_power_fits-output.txt, part 2)
FITS = {'massless': dict(h=0.68077, ombh2=0.02249, ns=0.96795, logA=3.05018, tau=0.05896, mnu=0.0),
        'paper': dict(h=0.68004, ombh2=0.02256, ns=0.97020, logA=3.05029, tau=0.06014, mnu=0.06)}
OM = 0.304
BACKGROUNDS = (('planck2018', "the release's own background, the standard model's Planck 2018 fit (the known answer)"),
               ('massless', 'the fit with every free-streaming species massless'),
               ('paper', "the paper's fit, one free-streaming species of 0.06 eV"))
RUNS = (('web-model', 'the systems above 1e13 solar masses at 7.6 times their baryons'),
        ('web-model-cosmic', 'the systems above 1e13 solar masses at the cosmic proportion'))
ROWS = (('standard', 'the standard model'),
        ('std-bodies', 'standard halos for every body'),
        ('gal13:none', "the paper's model: the bodies below 1e13 solar masses boosted, no boost in the systems"))
STAGES = ('stage1.npz', 'stage2.npz', 'stage3_tables.npz', 'stage4.json', 'stage5.json')
# the shear's chi^2 with the amplitude fitted on the release's background (web/shear_fitted_amplitude-results.txt)
KNOWN_FITTED = {('web-model', 'standard'): 274.59, ('web-model', 'std-bodies'): 273.716,
                ('web-model', 'gal13:none'): 279.533, ('web-model-cosmic', 'gal13:none'): 272.673}


def exact(web, Ps):
    """The shear's chi^2 at unit amplitude and at the amplitude fitted to the data. The inverse of the survey's
    covariance is symmetric only to rounding, so the amplitude that minimizes chi^2 averages its two products."""
    v = web.sm.vector(Ps)
    d, W = web.d, web.Cinv
    a = (float(v @ W @ d) + float(d @ W @ v)) / (2.0 * float(v @ W @ v))
    r, r1 = d - a * v, d - v
    return dict(chi1=float(r1 @ W @ r1), best=float(r @ W @ r), sig=1.0 / math.sqrt(float(v @ W @ v)))


def child(background, data):
    """One background: the release's modules read it on import, so each background has a process of its own."""
    sys.stdout.reconfigure(encoding='utf-8')
    sys.argv = [sys.argv[0], data]                      # the release's modules take the data folder from argv[1]
    os.environ['RUN_NAME'] = RUNS[0][0]
    for k in ('SESSILE_CAP', 'DRIVE', 'SYSTEMS', 'BARYONS_OUTSIDE'):
        os.environ.pop(k, None)                         # the release's model of record
    sys.path.insert(0, os.path.join(DME, 'web'))
    sys.path.insert(0, os.path.join(DME, 'common'))
    import planck2018_background as bg
    if background != 'planck2018':
        f = FITS[background]
        h = f['h']
        bg.P18 = dict(H0=100.0 * h, ombh2=f['ombh2'], omch2=OM * h * h - f['ombh2'] - f['mnu'] / 93.14, mnu=f['mnu'])
        bg.H_P18, bg.OB_P18, bg.OM_P18 = h, f['ombh2'] / h ** 2, OM
    import lensing_common as lens
    if background != 'planck2018':
        lens.P18.clear()
        lens.P18.update(bg.P18, tau=f['tau'], ln10As=f['logA'], ns=f['ns'])
        assert abs(lens.OM_MODEL - OM) < 1e-12 and abs(lens.OB_MODEL - bg.OB_P18) < 1e-12, (lens.OM_MODEL, lens.OB_MODEL)
    import numpy as np
    import web_bodies as wb
    import halo_model as hm
    import samples as smp
    lc = wb.lc
    wb.capped_baryons()
    p = lens.P18
    species = f"one species of {p['mnu']:g} eV" if p['mnu'] > 0 else 'every species massless'
    print(f"   H0 {p['H0']:.3f} km/s/Mpc, ombh2 {p['ombh2']:.5f}, omch2 {p['omch2']:.5f}, {species}, ns {p['ns']:.5f}, "
          f"ln(1e10 A_s) {p['ln10As']:.5f}, tau {p['tau']:.5f}; matter share {lc.OM:.4f}, baryon share {lc.OB:.5f}, flat")
    web = smp.Web()
    print(f'   the standard power: sigma8 {web.tpl.sigma8:.4f}, matter share {web.tpl.om:.4f}')
    print(f"   {'':<88} {'Planck':>7} {'chi2':>6} {'ACT':>7} {'chi2':>6} {'shear':>7} {'chi2':>7} {'fitted':>7}")
    out, dev, devf = {}, 0.0, 0.0
    for run, what in RUNS:
        hm.use_run(run)
        for s in STAGES:
            if not os.path.exists(os.path.join(hm.CK, s)):
                raise SystemExit(f'{os.path.join(hm.CK, s)} is missing: make the run {run} by the run order of the release')
        with open(os.path.join(hm.CK, 'stage4.json'), encoding='utf-8') as fh:
            s4 = json.load(fh)
        with open(os.path.join(hm.CK, 'stage5.json'), encoding='utf-8') as fh:
            s5 = json.load(fh)
        wg = hm.WebGrid(web, hm.Model())
        print(f'   {what} (the run {run}):')
        out[run] = {}
        for var, label in ROWS:
            if var == 'standard':
                Pc, Ps, rec = web.Pz, web.Ps, s5['record']['LCDM']
            else:
                key = f'{var}|{hm.KEY}'
                Pc, Ps = wg.power(var, np.array(s4['fixed'][key]['e']), hm.A_REC)
                rec = s5['fixed'][key]
            st = web.stats(Pc, Ps)
            x = exact(web, Ps)
            r = dict(pl=1.0 / st['pl_alpha'], pl_chi2=st['pl_chi2'], act=1.0 / st['act_alpha'], act_chi2=st['act_chi2'],
                     sh=1.0 / st['sh_alpha'], sh_chi2=x['chi1'], sh_fit=x['best'],
                     # the amplitudes (data = amplitude x model), their 1-sigma errors and the sizes of the data
                     pl_a=st['pl_alpha'], pl_sig=st['pl_err'], act_a=st['act_alpha'], act_sig=st['act_err'],
                     sh_a=st['sh_alpha'], sh_sig=x['sig'], n_pl=int(web.pl.data.size), n_act=int(web.act.data.size),
                     n_sh=int(web.d.size))
            out[run][var] = r
            print(f"      {label:<85} {r['pl']:7.4f} {r['pl_chi2']:6.2f} {r['act']:7.4f} {r['act_chi2']:6.2f} {r['sh']:7.4f} "
                  f"{r['sh_chi2']:7.2f} {r['sh_fit']:7.2f}")
            if background == 'planck2018':
                for k in ('pl_alpha', 'pl_chi2', 'act_alpha', 'act_chi2', 'sh_alpha', 'sh_chi2'):
                    dev = max(dev, abs(st[k] - rec[k]) / abs(rec[k]))
                if (run, var) in KNOWN_FITTED:
                    devf = max(devf, abs(x['best'] - KNOWN_FITTED[(run, var)]))
    if background == 'planck2018':
        print(f"   known answer: the largest relative difference from the runs' stored statistics is {dev:.1e}; "
              f"the shear's chi^2 with the amplitude fitted differs from the release's by at most {devf:.3f}")
    print('   columns: predicted over measured power for Planck and ACT, with chi^2 at unit amplitude; the same for the shear, '
          'with chi^2 at unit amplitude and with the amplitude fitted')
    print('RESULT ' + json.dumps(out))


def release_note():
    """The newest release that the copy's README names."""
    try:
        with open(os.path.join(DME, 'README.md'), encoding='utf-8') as fh:
            text = fh.read()
    except OSError:
        raise SystemExit(f'no copy of release 1.0.6 of the code of the dark-matter papers at {DME}: set CFM_DME_CODE')
    import re
    found = sorted({tuple(int(x) for x in m.groups()) for m in re.finditer(r'Release (\d+)\.(\d+)\.(\d+)', text)})
    return '.'.join(str(x) for x in found[-1]) if found else 'none named'


def main():
    sys.path.insert(0, HERE)
    import common as cm
    P = cm.Output(OUTFILE)
    data = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DME, 'data')
    P('The lensing of the microwave background and the cosmic shear in the halo model of the dark-matter papers (lensing_and_shear.py)')
    P(f"   the machinery: a copy of the code of the dark-matter papers whose README names release {release_note()} as its newest")
    res = {}
    for i, (name, title) in enumerate(BACKGROUNDS, 1):
        P('')
        P(f'{i}. {title}')
        proc = subprocess.run([sys.executable, '-I', '-B', os.path.abspath(__file__), '--background', name, os.path.abspath(data)],
                              capture_output=True, text=True, encoding='utf-8')
        for ln in proc.stdout.splitlines():
            if ln.startswith('RESULT '):
                res[name] = json.loads(ln[len('RESULT '):])
            else:
                P(ln)
        if proc.returncode != 0:
            P(proc.stderr)
            raise SystemExit(f'the background {name} failed')

    pk, ml, pl = res['paper'], res['massless'], res['planck2018']
    std, mod, ide = pk['web-model']['standard'], pk['web-model']['gal13:none'], pk['web-model']['std-bodies']
    cos = pk['web-model-cosmic']['gal13:none']
    P('')
    P('4. The numbers of Section IV.D and Figure 9 that the halo model computes')
    P(f"   lensing of the microwave background, predicted over measured power: the standard model {std['pl']:.3f} (Planck) and "
      f"{std['act']:.3f} (ACT), short by {1 - std['pl']:.1%} and {1 - std['act']:.1%}, chi^2 {std['pl_chi2']:.1f} and {std['act_chi2']:.1f}; "
      f"the paper's model {mod['pl']:.3f} and {mod['act']:.3f}, short by {1 - mod['pl']:.1%} and {1 - mod['act']:.1%}, "
      f"chi^2 {mod['pl_chi2']:.1f} and {mod['act_chi2']:.1f}")
    P(f"   the measured amplitudes' 1-sigma errors, from the data's covariances: Planck {std['pl_sig'] / std['pl_a']:.2%} on "
      f"{std['n_pl']} band powers, ACT {std['act_sig'] / std['act_a']:.2%} on {std['n_act']}, the shear "
      f"{std['sh_sig'] / std['sh_a']:.2%} (the standard model) and {mod['sh_sig'] / mod['sh_a']:.2%} (the paper's model) on "
      f"{std['n_sh']} points")
    P('   predicted over measured, with the range that each measurement allows at 1 sigma (Figure 9):')
    for label, r in (('the standard model', std), ("the paper's model", mod)):
        cells = []
        for key, name in (('pl', 'Planck'), ('act', 'ACT'), ('sh', 'shear')):
            a, s = r[key + '_a'], r[key + '_sig']
            cells.append(f"{name} {1.0 / a:.4f} ({1.0 / (a + s):.4f} to {1.0 / (a - s):.4f})")
        P(f"      {label:<20} " + '   '.join(cells))
    m0 = ml['web-model']['gal13:none']
    P(f"   the paper's model with every species massless: lensing chi^2 {m0['pl_chi2']:.1f} (Planck) and {m0['act_chi2']:.1f} (ACT)")
    p0 = pl['web-model']['standard']
    P(f"   the standard model at its own Planck 2018 fit: lensing {p0['pl']:.3f} (Planck) and {p0['act']:.3f} (ACT); shear {p0['sh']:.3f} times the data")
    P(f"   cosmic shear: the standard model {std['sh']:.3f} times the measured power (chi^2 {std['sh_chi2']:.1f}), "
      f"{math.sqrt(std['sh']) - 1:.1%} in amplitude; the paper's model {mod['sh']:.3f} (chi^2 {mod['sh_chi2']:.1f})")
    P(f"   the paper's model over the standard model: {mod['sh'] - std['sh']:.3f} of the measured power, {mod['sh'] / std['sh'] - 1:.1%} more power, "
      f"{math.sqrt(mod['sh'] / std['sh']) - 1:.1%} in amplitude; the standard model shares {(std['sh'] - 1) / (mod['sh'] - 1):.3f} of the "
      f"paper's model's excess over the data; chi^2 {mod['sh_chi2'] - std['sh_chi2']:+.1f}")
    P(f"   with the amplitude fitted: {mod['sh_fit']:.1f} against {std['sh_fit']:.1f}, a difference of {mod['sh_fit'] - std['sh_fit']:+.1f}")
    P(f"   standard halos for every body: shear {ide['sh']:.3f} times the data (chi^2 {ide['sh_chi2']:.1f}), "
      f"{ide['sh'] - std['sh']:+.3f} of the measured power from the standard model's")
    P(f"   the systems at the cosmic proportion: shear {cos['sh']:.3f} against the standard model's {std['sh']:.3f} "
      f"(chi^2 {cos['sh_chi2']:.1f} against {std['sh_chi2']:.1f}; with the amplitude fitted {cos['sh_fit']:.1f} against {std['sh_fit']:.1f})")
    P(f"   the systems at 7.6 times their baryons over the cosmic proportion: shear power {mod['sh'] / cos['sh'] - 1:+.1%}, "
      f"lensing power {mod['pl'] / cos['pl'] - 1:+.2%} (Planck) and {mod['act'] / cos['act'] - 1:+.2%} (ACT)")
    P('')
    P(f'total time {P.elapsed():.0f} s')


if __name__ == '__main__':
    if '--background' in sys.argv:
        i = sys.argv.index('--background')
        child(sys.argv[i + 1], sys.argv[i + 2])
    else:
        main()
