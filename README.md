# Code for "The Microwave Background and the Galaxies' Acoustic Ruler as One Created Initial State on a Young Cosmic Timeline"

This repository holds the code and the outputs behind the paper by T. G. Tenev, *The Microwave Background and the Galaxies' Acoustic Ruler as One Created Initial State on a Young Cosmic Timeline*.
Each script computes one group of the paper's results at the paper's fit, and the public data that the scripts read are fetched from their sources.
Each release is archived on Zenodo with its own DOI.

## Layout

Every script is run from the root of this repository, with Python 3 and the packages of `requirements.txt`.
The opening lines of each script state what it computes, the sections of the paper it supports, its inputs, its command and its run time.
Its output is committed beside it as `<script>-output.txt`, and a run writes it again.
On Windows, `py -3` serves for `python`.

| File | What it computes |
|---|---|
| `planck_plik_lite.py` | The Planck 2018 high-multipole likelihood in its foreground-marginalized form, Plik lite, checked against the release's known answer |
| `common.py` | The paper's background (Sections II.A and IV.A), the thirteen acoustic distances of DESI DR2, CAMB's parameters and the fit that the fits share |
| `band_power_fits.py` | The standard model refitted in the same machinery; the fits on the closed shell with every free-streaming species massless and with one species of 0.06 eV; the light elements; the last-scattering surface and its times; the multipoles below 30 |
| `closure_radius_scan.py` | The band powers fitted with the DESI distances on closed shells from 4 Hubble radii to a flat background, and the radii that the data admit |
| `requirement.py` | The checks of the requirement of a structured initial state: sources that would make the radiation bath after space forms, the bath's geometry, and the stability of a pattern seen without an opaque gas |
| `surface.py` | The last-scattering surface, gas in Saha equilibrium, the ruler of Eq. (4) and the sound at the surface, the peaks, the free-streaming radiation, the arrival delays of Eq. (2), the pattern's drift, the share of the hypersphere beyond Earth's horizon, and a pattern swept from the fluid's depth |
| `rim_kinetics.py` | The pattern that the kinetics of a front with long-ranged elasticity would leave behind it |
| `isw.py` | The temperature-galaxy correlation if the field prescribed for matter not yet reached did not change |
| `lensing_depth.py` | Where the lensing of the microwave background comes from, and how it depends on the distance of its source |
| `atomic_clock.py` | The two-photon clock that the microwave pattern holds, a three-level atom run faster than the atoms tick, the span of the recombination, and the times along the trajectory |
| `phase_bounds.py` | The band powers' bounds on a scatter of the waves' phases and of the ruler across the sky |
| `lensing_and_shear.py` | The lensing of the microwave background and the cosmic shear of the standard model and of the paper's model, in the halo model of the dark-matter papers, run on release 1.0.6 of their code |
| `forest_bound.py`, `forest/` | The bound that the Lyman-alpha forest sets on an initialization at rest: the expansion of the radiation era, a solver of linear perturbations in the conformal Newtonian gauge, and the forest's stand-in |
| `structure_scales.py` | Table 5, the share of a system's binding that its baryons supply, the photons per baryon and the close passages of stars |
| `text_numbers.py` | Numbers of the text that follow from the fit and from the printed lines of `forest_bound.py` and `surface.py`: the optical depth of gas ionized out to z = 7.7, the causal horizon at the surface, the curvature perturbation at a wavelength of 1 pc and the tensor power of the rapid expansion |
| `data/` | `fetch_data.py`, which downloads the public data from their sources, and `SHA256SUMS` (`data/README.md`) |

## Running

```
python -m pip install -r requirements.txt
python data/fetch_data.py
python band_power_fits.py
```

Then any other script.
`rim_kinetics.py` takes about 50 minutes on eight processes, `phase_bounds.py` about ten minutes, `closure_radius_scan.py` and `forest_bound.py` a few minutes each, `band_power_fits.py` about a minute and a half, and the rest under a minute.

`lensing_and_shear.py` imports release 1.0.6 of the code of the dark-matter papers (doi:10.5281/zenodo.24533732) unchanged and sets the paper's fit as its background.
It needs a copy of that release, named by the environment variable `CFM_DME_CODE` or placed beside this repository as `cfm-dme-code`.
The copy needs the release's data and its runs `web-model` and `web-model-cosmic`, which the release's run order makes after its runs `base` and `edges`, in about an hour and a half.
The script reads the data from the copy's `data/` unless another folder is given as its argument.

## The paper's results

| Result | Paper | Code |
|---|---|---|
| Starlight of 6,000 years is 6e-7 of the extragalactic light; a bath released in proportion to the expansion rate would stand at 3.85 K at z = 2.69, against the 10.5 K that carbon monoxide measures; light laid only near the nucleation pole would reach 1e-7 to 1.7e-7 of an absorber's sky and leave carbon monoxide at about 0.35 K; only an isotropic bath gives a cluster's signal its null near 217 GHz | §II.B | `requirement.py`, parts 1 and 2 |
| Without an opaque gas, a pattern on the creation front would keep a coherence of 0.64 at multipole 1,100 across the five years between WMAP and Planck | §II.B | `requirement.py`, part 3 |
| The causal horizon at the last-scattering surface subtends 1.16 degrees in radius and 2.32 degrees across | §II.B | `text_numbers.py`, part 2 |
| Light laid at the surface's distance and aimed at Earth arrives 0.65 day after closure for a lead of 3.9e-14 and 45 years for 1e-9, and within one day for a lead below 6e-14; the ruler is 441,000 light-years long at the surface, sound covers 6e-6 of it in the seen age and 1 percent in 10,000 years, and free streaming in the seen age builds a quadrupole of order 1e-8 | §II.B | `surface.py`, parts 3 and 6 |
| The share of the hypersphere beyond Earth's horizon of 3.23 Hubble radii, 99.98 percent at a closure radius of 31.6 Hubble radii and 99.94 percent at 23; half circumferences of 99 and 72 Hubble radii | §§III.B and IV.C | `surface.py`, part 7 |
| A front with long-ranged elasticity driven through disorder leaves a pattern falling as k^-2.0 to k^-2.4, against the k^-3.03 that the fit needs; a pattern at rest in the fluid's depth would show about 2e4 times more power along the line of sight than across it at z = 0.38 to 0.61 | §III.C | `rim_kinetics.py`; `surface.py`, part 8 |
| Without the rate of change of the field prescribed for matter not yet reached, the temperature-galaxy correlation would fall to 0.47 to 0.54 of its standard amplitude over five samples of galaxies, while four measured amplitudes lie 1.25 to 3.36 standard deviations above their mean | §III.D | `isw.py` |
| About half of the lensing power at L = 200 comes from beyond z = 2.3 and 9 percent from beyond z = 10; a source 0.1 Hubble radii nearer than the surface changes the lensing amplitude by 3 percent | §III.D | `lensing_depth.py` |
| The times along the trajectory: 100 and 180 Myr at z = 30 and 20; the Bullet Cluster's redshift of 0.296 at 10.33 Gyr, seen at an age of 4,630 years in which galaxies at 1,000 to 3,000 km/s cross 4.7 to 14 pc; 1 + z = 10,714 and 29,200 K 6,000 years after the beginning | §§III.C and III.D | `atomic_clock.py`, part 4 |
| The surface at z* = 1,089.4, 3.163 Hubble radii away, at 2,972 K with an ionized share of 0.130 against 0.0037 in Saha equilibrium; half of the light scattered last beyond z = 1,062, the central 68 percent between 960 and 1,145, a thickness of 38 Mpc; a photon there scatters once every 4.9e4 years and the recombination time is 1,600 years; gas in Saha equilibrium would leave the sound horizon 9.9 to 10.9 percent short | §III.E | `surface.py`, parts 1 and 2; `band_power_fits.py`, part 4 |
| Plik lite returns the release's chi-squared of 582.6696 at its reference spectrum | §IV.A | `planck_plik_lite.py`; `band_power_fits.py`, part 1 |
| The standard flat model refitted in the same machinery: chi-squared 582.66 on the 613 band powers, 383.8 on the 398 of the polarization | §IV.A, Table 2 | `band_power_fits.py`, part 1 |
| The paper's fit, one species of 0.06 eV with the matter share held at 0.304: chi-squared 587.13, 4.47 above the standard model with one free parameter fewer, and 383.0 on the polarization; the computed ruler h r_d = 100.37 Mpc, 0.66 percent below the 101.03 +- 0.28 Mpc of the DESI distances, 2.4 times their error; 583.11 with every species massless | §§IV.A and IV.B, Tables 1 and 2 | `band_power_fits.py`, part 2 |
| The matter share free: chi-squared 582.42 at 0.3229 +- 0.0082; with the DESI distances, 589.34 at 0.3005 +- 0.0038; dark sessile mass over baryons 5.20 +- 0.17 with the held matter share's error counted, and 5.39 +- 0.08 with it free | §§IV.A and IV.B, Table 2 | `band_power_fits.py`, part 2 |
| Gas whose hydrogen and helium are fully ionized out to z = 7.7 has an optical depth of 0.058, and 0.055 with its helium singly ionized above z = 3.5 | §IV.A | `text_numbers.py`, part 1 |
| Eq. (4) gives a ruler of 166.1 Mpc for light alone, which the gas's inertia shortens by 11.1 percent to 147.6 Mpc | §IV.B | `surface.py`, part 3 |
| Closed shells below 40 Hubble radii outside the one-sided 95 percent range and below 23 outside three standard deviations; the reference radius of 31.6 at a rise of 3.98 | §IV.B, Figure 7 | `closure_radius_scan.py` |
| The peaks of the lensed power at the fit: temperature at multipoles 220, 536, 813, 1,127, 1,422, 1,726 and 2,011, polarization at 140, 395, 688, 990, 1,298, 1,607 and 1,919 | §IV.C | `surface.py`, part 4 |
| The band powers bound a scatter of the waves' phases across the sky below 0.091 rad, 1.4 percent of a cycle, and a scatter of the ruler below 1.2 percent, 1.7 Mpc of the sound horizon of 145.0 Mpc at the surface, at 95 percent, a rise of 3.84 in chi-squared; a preference for some scatter, by a chi-squared of 6.0 and 10.1, falls below 1.5 when the lensing power is raised by a tenth | §§II.B and IV.C, Figure 8 | `phase_bounds.py` |
| Helium and deuterium at the fit's baryons under the three tables of nuclear rates that CAMB bundles | §IV.C, Table 3 | `band_power_fits.py`, part 3 |
| Without free-streaming radiation the acoustic angle is 12.6 percent wide; three species at the standard ratio hold 0.691 of the photons' energy, which gravitational waves would hold at 0.91 of the photons' temperature | §IV.C | `surface.py`, part 5; `band_power_fits.py`, part 2 |
| The pattern at multipole 1,100 moves by 1.2e-6 in 50 years and 1.5e-4 in 6,000 years as Earth's present advances | §IV.C | `surface.py`, part 6 |
| The two-photon decay rate of 7.72 +- 0.60 per s that Planck reads from the band powers, against the theoretical 8.2206 per s; a trajectory 25 percent faster than the atoms tick moves the visibility's peak as far as the lower edge of Planck's two-standard-deviation range does; compressed into the surface's seen age of 5.5 yr, the trajectory runs 68,000 times faster and leaves the gas 98 percent ionized at z* and opaque down to a redshift of about 64; the recombination takes 256,000 years and the trajectory to the surface 0.4 Myr | §IV.C | `atomic_clock.py`, parts 1 to 3 |
| The multipoles below 30 against the standard model's best fit, and the measured quadrupole at 0.22 of the fit's | §§IV.A and IV.C | `band_power_fits.py`, part 5 |
| The lensing of the microwave background at the paper's fit: 0.975 of the measured power of Planck and 0.968 of that of ACT DR6, at chi-squared 9.5 and 15.1 (8.9 and 13.7 with every species massless), against the standard model's 0.973 and 0.965 at the same parameters and 0.998 and 0.992 at its own Planck 2018 fit; the measured amplitudes' 1-sigma errors, 2.60 percent on Planck's 9 band powers, 2.53 percent on ACT's 10 and 5.7 percent on the 225 points of KiDS-1000, and the ranges that Figure 9 draws | §IV.D, Figure 9 | `lensing_and_shear.py` |
| The cosmic shear of KiDS-1000: the standard model at the paper's fit 1.364 times the measured power (chi-squared 314.6), and 1.470 at its own fit; the paper's model 1.562 (374.4) with the systems above 1e13 solar masses at 7.6 times their baryons, and 278.7 against 273.9 with the amplitude fitted; 1.363 (312.6) with the systems at the cosmic proportion; between the two masses of the systems, the shear power changes by 15 percent and the lensing power by 0.2 to 0.3 percent | §IV.D, Figure 9 | `lensing_and_shear.py` |
| Contents initialized at rest must be initialized no later than 23.9 days, with the whole curvature perturbation in the initialization's timing, to 80.4 days, with all of it in the empty-shell expansion's e-fold count, after the expansion's extrapolated beginning, so that the excess of the forest's stand-in stays within the 64.6 percent that the well-measured scales admit; the empty-shell expansion then runs at least 1.10e11 to 3.3e10 times today's rate, and the light's amplitude at multipole 2,500 departs from the reference solution's by 0.03 percent at most | §IV.E | `forest_bound.py` |
| At those least rates the rapid expansion leaves a tensor power of 7.7e-101 to 8.7e-100, as General Relativity gives it, and a ratio of tensor to scalar power of 0.003 or 0.036 would need 9.4e54 or 3.3e55 times today's rate | §V.A | `text_numbers.py`, part 4 |
| Table 5; the baryons supply 0.16 and 0.13 of a system's binding at 5.36 and 6.6 parts of dark mass; 1.6e9 photons per baryon; a star within 100 AU of a given star once every 3.3e11 yr, and every 1e8 yr at ten times the amplitude | §V.B, Table 5 | `structure_scales.py` |
| The curvature perturbation per logarithmic interval at a wavelength of 1 pc: 4.6e-5 for exact scale invariance, 3.5e-5 for the fitted tilt and 0.52 for a tilt of one unit toward small scales | §V.B | `text_numbers.py`, part 3 |

## Data

The scripts read public data that are not redistributed here: the Planck 2018 likelihood files in their Plik lite form and four spectra of the Planck Legacy Archive (Planck Collaboration 2020), and the DESI DR2 acoustic distances (DESI Collaboration, Abdul Karim et al. 2025).
`data/fetch_data.py` downloads them from their sources and checks their SHA-256 against `data/SHA256SUMS`; `data/README.md` gives the sources.
`lensing_and_shear.py` reads the lensing band powers of Planck 2018 and ACT DR6 (Planck Collaboration 2020; Qu et al. 2024) and the KiDS-1000 cosmic shear (Asgari et al. 2021) from the data folder of release 1.0.6 of the code of the dark-matter papers, whose `data/README.md` gives their sources and checksums.
`planck_plik_lite.py` is the likelihood reader of release 1.0.6 of the code of the dark-matter papers (doi:10.5281/zenodo.24533732), under the MIT License.
Three scripts take published values as their inputs: `isw.py` the measured amplitudes of the temperature-galaxy correlation (Giannantonio et al. 2012; Planck Collaboration 2016b; Stolzner et al. 2018), `atomic_clock.py` the two-photon rate that Planck reads (Planck Collaboration 2016a), and `forest/proxy.py` the bound of Garcia-Gallego et al. (2026, arXiv:2603.04401) on a white-noise component in the Lyman-alpha flux power of Irsic et al. (2024).

## Disclosure

The scripts were written and run with the AI assistant Claude (Anthropic) under the direction of T. G. Tenev, and every output is checked against the numbers the paper quotes.

## Licences

The code is licensed under the MIT License, in `LICENSE`.
The outputs and the documents are licensed under the Creative Commons Attribution 4.0 International License, in `LICENSE-CC-BY-4.0`.
