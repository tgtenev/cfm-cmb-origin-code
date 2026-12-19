# Code for "The Microwave Background and the Galaxies' Acoustic Ruler as One Created Initial State on a Young Cosmic Timeline"

This repository holds the code and the outputs behind the paper by T. G. Tenev, *The Microwave Background and the Galaxies' Acoustic Ruler as One Created Initial State on a Young Cosmic Timeline*.
It is being assembled.
The scripts below cover the fits to the Planck 2018 band powers, the closure radius, the lensing and shear, the atomic clock and Table 5, and the paper's other computations follow before the first release.
Each release will be archived on Zenodo with its own DOI.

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
| `lensing_and_shear.py` | The lensing of the microwave background and the cosmic shear of the standard model and of the paper's model, in the halo model of the dark-matter papers, run on release 1.0.6 of their code |
| `atomic_clock.py` | The two-photon clock that the microwave pattern holds, a three-level atom run faster than the atoms tick, the span of the recombination and the trajectory 6,000 years after its beginning |
| `structure_scales.py` | Table 5, the share of a system's binding that its baryons supply, the photons per baryon and the close passages of stars |
| `data/` | `fetch_data.py`, which downloads the public data from their sources, and `SHA256SUMS` (`data/README.md`) |

## Running

```
python -m pip install -r requirements.txt
python data/fetch_data.py
python band_power_fits.py
```

Then any other script. `closure_radius_scan.py` takes about three minutes, `band_power_fits.py` about a minute and a half, and the rest under a minute.

`lensing_and_shear.py` imports release 1.0.6 of the code of the dark-matter papers (doi:10.5281/zenodo.25392931) unchanged and sets the paper's fit as its background.
It needs a copy of that release, named by the environment variable `CFM_DME_CODE` or placed beside this repository as `cfm-dme-code`.
The copy needs the release's data and its runs `web-model` and `web-model-cosmic`, which the release's run order makes after its runs `base` and `edges`, in about an hour and a half.
The script reads the data from the copy's `data/` unless another folder is given as its argument.

## The paper's results

| Result | Paper | Code |
|---|---|---|
| Plik lite returns the release's chi-squared of 582.6696 at its reference spectrum | §IV.A | `planck_plik_lite.py`; `band_power_fits.py`, part 1 |
| The standard flat model refitted in the same machinery: chi-squared 582.66 on the 613 band powers | §IV.A, Table 2 | `band_power_fits.py`, part 1 |
| The paper's fit, one species of 0.06 eV with the matter share held at 0.304: chi-squared 587.13, 4.47 above the standard model with one free parameter fewer; the computed ruler h r_d = 100.37 Mpc, 0.66 percent below the 101.03 +- 0.28 Mpc of the DESI distances, 2.4 times their error; 583.11 with every species massless | §§IV.A and IV.B, Tables 1 and 2 | `band_power_fits.py`, part 2 |
| The matter share free: chi-squared 582.42 at 0.3229 +- 0.0082; with the DESI distances, 589.34 at 0.3005 +- 0.0038; dark sessile mass over baryons 5.20 +- 0.17 with the held matter share's error counted, and 5.39 +- 0.08 with it free | §§IV.A and IV.B, Table 2 | `band_power_fits.py`, part 2 |
| Helium and deuterium at the fit's baryons under the three tables of nuclear rates that CAMB bundles | §IV.C, Table 3 | `band_power_fits.py`, part 3 |
| The last-scattering surface at z* = 1,089.4, 3.163 Hubble radii away | §§II.B, III.E and IV.C | `band_power_fits.py`, part 4 |
| The multipoles below 30 against the standard model's best fit, and the measured quadrupole at 0.22 of the fit's | §§IV.A and IV.C | `band_power_fits.py`, part 5 |
| Closed shells below 40 Hubble radii outside the one-sided 95 percent range and below 23 outside three standard deviations; the reference radius of 31.6 at a rise of 3.98 | §IV.B, Figure 7 | `closure_radius_scan.py` |
| The lensing of the microwave background at the paper's fit: 0.975 of the measured power of Planck and 0.968 of that of ACT DR6, at chi-squared 9.5 and 15.1 (8.9 and 13.7 with every species massless), against the standard model's 0.973 and 0.965 at the same parameters and 0.998 and 0.992 at its own Planck 2018 fit | §IV.D, Figure 9 | `lensing_and_shear.py` |
| The cosmic shear of KiDS-1000: the standard model at the paper's fit 1.364 times the measured power (chi-squared 314.6), and 1.470 at its own fit; the paper's model 1.562 (374.4) with the systems above 1e13 solar masses at 7.6 times their baryons, and 278.7 against 273.9 with the amplitude fitted; 1.363 (312.6) with the systems at the cosmic proportion; between the two masses of the systems, the shear power changes by 15 percent and the lensing power by 0.2 to 0.3 percent | §IV.D, Figure 9 | `lensing_and_shear.py` |
| The two-photon decay rate of 7.72 +- 0.60 per s that Planck reads from the band powers, against the theoretical 8.2206 per s; a trajectory 25 percent faster than the atoms tick moves the visibility's peak as far as the lower edge of Planck's two-standard-deviation range does; compressed into the surface's seen age of 5.5 yr, the trajectory runs 68,000 times faster and leaves the gas 98 percent ionized at z* and opaque down to a redshift of about 64 | §IV.C | `atomic_clock.py`, parts 1 and 2 |
| The recombination takes 256,000 years along the trajectory, from hydrogen 99 percent ionized to the visibility's late half-peak, and the trajectory to the surface 0.4 Myr; 6,000 years after its beginning the trajectory stands at 1 + z = 10,714 and 29,200 K | §§III.C and IV.C | `atomic_clock.py`, parts 3 and 4 |
| Table 5; the baryons supply 0.16 and 0.13 of a system's binding at 5.36 and 6.6 parts of dark mass; 1.6e9 photons per baryon; a star within 100 AU of a given star once every 3.3e11 yr, and every 1e8 yr at ten times the amplitude | §V.B, Table 5 | `structure_scales.py` |

To follow before the first release: the bound from the Lyman-alpha forest on an initialization at rest (§IV.E), the created radiation bath (§§II.B and III.E), the tests of polarization and of the temperature–galaxy correlation (§§III.D and IV.C), and the seen ages (§§II.A and III.D).

## Data

The scripts read public data that are not redistributed here: the Planck 2018 likelihood files in their Plik lite form and four spectra of the Planck Legacy Archive (Planck Collaboration 2020), and the DESI DR2 acoustic distances (DESI Collaboration, Abdul Karim et al. 2025).
`data/fetch_data.py` downloads them from their sources and checks their SHA-256 against `data/SHA256SUMS`; `data/README.md` gives the sources.
`lensing_and_shear.py` reads the lensing band powers of Planck 2018 and ACT DR6 (Planck Collaboration 2020; Qu et al. 2024) and the KiDS-1000 cosmic shear (Asgari et al. 2021) from the data folder of release 1.0.6 of the code of the dark-matter papers, whose `data/README.md` gives their sources and checksums.
`planck_plik_lite.py` is the likelihood reader of release 1.0.6 of the code of the dark-matter papers (doi:10.5281/zenodo.25392931), under the MIT License.

## Disclosure

The scripts were written and run with the AI assistant Claude (Anthropic) under the direction of T. G. Tenev, and every output is checked against the numbers the paper quotes.

## Licences

The code is licensed under the MIT License, in `LICENSE`.
The outputs and the documents are licensed under the Creative Commons Attribution 4.0 International License, in `LICENSE-CC-BY-4.0`.
