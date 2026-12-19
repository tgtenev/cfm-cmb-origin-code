# Code for "The Microwave Background and the Galaxies' Acoustic Ruler as One Created Initial State on a Young Cosmic Timeline"

This repository holds the code and the outputs behind the paper by T. G. Tenev, *The Microwave Background and the Galaxies' Acoustic Ruler as One Created Initial State on a Young Cosmic Timeline*.
It is being assembled.
The scripts below cover the fits to the Planck 2018 band powers, the closure radius and Table 5, and the paper's other computations follow before the first release.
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
| `structure_scales.py` | Table 5, the share of a system's binding that its baryons supply, the photons per baryon and the close passages of stars |
| `data/` | `fetch_data.py`, which downloads the public data from their sources, and `SHA256SUMS` (`data/README.md`) |

## Running

```
python -m pip install -r requirements.txt
python data/fetch_data.py
python band_power_fits.py
```

Then any other script. `closure_radius_scan.py` takes about three minutes, `band_power_fits.py` about a minute and a half, and the rest under a minute.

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
| Table 5; the baryons supply 0.16 and 0.13 of a system's binding at 5.36 and 6.6 parts of dark mass; 1.6e9 photons per baryon; a star within 100 AU of a given star once every 3.3e11 yr, and every 1e8 yr at ten times the amplitude | §V.B, Table 5 | `structure_scales.py` |

To follow before the first release: the lensing of the microwave background and the cosmic shear (§IV.D), the times along the trajectory and the atomic clock (§IV.C), the bound from the Lyman-alpha forest on an initialization at rest (§IV.E), the created radiation bath (§§II.B and III.E), the tests of polarization and of the temperature–galaxy correlation (§§III.D and IV.C), and the seen ages (§§II.A and III.D).

## Data

The scripts read public data that are not redistributed here: the Planck 2018 likelihood files in their Plik lite form and four spectra of the Planck Legacy Archive (Planck Collaboration 2020), and the DESI DR2 acoustic distances (DESI Collaboration, Abdul Karim et al. 2025).
`data/fetch_data.py` downloads them from their sources and checks their SHA-256 against `data/SHA256SUMS`; `data/README.md` gives the sources.
`planck_plik_lite.py` is the likelihood reader of release 1.0.6 of the code of the dark-matter papers (doi:10.5281/zenodo.25392931), under the MIT License.

## Disclosure

The scripts were written and run with the AI assistant Claude (Anthropic) under the direction of T. G. Tenev, and every output is checked against the numbers the paper quotes.

## Licences

The code is licensed under the MIT License, in `LICENSE`.
The outputs and the documents are licensed under the Creative Commons Attribution 4.0 International License, in `LICENSE-CC-BY-4.0`.
