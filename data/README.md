# The data

The scripts read public data that this repository does not redistribute.
`fetch_data.py` downloads each file from its source into the folder named below and checks it against `SHA256SUMS`, which gives the SHA-256 of every file as it was used.
Git ignores everything in these folders except this README, the fetcher and the checksums.

| Folder | Data | Source |
|---|---|---|
| `plik_lite/` | The Planck 2018 high-multipole likelihood in its foreground-marginalized form, Plik lite version 22: the 613 band powers (`cl_cmb_plik_v22.dat`), their covariance (`c_matrix_plik_v22.dat`), the bins (`blmin.dat`, `blmax.dat`, `bweight.dat`) and the reference spectrum `Dl_planck2015fit.dat`, as the repository planck-lite-py of H. Prince and J. Dunkley, Phys. Rev. D 100, 083502 (2019), distributes them. Planck Collaboration, A&A 641, A5 (2020) | https://github.com/heatherprince/planck-lite-py at commit `2c0d0f67e59ce781654cf62dd7fb10757b0e60be`, folder `data/` |
| `planck_spectra/` | The Planck 2018 temperature and polarization spectra at every multipole (`COM_PowerSpect_CMB-TT-full_R3.01.txt` and its EE and TE companions) and the theory spectrum of the release's best fit (`COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt`) | the Planck Legacy Archive, https://pla.esac.esa.int/, product endpoint `pla/aio/product-action?COSMOLOGY.FILE_ID=<file>` |
| `desi/` | The thirteen acoustic distances of DESI DR2 and their covariance (`desi_dr2_mean.txt`, `desi_dr2_cov.txt`). M. Abdul Karim et al. (DESI Collaboration), Phys. Rev. D 112, 083515 (2025) | https://github.com/CobayaSampler/bao_data at commit `b7b8a36e9bccb063081f811f323cada21ab5fbdd`, folder `desi_bao_dr2/` |
