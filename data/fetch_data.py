"""Fetch the public data that the scripts read, from their sources, and check their checksums.

The data are not redistributed here, since their releases state no licence or ask to be fetched from their hosts.
Each file is downloaded once into this folder, under the name the scripts read, and its SHA-256 is compared with the
value in SHA256SUMS. data/README.md names each source.

Usage (from the repository root):  python data/fetch_data.py
"""
import hashlib
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PLIK = ("https://raw.githubusercontent.com/heatherprince/planck-lite-py/"
        "2c0d0f67e59ce781654cf62dd7fb10757b0e60be/data/")
PLA = "https://pla.esac.esa.int/pla/aio/product-action?COSMOLOGY.FILE_ID="
DESI = "https://raw.githubusercontent.com/CobayaSampler/bao_data/b7b8a36e9bccb063081f811f323cada21ab5fbdd/desi_bao_dr2/"
FILES = {
    "plik_lite/cl_cmb_plik_v22.dat": PLIK + "planck2018_plik_lite/cl_cmb_plik_v22.dat",
    "plik_lite/c_matrix_plik_v22.dat": PLIK + "planck2018_plik_lite/c_matrix_plik_v22.dat",
    "plik_lite/blmin.dat": PLIK + "planck2018_plik_lite/blmin.dat",
    "plik_lite/blmax.dat": PLIK + "planck2018_plik_lite/blmax.dat",
    "plik_lite/bweight.dat": PLIK + "planck2018_plik_lite/bweight.dat",
    "plik_lite/Dl_planck2015fit.dat": PLIK + "Dl_planck2015fit.dat",
    "planck_spectra/COM_PowerSpect_CMB-TT-full_R3.01.txt": PLA + "COM_PowerSpect_CMB-TT-full_R3.01.txt",
    "planck_spectra/COM_PowerSpect_CMB-EE-full_R3.01.txt": PLA + "COM_PowerSpect_CMB-EE-full_R3.01.txt",
    "planck_spectra/COM_PowerSpect_CMB-TE-full_R3.01.txt": PLA + "COM_PowerSpect_CMB-TE-full_R3.01.txt",
    "planck_spectra/COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt":
        PLA + "COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt",
    "desi/desi_dr2_mean.txt": DESI + "desi_gaussian_bao_ALL_GCcomb_mean.txt",
    "desi/desi_dr2_cov.txt": DESI + "desi_gaussian_bao_ALL_GCcomb_cov.txt",
}


def sums():
    out = {}
    with open(os.path.join(HERE, "SHA256SUMS"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                h, name = line.split()
                out[name] = h
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    expected = sums()
    ok = True
    for name, url in FILES.items():
        path = os.path.join(HERE, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            print(f"fetching {name}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as r, open(path, "wb") as fh:
                fh.write(r.read())
            time.sleep(2)
        got = sha256(path)
        good = got == expected[name]
        ok &= good
        print(f"{'ok      ' if good else 'MISMATCH'} {name} {got}")
    if not ok:
        sys.exit("a file differs from its recorded checksum; delete it and fetch again")


if __name__ == "__main__":
    main()
