"""
Data shared by the image and text experiments (lives in Shared/).

  fullGeno.pt                 genotype matrix, one row per image (duplicates of each clone)
  keys/{seed}_trainKey.csv    clone-level train split per seed (clone index, or -1)
  keys/{seed}_testKey.csv     clone-level test split per seed (clone index, or -1)
  fullPhenotypes.csv          image-derived traits (LWR, B, G, R, Redness), one row per image,
                              written by Image experiment/03_extract_image_phenotypes.py
"""
import hashlib
import os
import urllib.request

import numpy as np

SHARED_DIR = os.path.dirname(os.path.abspath(__file__))
KEYS_DIR = os.path.join(SHARED_DIR, "keys")
GENO_PATH = os.path.join(SHARED_DIR, "fullGeno.pt")
PHENOTYPES_PATH = os.path.join(SHARED_DIR, "fullPhenotypes.csv")

# Large data files are hosted on Zenodo: https://zenodo.org/records/19360861
ZENODO_FILES_URL = "https://zenodo.org/api/records/19360861/files"
# name -> (md5 checksum, size in bytes), as listed in the Zenodo record
ZENODO_FILES = {
    "fullGeno.pt": ("31d2dbf1ca76af6d8f906fb2de365f9e", 5509772324),
    "fullImages.pt": ("cfbddd08a61c101cee1abebf91e0181c", 1670641195),
}
_verified_paths = set()


def md5_of(path):
    """MD5 hex digest of a file, read in 16 MB blocks."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_download(dest_path, name):
    """Path of a Zenodo data file, downloading it first if it is missing or fails its checksum.

    The download goes to dest_path + ".part" and replaces dest_path only after its MD5 matches
    the Zenodo record. Each path is checked once per process.
    """
    if dest_path in _verified_paths:
        return dest_path
    expected_md5, expected_size = ZENODO_FILES[name]
    if os.path.exists(dest_path):
        if md5_of(dest_path) == expected_md5:
            _verified_paths.add(dest_path)
            return dest_path
        print(f"{name} at {dest_path} does not match the Zenodo checksum; downloading again.")
    else:
        print(f"{name} not found at {dest_path}; downloading from Zenodo ({expected_size / 1e9:.2f} GB).")

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".part"
    next_report = 0.1
    with urllib.request.urlopen(f"{ZENODO_FILES_URL}/{name}/content") as response, open(tmp_path, "wb") as out:
        total = int(response.headers.get("Content-Length") or expected_size)
        done = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            while next_report <= 1.0 and done / total >= next_report:
                print(f"  {name}: {100 * next_report:.0f}%")
                next_report += 0.1

    actual_md5 = md5_of(tmp_path)
    if actual_md5 != expected_md5:
        os.remove(tmp_path)
        raise RuntimeError(f"{name}: downloaded MD5 {actual_md5} does not match {expected_md5}")
    os.replace(tmp_path, dest_path)
    _verified_paths.add(dest_path)
    print(f"{name} saved to {dest_path}")
    return dest_path


def require_geno():
    """Path of fullGeno.pt in Shared/, downloading it from Zenodo if needed."""
    return ensure_download(GENO_PATH, "fullGeno.pt")


def unique_individual_index(geno):
    """Row index of the first row for each unique individual, ordered by clone label (0..n-1).

    NaN is replaced with a sentinel first, because np.unique treats each NaN as unequal.
    """
    _, first_rows = np.unique(np.where(np.isnan(geno), -9, geno), axis=0, return_index=True)
    return first_rows


def unique_individual_genotypes(geno):
    """One row per unique individual, in clone-index order (matches the keys)."""
    return geno[unique_individual_index(geno)]


def clone_labels(geno):
    """Clone label (0..n-1) for every row of geno, matching the keys."""
    _, inverse = np.unique(np.where(np.isnan(geno), -9, geno), axis=0, return_inverse=True)
    return inverse.ravel()


def load_keys(seed):
    """Row-level train and test masks, and the clone label (accession) of every row, for one seed."""
    train_key = np.genfromtxt(os.path.join(KEYS_DIR, f"{seed}_trainKey.csv"), delimiter=",")
    test_key = np.genfromtxt(os.path.join(KEYS_DIR, f"{seed}_testKey.csv"), delimiter=",")
    accession = train_key.copy()
    accession[test_key >= 0] = test_key[test_key >= 0]
    return train_key >= 0, test_key >= 0, accession.astype(int)
