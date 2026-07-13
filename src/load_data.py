"""
Loads the raw credit dataset CSV(s) from data/raw/.
"""

import os
import glob

import pandas as pd


def find_file(raw_dir, filename):
    """
    Locate `filename` anywhere under raw_dir (some Kaggle datasets nest
    files inside an extra sub-folder after unzipping).
    """
    direct_path = os.path.join(raw_dir, filename)
    if os.path.exists(direct_path):
        return direct_path

    matches = glob.glob(os.path.join(raw_dir, "**", filename), recursive=True)
    if matches:
        return matches[0]

    return None


def load_primary(raw_dir, primary_file):
    path = find_file(raw_dir, primary_file)
    if path is None:
        raise FileNotFoundError(
            f"Could not find '{primary_file}' anywhere under '{raw_dir}'. "
            f"Did you run scripts/download_dataset.py first? "
            f"Run `dir {raw_dir}` (Windows) or `ls {raw_dir}` (Mac/Linux) to see what's there."
        )
    print(f"Loading primary file: {path}")
    df = pd.read_csv(path)
    print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def load_secondary(raw_dir, secondary_file):
    """Returns None (with a friendly message) if the secondary file isn't present."""
    if not secondary_file:
        return None
    path = find_file(raw_dir, secondary_file)
    if path is None:
        print(f"Note: secondary file '{secondary_file}' not found — skipping "
              f"any analysis that depends on applicant history.")
        return None
    print(f"Loading secondary file: {path}")
    df = pd.read_csv(path)
    print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df
