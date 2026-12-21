"""Shared helpers for DLC Assignment 1 (CIC-IDS2017).

Only deterministic, data-independent operations live here, so they can be used
before the train/validation/test split without leaking information.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = Path("data/MachineLearningCVE")
PROC_DIR = Path("data/processed")

DAY_NAMES = {
    "Monday-WorkingHours.pcap_ISCX.csv": "Mon",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "Tue",
    "Wednesday-workingHours.pcap_ISCX.csv": "Wed",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "Thu AM",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "Thu PM",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "Fri AM",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "Fri PM PortScan",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "Fri PM DDoS",
}
DAY_ORDER = list(DAY_NAMES.values())


def load_raw(data_dir=DATA_DIR):
    """Load all eight CSV files, strip column names, read numbers as float32
    and add a `day` column with the source session."""
    frames = []
    for fname, day in DAY_NAMES.items():
        path = Path(data_dir) / fname
        cols = pd.read_csv(path, nrows=0, encoding="latin-1").columns
        dtypes = {c: "float32" for c in cols if c.strip() != "Label"}
        df = pd.read_csv(path, dtype=dtypes, encoding="latin-1")
        df.columns = df.columns.str.strip()
        df["day"] = day
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["day"] = pd.Categorical(df["day"], categories=DAY_ORDER)
    return df


def fix_labels(labels: pd.Series) -> pd.Series:
    """Repair the broken dash in the web-attack labels
    ('Web Attack ï¿½ Brute Force' -> 'Web Attack - Brute Force')."""
    return labels.str.replace(r"[^\x00-\x7F]+", "-", regex=True).str.strip()


def feature_columns(df):
    return [c for c in df.columns if c not in ("Label", "day", "y")]


def row_hashes(X: pd.DataFrame) -> np.ndarray:
    """64-bit hash of each feature vector (index ignored)."""
    return pd.util.hash_pandas_object(X, index=False).to_numpy()
