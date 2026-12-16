"""
Raw data loading for NSL-KDD and UNSW-NB15.

NSL-KDD   : KDDTrain+ (development) / KDDTest+ (locked external test).
UNSW-NB15 : official partition, 175,341 records (development) and 82,332
            records (locked external test). Several public copies ship the
            two CSV files with swapped names, so roles are resolved by row
            count, never by file name. The resolution is recorded in the
            metadata so it can be reported in the manuscript.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR

# ----------------------------------------------------------------------------
# NSL-KDD
# ----------------------------------------------------------------------------
NSL_FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
NSL_CATEGORICAL = ["protocol_type", "service", "flag"]
NSL_COLUMNS = NSL_FEATURES + ["label", "difficulty"]

# Same mirror as the submitted experiments. The original source is the
# Canadian Institute for Cybersecurity (https://www.unb.ca/cic/datasets/nsl.html).
NSL_URLS = {
    "KDDTrain+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "KDDTest+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}

# ----------------------------------------------------------------------------
# UNSW-NB15
# ----------------------------------------------------------------------------
UNSW_CATEGORICAL = ["proto", "service", "state"]
UNSW_DROP = ["id", "attack_cat"]
UNSW_TARGET = "label"
UNSW_DEV_ROWS = 175_341
UNSW_TEST_ROWS = 82_332
UNSW_FILES = ["UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _binary_target(labels: pd.Series) -> pd.Series:
    return labels.astype(str).str.strip().str.lower().ne("normal").astype(np.int64)


def load_nsl_kdd(data_dir: Path | None = None, download: bool = True):
    """Return X_dev_raw, y_dev, X_test_raw, y_test, categorical, meta."""
    folder = Path(data_dir or DATA_DIR) / "nsl_kdd"
    folder.mkdir(parents=True, exist_ok=True)
    for fname, url in NSL_URLS.items():
        path = folder / fname
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"{path} not found. Place KDDTrain+.txt and KDDTest+.txt in {folder}."
                )
            print(f"Downloading {fname} ...")
            urllib.request.urlretrieve(url, path)

    train = pd.read_csv(folder / "KDDTrain+.txt", header=None, names=NSL_COLUMNS)
    test = pd.read_csv(folder / "KDDTest+.txt", header=None, names=NSL_COLUMNS)
    if train.shape != (125_973, 43) or test.shape != (22_544, 43):
        raise ValueError(f"Unexpected NSL-KDD shapes: {train.shape}, {test.shape}")

    meta = {
        "dataset": "nsl_kdd",
        "dev_file": "KDDTrain+.txt",
        "test_file": "KDDTest+.txt",
        "dev_rows": len(train),
        "test_rows": len(test),
        "dev_sha256": sha256(folder / "KDDTrain+.txt"),
        "test_sha256": sha256(folder / "KDDTest+.txt"),
        "test_attack_types_unseen_in_train": sorted(
            set(test["label"].unique()) - set(train["label"].unique())
        ),
    }
    return (
        train[NSL_FEATURES].copy(),
        _binary_target(train["label"]),
        test[NSL_FEATURES].copy().reset_index(drop=True),
        _binary_target(test["label"]).reset_index(drop=True),
        list(NSL_CATEGORICAL),
        meta,
    )


def load_unsw_nb15(data_dir: Path | None = None):
    """Return X_dev_raw, y_dev, X_test_raw, y_test, categorical, meta."""
    folder = Path(data_dir or DATA_DIR) / "unsw_nb15"
    paths = [folder / f for f in UNSW_FILES]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "UNSW-NB15 CSV files not found: "
            + ", ".join(str(p) for p in missing)
            + "\nDownload the official partition from "
            "https://research.unsw.edu.au/projects/unsw-nb15-dataset "
            f"and place both files in {folder}."
        )
    frames = {p.name: pd.read_csv(p) for p in paths}
    by_rows = {len(df): (name, df) for name, df in frames.items()}
    if set(by_rows) != {UNSW_DEV_ROWS, UNSW_TEST_ROWS}:
        raise ValueError(
            f"Expected partitions with {UNSW_DEV_ROWS} and {UNSW_TEST_ROWS} rows, "
            f"found {sorted(by_rows)}"
        )
    dev_name, dev = by_rows[UNSW_DEV_ROWS]
    test_name, test = by_rows[UNSW_TEST_ROWS]

    dev = dev.drop(columns=UNSW_DROP)
    test = test.drop(columns=UNSW_DROP)
    features = [c for c in dev.columns if c != UNSW_TARGET]
    assert len(features) == 42

    meta = {
        "dataset": "unsw_nb15",
        "dev_file": dev_name,
        "test_file": test_name,
        "dev_rows": len(dev),
        "test_rows": len(test),
        "file_names_swapped": dev_name != "UNSW_NB15_training-set.csv",
        "dev_sha256": sha256(folder / dev_name),
        "test_sha256": sha256(folder / test_name),
    }
    return (
        dev[features].copy().reset_index(drop=True),
        dev[UNSW_TARGET].astype(np.int64).reset_index(drop=True),
        test[features].copy().reset_index(drop=True),
        test[UNSW_TARGET].astype(np.int64).reset_index(drop=True),
        list(UNSW_CATEGORICAL),
        meta,
    )


def load_raw(name: str, data_dir: Path | None = None):
    if name == "nsl_kdd":
        return load_nsl_kdd(data_dir)
    if name == "unsw_nb15":
        return load_unsw_nb15(data_dir)
    raise ValueError(f"Unknown dataset: {name}")
