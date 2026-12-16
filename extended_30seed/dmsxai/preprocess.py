"""
Leakage-safe preparation, identical to the submitted pipeline:

1. stratified 80/20 split of the development data (seed 42) BEFORE any
   data-dependent transformation;
2. ordinal encoding of the categorical attributes, fitted on the
   optimisation-training partition only (unknown categories -> -1);
3. numerical attributes kept in their original scale (tree models only);
4. SMOTENC followed by Tomek links on the optimisation-training partition
   only. Validation and external test are never resampled.

The prepared object is cached on disk because SMOTENC + Tomek take minutes.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.under_sampling import TomekLinks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

from .config import CACHE_DIR, DATA_SEED, SMOTENC_K_NEIGHBORS, VALIDATION_SIZE
from .data import load_raw
from .profiling import package_versions


@dataclass
class PreparedData:
    name: str
    feature_names: List[str]
    categorical: List[str]
    X_train: np.ndarray      # balanced optimisation-training partition
    y_train: np.ndarray
    X_val: np.ndarray        # untouched validation partition
    y_val: np.ndarray
    X_test: np.ndarray       # locked external test partition
    y_test: np.ndarray
    encoder: OrdinalEncoder
    meta: Dict = field(default_factory=dict)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def indices(self, features: Sequence[str]) -> np.ndarray:
        lookup = {f: i for i, f in enumerate(self.feature_names)}
        missing = [f for f in features if f not in lookup]
        if missing:
            raise KeyError(f"Unknown features: {missing}")
        return np.asarray([lookup[f] for f in features], dtype=int)

    def mask_to_features(self, mask) -> List[str]:
        mask = np.asarray(mask, dtype=bool)
        return [f for f, m in zip(self.feature_names, mask) if m]

    def features_to_mask(self, features: Sequence[str]) -> np.ndarray:
        mask = np.zeros(self.n_features, dtype=bool)
        mask[self.indices(features)] = True
        return mask

    def frame(self, split: str, features: Sequence[str] | None = None) -> pd.DataFrame:
        X = {"train": self.X_train, "val": self.X_val, "test": self.X_test}[split]
        if features is None:
            return pd.DataFrame(X, columns=self.feature_names)
        # Keep the original column order of the dataset (as in the submitted code).
        ordered = [f for f in self.feature_names if f in set(features)]
        return pd.DataFrame(X[:, self.indices(ordered)], columns=ordered)

    def summary(self) -> pd.DataFrame:
        rows = []
        for split, y in [("train (balanced)", self.y_train), ("validation", self.y_val),
                         ("external test", self.y_test)]:
            rows.append({
                "Partition": split,
                "Samples": len(y),
                "Normal": int((y == 0).sum()),
                "Attack": int((y == 1).sum()),
                "Attack %": round(100 * float(np.mean(y)), 2),
            })
        return pd.DataFrame(rows)


def _cache_path(name: str, seed: int) -> Path:
    return CACHE_DIR / f"{name}_prepared_seed{seed}.joblib"


def prepare_dataset(name: str, seed: int = DATA_SEED, val_size: float = VALIDATION_SIZE,
                    use_cache: bool = True, data_dir: Path | None = None,
                    verbose: bool = True) -> PreparedData:
    cache = _cache_path(name, seed)
    if use_cache and cache.exists():
        data: PreparedData = joblib.load(cache)
        cached_versions = data.meta.get("package_versions", {})
        current = package_versions()
        changed = {k: (cached_versions.get(k), v) for k, v in current.items()
                   if k in ("scikit-learn", "imbalanced-learn", "numpy", "pandas")
                   and cached_versions.get(k) != v}
        if changed:
            warnings.warn(
                f"Cached {name} data were prepared with different package versions "
                f"{changed}. Delete {cache} to rebuild."
            )
        if verbose:
            print(f"Loaded cached {name}: train {data.X_train.shape}, "
                  f"val {data.X_val.shape}, test {data.X_test.shape}")
        return data

    t0 = time.perf_counter()
    X_dev_raw, y_dev, X_test_raw, y_test, categorical, raw_meta = load_raw(name, data_dir)
    features = list(X_dev_raw.columns)

    # 1) split before fitting anything
    X_tr_raw, X_val_raw, y_tr, y_val = train_test_split(
        X_dev_raw, y_dev, test_size=val_size, random_state=seed, stratify=y_dev
    )
    X_tr_raw = X_tr_raw.reset_index(drop=True)
    X_val_raw = X_val_raw.reset_index(drop=True)
    y_tr = y_tr.reset_index(drop=True)
    y_val = y_val.reset_index(drop=True)

    # 2) train-only ordinal encoding
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                             dtype=np.float64)
    encoder.fit(X_tr_raw[categorical])

    def encode(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out[categorical] = encoder.transform(frame[categorical])
        return out.astype(np.float64)

    X_tr = encode(X_tr_raw)
    X_val = encode(X_val_raw)
    X_te = encode(X_test_raw)

    unknown = {
        split: {c: int((frame[c] == -1).sum()) for c in categorical}
        for split, frame in [("validation", X_val), ("test", X_te)]
    }

    # 3) train-only SMOTENC + Tomek links
    cat_idx = [X_tr.columns.get_loc(c) for c in categorical]
    smote = SMOTENC(categorical_features=cat_idx, random_state=seed,
                    sampling_strategy="auto", k_neighbors=SMOTENC_K_NEIGHBORS)
    X_sm, y_sm = smote.fit_resample(X_tr, y_tr)
    X_sm = pd.DataFrame(X_sm, columns=features)
    y_sm = pd.Series(np.asarray(y_sm), name="target")
    X_bal, y_bal = TomekLinks(sampling_strategy="auto").fit_resample(X_sm, y_sm)

    meta = dict(raw_meta)
    meta.update({
        "seed": seed,
        "validation_size": val_size,
        "optimization_train_rows_before_balancing": len(y_tr),
        "class_counts_before_balancing": {int(k): int(v) for k, v in y_tr.value_counts().sort_index().items()},
        "rows_after_smotenc": len(y_sm),
        "rows_after_tomek": len(y_bal),
        "class_counts_after_balancing": {int(k): int(v) for k, v in pd.Series(y_bal).value_counts().sort_index().items()},
        "validation_rows": len(y_val),
        "unknown_categories": unknown,
        "categories_learned": {c: len(cats) for c, cats in zip(categorical, encoder.categories_)},
        "preparation_time_s": time.perf_counter() - t0,
        "package_versions": package_versions(),
    })

    data = PreparedData(
        name=name,
        feature_names=features,
        categorical=list(categorical),
        X_train=np.asarray(X_bal, dtype=np.float64),
        y_train=np.asarray(y_bal, dtype=np.int64),
        X_val=X_val.to_numpy(dtype=np.float64),
        y_val=y_val.to_numpy(dtype=np.int64),
        X_test=X_te.to_numpy(dtype=np.float64),
        y_test=np.asarray(y_test, dtype=np.int64),
        encoder=encoder,
        meta=meta,
    )
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(data, cache)
    if verbose:
        print(f"Prepared {name} in {meta['preparation_time_s']:.1f}s: "
              f"train {data.X_train.shape}, val {data.X_val.shape}, test {data.X_test.shape}")
    return data
