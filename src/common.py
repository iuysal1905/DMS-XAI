"""Shared experiment configuration, provenance and data integrity helpers."""
import os, sys, time, platform, hashlib, json, importlib.metadata as im, random, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import psutil
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve, auc
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / 'reference'
CONFIG = {'seed': 42, 'validation_size': 0.2, 'n_particles': 25, 'max_iterations': 40, 'alpha_start': 1.0, 'alpha_end': 0.5, 'min_features': 6, 'max_features': 10, 'performance_weight': 0.92, 'compactness_weight': 0.06, 'target_zone_bonus': 0.015, 'surrogate_estimators': 80, 'surrogate_learning_rate': 0.05}
SEEDS = [42, 7, 17, 29, 53, 67, 79, 97, 113, 131]
ALGORITHMS = ['QBPSO', 'BPSO', 'GA', 'Threshold-GWO']
MODEL_SEED = PROXY_SEED = 42
PACKAGES = {'numpy': '2.3.5', 'pandas': '2.3.3', 'scikit-learn': '1.7.2', 'imbalanced-learn': '0.14.0', 'lightgbm': '4.6.0', 'xgboost': '3.2.0', 'catboost': '1.2.10', 'scipy': '1.16.3'}
SNAPSHOT = Path('development.joblib')

def environment():
    return dict(python=sys.version, platform=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count(), packages={p:im.version(p) for p in PACKAGES}, ram_bytes=psutil.virtual_memory().total, physical_cpus=psutil.cpu_count(logical=False))

def fingerprint(x):
    h=hashlib.sha256()
    h.update(str(list(x.columns) if isinstance(x,pd.DataFrame) else x.name).encode())
    h.update(pd.util.hash_pandas_object(x,index=True).values.tobytes())
    return h.hexdigest()

def build_dms_xai_stacking(seed=42):
    """
    Build the fixed DMS-XAI stacking classifier used in the
    DMS-XAI evaluation.

    Base learners:
      - XGBoost
      - CatBoost
      - LightGBM

    Meta learner:
      - Logistic Regression
    """

    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1
    )

    cat_model = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False
    )

    lgbm_model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1
    )

    meta_model = LogisticRegression(
        max_iter=1000,
        random_state=seed
    )

    stacking_model = StackingClassifier(
        estimators=[
            ("xgb", xgb_model),
            ("cat", cat_model),
            ("lgbm", lgbm_model)
        ],
        final_estimator=meta_model,
        stack_method="predict_proba",
        cv=5,
        n_jobs=-1,
        passthrough=False
    )

    return stacking_model

def downstream_validation(dataset,features):
    xt,yt,xv,yv=DEV[dataset]
    m=build_dms_xai_stacking(seed=MODEL_SEED)
    t0=time.perf_counter(); m.fit(xt.loc[:,features],yt); training_s=time.perf_counter()-t0
    prob=m.predict_proba(xv.loc[:,features])[:,1]
    p,r,t=precision_recall_curve(yv,prob)
    f1=2*p[:-1]*r[:-1]/(p[:-1]+r[:-1]+1e-12)
    threshold=float(t[int(np.nanargmax(f1))]); pred=(prob>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(yv,pred,labels=[0,1]).ravel()
    return dict(val_accuracy=float(accuracy_score(yv,pred)),val_precision=float(precision_score(yv,pred,zero_division=0)),val_recall=float(recall_score(yv,pred,zero_division=0)),val_f1=float(f1_score(yv,pred,zero_division=0)),val_pr_auc=float(auc(r,p)),val_fpr=float(fp/(fp+tn)),val_fnr=float(fn/(fn+tp)),threshold=threshold,stacking_training_s=training_s)


def sha_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write_json(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8')
    tmp.replace(path)


def load_development():
    # Only deserialize snapshots generated locally by prepare.py.
    manifest=json.loads(Path('development.json').read_text(encoding='utf-8'))
    dev=joblib.load(SNAPSHOT)
    assert list(dev)==['NSL-KDD','UNSW-NB15']
    assert {k:[fingerprint(x) for x in v] for k,v in dev.items()}==manifest['fingerprints']
    return dev,manifest

def load_search(dev, dm):
    root=Path('search'); mp=root/'manifest.json'; prior=json.loads(mp.read_text(encoding='utf-8'))
    assert prior['fingerprints']==dm['fingerprints']
    assert prior['config']==CONFIG and prior['seeds']==SEEDS and prior['algorithms']==ALGORITHMS
    records={}; hashes={}
    for ds in dev:
        for a in ALGORITHMS:
            for seed in SEEDS:
                fn=f'{ds}_{a}_{seed}.json'; p=root/fn; row=json.loads(p.read_text(encoding='utf-8'))
                assert (row['dataset'],row['algorithm'],row['seed'])==(ds,a,seed)
                assert len(row['features'])==len(set(row['features']))==row['n_features'] and set(row['features'])<=set(dev[ds][0].columns)
                assert row['candidate_proposals']==CONFIG['n_particles']*CONFIG['max_iterations']
                records[ds,a,seed]=row; hashes[fn]=sha_file(p)
    return prior,records,sha_file(mp),hashes

def load_downstream(search_manifest, search_hashes, dm):
    root=Path('downstream'); m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    assert m['search_manifest_sha256']==search_manifest and m['search_record_sha256']==search_hashes and m['fingerprints']==dm['fingerprints']
    paths=sorted(root.glob('downstream_*.json')); assert len(paths)==80
    for p in paths:
        r=json.loads(p.read_text(encoding='utf-8')); fn=f"{r['dataset']}_{r['algorithm']}_{r['seed']}.json"
        assert p.name=='downstream_'+fn and r['search_record_sha256']==search_hashes[fn]
    return root,{p.name:sha_file(p) for p in sorted(root.iterdir()) if p.is_file() and p.suffix in ('.json','.csv')}
