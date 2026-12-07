"""Synthetic optimizer and portable inference smoke test (no benchmark data)."""
import os,sys,tempfile,subprocess,shutil
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'edge')]
import numpy as np,pandas as pd
from sklearn.datasets import make_classification
from search import AuditedQBPSO,compare_search
from common import build_dms_xai_stacking
from export_edge import write_model,write_data
X,y=make_classification(n_samples=240,n_features=12,n_informative=6,random_state=42)
X=pd.DataFrame(X,columns=[f'f{i}' for i in range(12)]); y=pd.Series(y)
for method in ['QBPSO','BPSO','GA','Threshold-GWO']:
    ev=AuditedQBPSO(X.iloc[:160],y.iloc[:160],X.iloc[160:],y.iloc[160:],n_particles=5,max_iter=3,random_state=42,surrogate_estimators=4)
    if method=='QBPSO': ev.optimize(X.columns,verbose=False); mask=ev.best_mask_
    else: mask,*_=compare_search(method,ev)
    assert ev.attempts==15 and mask.sum()>=6
m=build_dms_xai_stacking(); m.set_params(n_jobs=1,xgb__n_jobs=1,cat__thread_count=1,lgbm__n_jobs=1)
if '--runtime-only' in sys.argv:
    # Synthetic export fixture, independent of the sklearn stacking CV API.
    # This fixture is not used in the scientific experiments.
    from types import SimpleNamespace
    from sklearn.linear_model import LogisticRegression
    from sklearn.base import clone
    estimators={name:clone(est).fit(X.iloc[:160],y.iloc[:160]) for name,est in m.estimators}
    probs=lambda data: np.column_stack([est.predict_proba(data)[:,1] for est in estimators.values()])
    meta=LogisticRegression(max_iter=1000,random_state=42).fit(probs(X.iloc[:160]),y.iloc[:160])
    m=SimpleNamespace(named_estimators_=estimators,classes_=np.array([0,1]),passthrough=False,stack_method_=['predict_proba']*3,final_estimator_=meta,predict_proba=lambda data:meta.predict_proba(probs(data)))
else:
    m.fit(X.iloc[:160],y.iloc[:160])
if shutil.which('g++') is None: raise RuntimeError('A C++ compiler is required')
with tempfile.TemporaryDirectory() as td:
    p=Path(td); write_model(m,p/'model.txt',12,0.5); write_data(m,X.iloc[160:],0.5,p/'data.bin')
    subprocess.run(['g++','-O3','-std=c++14','-ffp-contract=off',str(ROOT/'edge/edge.cpp'),'-o',str(p/'edge')],check=True)
    subprocess.run([str(p/'edge'),'verify',str(p)],check=True)
print('SMOKE_TEST_OK')
