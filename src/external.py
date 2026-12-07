"""Fixed seed-42 external evaluation and separate XGBoost SHAP analysis."""
from common import *
DEV, development_manifest=load_development()
prior,records,EXPECTED_MANIFEST_SHA,EXPECTED_SEARCH_SHA=load_search(DEV,development_manifest)
ROOT=Path('search')
old=prior['environment']; current=environment()
diffs={k:{'previous':old.get(k),'current':current.get(k)} for k in sorted(set(old)|set(current)) if old.get(k)!=current.get(k)}
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.base import clone
DOWN,EXPECTED_DOWNSTREAM_SHA=load_downstream(EXPECTED_MANIFEST_SHA,EXPECTED_SEARCH_SHA,development_manifest)
PROXY_DIR=Path('proxy')
proxy_manifest=json.loads((PROXY_DIR/'manifest.json').read_text(encoding='utf-8'))
assert proxy_manifest['source_search_manifest_sha256']==EXPECTED_MANIFEST_SHA and proxy_manifest['source_downstream_sha256']==EXPECTED_DOWNSTREAM_SHA
assert proxy_manifest['fingerprints']==development_manifest['fingerprints']
paths=sorted(PROXY_DIR.glob('candidate_*.json')); assert len(paths)==60
EXPECTED_PROXY_SHA={p.name:sha_file(p) for p in sorted(PROXY_DIR.iterdir()) if p.is_file() and p.suffix in ('.json','.csv')}
OUT=Path('external')
# Files containing data and fitted models are kept locally, not included in the results ZIP.
LOCAL=Path('models')
LOCAL.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
CATS={'NSL-KDD':['protocol_type','service','flag'],
      'UNSW-NB15':['proto','service','state']}
METHODS=['All_Features','MI6','QBPSO','BPSO','GA','Threshold-GWO']

def local_nsl(name):
    p=Path('data')/name
    if not p.is_file(): raise FileNotFoundError(p)
    return p

def find_unsw_development():
    candidates=[Path(folder)/name for folder in ['data'] for name in
                ['UNSW_NB15_testing-set.csv','UNSW_NB15_training-set.csv']]
    # Read only the named development partition first. The previous experiments
    # resolved the roles by row count; the exact development role is checked here.
    for p in candidates:
        if p.name=='UNSW_NB15_testing-set.csv' and p.is_file():
            raw=pd.read_csv(p)
            if raw.shape==(175341,45): return p,raw
    raise FileNotFoundError('Need the same 175341-row UNSW_NB15_testing-set.csv in . or data/. No test access yet.')

def encode_frame(x,enc,cats):
    x=x.copy()
    # Whole-column assignment avoids incompatible-dtype warnings.
    values=enc.transform(x[cats])
    for i,c in enumerate(cats): x[c]=values[:,i]
    x=x.astype(np.float64)
    assert np.isfinite(x.to_numpy()).all()
    return x

# Reconstruct original train-only encoder from raw development data.
# Verify the reconstructed validation matrix and labels against the development snapshot.
encoders={}; raw_hashes={}; dev_paths={}
for d,(xt,yt,xv,yv) in DEV.items():
    fs=list(xt.columns); cats=CATS[d]
    if d=='NSL-KDD':
        p=local_nsl('KDDTrain+.txt')
        raw=pd.read_csv(p,header=None,names=fs+['label','difficulty'])
        assert raw.shape==(125973,43)
        y=raw.label.astype(str).str.strip().str.lower().ne('normal').astype(np.int8)
        y.name='target'
    else:
        p,raw=find_unsw_development()
        y=raw.label.astype(int)
    assert set(y.unique())=={0,1}
    tr,va,_,vy=train_test_split(raw[fs],y,test_size=CONFIG['validation_size'],
                              random_state=CONFIG['seed'],stratify=y)
    tr=tr.reset_index(drop=True); va=va.reset_index(drop=True)
    vy=vy.reset_index(drop=True)
    enc=OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1,dtype=np.float64)
    enc.fit(tr[cats])
    ve=encode_frame(va,enc,cats)
    assert fingerprint(ve)==fingerprint(xv),f'{d}: reconstructed validation matrix differs; stop before external test.'
    assert fingerprint(vy)==fingerprint(yv),f'{d}: reconstructed labels differ; stop before external test.'
    assert [len(c) for c in enc.categories_]==([3,69,11] if d=='NSL-KDD' else [133,13,7])
    for c,levels in zip(cats,enc.categories_):
        assert set(xt[c].unique())<=set(range(len(levels))),f'{d}: unexpected balanced categorical codes'
    encoders[d]=enc; raw_hashes[d]=sha_file(p); dev_paths[d]=str(p)
    print('ENCODER_VALIDATION_MATCH:',d,flush=True)
    del raw,tr,va,ve,vy

manifest={'protocol':'external_seed42_fixed_selection_v6','source_search_manifest_sha256':EXPECTED_MANIFEST_SHA,
          'source_downstream_sha256':EXPECTED_DOWNSTREAM_SHA,'source_proxy_sha256':EXPECTED_PROXY_SHA,
          'fingerprints':prior['fingerprints'],'environment':current,'environment_differences':diffs,
          'raw_development_sha256':raw_hashes,'raw_development_paths':dev_paths,
          'config':CONFIG,'optimizer_seed':42,'model_seed':MODEL_SEED,'methods':METHODS,
          'selection':'all predictors; MI from balanced optimization-training; frozen seed-42 masks for all optimizers',
          'threshold':'maximum validation F1; first argmax; fixed before external access',
          'shap':'separate XGBoost with same base hyperparameters; 5000 rows sampled without replacement, seed 42; raw margin',
          'script_sha256':sha_file(Path(__file__))}
mp=OUT/'manifest.json'
if mp.exists():
    assert json.loads(mp.read_text(encoding='utf-8'))==manifest,'Resume manifest mismatch'
else:
    assert not list(OUT.glob('frozen_*.json')), 'Existing frozen results without manifest'
    write_json(mp,manifest)

def metrics(y,prob,threshold):
    pred=(prob>=threshold).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    p,r,_=precision_recall_curve(y,prob)
    return dict(accuracy=float(accuracy_score(y,pred)),precision=float(precision_score(y,pred,zero_division=0)),
                recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),
                pr_auc=float(auc(r,p)),fpr=fp/(fp+tn),fnr=fn/(fn+tp),tn=tn,fp=fp,fn=fn,tp=tp)
def select_threshold(y,prob):
    p,r,t=precision_recall_curve(y,prob)
    f=2*p[:-1]*r[:-1]/(p[:-1]+r[:-1]+1e-12)
    return float(t[int(np.nanargmax(f))])
def dump_local(obj,path):
    tmp=path.with_suffix('.tmp')
    joblib.dump(obj,tmp,compress=3); tmp.replace(path)

# Stage A: select ALL masks on training/previously saved search results; fit every
# model and freeze threshold BEFORE opening external-test features or labels.
frozen={}
for d,(xt,yt,xv,yv) in DEV.items():
    cats=CATS[d]; fs=list(xt.columns)
    scores=mutual_info_classif(xt,pd.Series(np.asarray(yt)),discrete_features=np.array([f in cats for f in fs]),
                               random_state=42,n_neighbors=3)
    ranking=pd.DataFrame({'feature':fs,'mi_score':scores}).sort_values('mi_score',ascending=False).reset_index(drop=True)
    ranking['rank']=np.arange(1,len(fs)+1)
    ranking.to_csv(OUT/f'{d}_MI_ranking.csv',index=False)
    masks={'All_Features':fs,'MI6':ranking.feature.head(6).tolist()}
    masks.update({a:records[(d,a,42)]['features'] for a in ALGORITHMS})
    for method in METHODS:
        f=masks[method]; assert len(set(f))==len(f) and set(f)<=set(fs)
        stem=f'{d}_{method}'; model_path=LOCAL/f'{stem}.joblib'; rec_path=OUT/f'frozen_{stem}.json'
        key={'dataset':d,'method':method,'features':f,'n_features':len(f),'reduction_pct':100*(1-len(f)/len(fs)),
             'model_seed':MODEL_SEED,'optimizer_seed':42 if method in ALGORITHMS else None}
        if rec_path.exists():
            row=json.loads(rec_path.read_text(encoding='utf-8'))
            assert all(row[k]==v for k,v in key.items()) and sha_file(model_path)==row['model_sha256']
        else:
            model=build_dms_xai_stacking(seed=MODEL_SEED)
            t0=time.perf_counter(); model.fit(xt.loc[:,f],yt); training_s=time.perf_counter()-t0
            prob=model.predict_proba(xv.loc[:,f])[:,1]
            threshold=select_threshold(yv,prob)
            val=metrics(yv,prob,threshold)
            if method in ALGORITHMS:
                ref=json.loads((DOWN/f'downstream_{d}_{method}_42.json').read_text(encoding='utf-8'))
                assert ref['features']==f
                for name in ['accuracy','precision','recall','f1','pr_auc','fpr','fnr']:
                    assert abs(val[name]-ref['val_'+name])<=1e-8,(stem,name,val[name],ref['val_'+name])
                assert abs(threshold-ref['threshold'])<=1e-8,(stem,'threshold drift')
            bundle={'model':model,'encoder':encoders[d],'all_features':fs,'categorical_features':cats,
                    'features':f,'threshold':threshold,'dataset':d,'method':method}
            dump_local(bundle,model_path)
            row={**key,'threshold':threshold,'training_s':training_s,
                 **{'val_'+k:v for k,v in val.items()},'model_sha256':sha_file(model_path)}
            write_json(rec_path,row)
            del model,bundle
        frozen[(d,method)]=row
        print('FROZEN',stem,'val PR-AUC',row['val_pr_auc'],flush=True)
assert len(frozen)==12
# Independent explanatory models also fit exclusively on frozen optimization-training.
# Store the models before external data are read.
explainer_sha={}
for d,(xt,yt,_,_) in DEV.items():
    path=LOCAL/f'{d}_explanatory_xgb.joblib'
    rec_path=OUT/f'{d}_explanatory_model.json'
    f=frozen[(d,'QBPSO')]['features']
    if rec_path.exists():
        rec=json.loads(rec_path.read_text(encoding='utf-8'))
        assert rec['features']==f and sha_file(path)==rec['sha256']
    else:
        model=clone(dict(build_dms_xai_stacking(seed=MODEL_SEED).estimators)['xgb'])
        model.fit(xt.loc[:,f],yt)
        dump_local(model,path)
        rec={'features':f,'sha256':sha_file(path),'model_seed':MODEL_SEED,'fit_data':'balanced optimization-training'}
        write_json(rec_path,rec)
    explainer_sha[d]=rec['sha256']
freeze_record={'frozen_records':{f'{d}_{method}':sha_file(OUT/f'frozen_{d}_{method}.json') for d,method in frozen},
               'explanatory_model_sha256':explainer_sha}
fp=OUT/'pretest_freeze.json'
if fp.exists(): assert json.loads(fp.read_text(encoding='utf-8'))==freeze_record
else: write_json(fp,freeze_record)
print('PRETEST_FREEZE_OK: 12/12; test access begins now.',flush=True)

# Stage B: one fixed external evaluation per configuration; no model/threshold changes.
def load_external(d,fs):
    if d=='NSL-KDD':
        p=local_nsl('KDDTest+.txt')
        raw=pd.read_csv(p,header=None,names=fs+['label','difficulty'])
        assert raw.shape==(22544,43)
        y=raw.label.astype(str).str.strip().str.lower().ne('normal').astype(int)
    else:
        paths=[Path('data')/'UNSW_NB15_training-set.csv']
        p=next((x for x in paths if x.is_file()),None)
        if p is None: raise FileNotFoundError('Need original 82332-row UNSW_NB15_training-set.csv.')
        raw=pd.read_csv(p)
        assert raw.shape==(82332,45)
        y=raw.label.astype(int)
    assert y.value_counts().sort_index().tolist()==([9711,12833] if d=='NSL-KDD' else [37000,45332]),(d,y.value_counts())
    return raw[fs].copy(),y.reset_index(drop=True),p

all_results=[]; test_audit={}; shap_status={}
for d,(xt,yt,xv,yv) in DEV.items():
    fs=list(xt.columns)
    raw,y,p=load_external(d,fs)
    enc=encoders[d]; test=encode_frame(raw,enc,CATS[d])
    audit={'source_path':str(p),'source_sha256':sha_file(p),'shape':list(test.shape),
           'class_counts':{str(k):int(v) for k,v in y.value_counts().sort_index().items()},
           'unknown_categories':{c:int((test[c]==-1).sum()) for c in CATS[d]},
           'encoded_test_sha256':fingerprint(test),'test_labels_sha256':fingerprint(y)}
    apath=OUT/f'{d}_external_data_audit.json'
    if apath.exists(): assert json.loads(apath.read_text(encoding='utf-8'))==audit
    else: write_json(apath,audit)
    test_audit[d]=audit
    # Raw + encoded data are retained locally for subsequent hardware experiments only.
    ep=LOCAL/f'{d}_edge_test_data.joblib'
    if ep.exists():
        stored=joblib.load(ep)
        assert fingerprint(stored['encoded_features'])==audit['encoded_test_sha256'] and fingerprint(stored['labels'])==audit['test_labels_sha256']
    else: dump_local({'raw_features':raw,'encoded_features':test,'labels':y},ep)
    for method in METHODS:
        row=frozen[(d,method)]; f=row['features']; stem=f'{d}_{method}'; result_path=OUT/f'external_{stem}.json'
        key={'frozen_sha256':freeze_record['frozen_records'][stem],'test_sha256':audit['encoded_test_sha256'],
             'test_labels_sha256':audit['test_labels_sha256']}
        if result_path.exists():
            result=json.loads(result_path.read_text(encoding='utf-8'))
            assert all(result[k]==v for k,v in key.items())
        else:
            bundle=joblib.load(LOCAL/f'{stem}.joblib')
            assert bundle['features']==f and bundle['threshold']==row['threshold']
            xs=test.loc[:,f]
            t0=time.perf_counter(); prob=bundle['model'].predict_proba(xs)[:,1]; elapsed=time.perf_counter()-t0
            result={**row,**key,**{'test_'+k:v for k,v in metrics(y,prob,row['threshold']).items()},
                    'external_batch_inference_s':elapsed,'test_n':len(y)}
            write_json(result_path,result)
        all_results.append(result)
        print('EXTERNAL',stem,'PR-AUC',result['test_pr_auc'],'F1',result['test_f1'],flush=True)
    # SHAP analysis is not used for selection or thresholds. Test labels never enter SHAP.
    try:
        import shap
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        f=frozen[(d,'QBPSO')]['features']
        sample=test.loc[:,f].sample(n=5000,random_state=42,replace=False)
        model=joblib.load(LOCAL/f'{d}_explanatory_xgb.joblib')
        exp=shap.TreeExplainer(model,model_output='raw')
        values=exp.shap_values(sample)
        if isinstance(values,list): values=values[-1]
        values=np.asarray(values)
        if values.ndim==3: values=values[:,:,-1]
        assert values.shape==sample.shape
        pd.DataFrame({'feature':f,'mean_abs_shap':np.abs(values).mean(axis=0)}).sort_values(
            'mean_abs_shap',ascending=False).to_csv(OUT/f'{d}_SHAP_importance.csv',index=False)
        pd.DataFrame({'row_index':sample.index}).to_csv(OUT/f'{d}_SHAP_sample_indices.csv',index=False)
        shap.summary_plot(values,sample,show=False)
        plt.savefig(OUT/f'{d}_SHAP_beeswarm.png',dpi=300,bbox_inches='tight'); plt.close('all')
        shap_status[d]={'ok':True,'version':shap.__version__,'n':5000,'output':'raw margin'}
    except Exception as e:
        shap_status[d]={'ok':False,'error':repr(e)}
        print('SHAP_WARNING:',d,repr(e),flush=True)
    pd.DataFrame(all_results).assign(features=lambda df:df.features.map('|'.join)).to_csv(OUT/'external_runs.csv',index=False)

assert len(all_results)==12
write_json(OUT/'status.json',{'external_runs':len(all_results),'expected_runs':12,'search_rerun':False,
                              'threshold_source':'validation only','shap':shap_status})
print('EXTERNAL_COMPLETE: 12/12; SHAP:',shap_status,flush=True)
