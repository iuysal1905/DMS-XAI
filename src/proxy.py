"""Paired surrogate and full-stacking candidate evaluation."""
from common import *
DEV, development_manifest=load_development()
prior,records,EXPECTED_MANIFEST_SHA,EXPECTED_SEARCH_SHA=load_search(DEV,development_manifest)
ROOT=Path('search')
old=prior['environment']; current=environment()
diffs={k:{'previous':old.get(k),'current':current.get(k)} for k in sorted(set(old)|set(current)) if old.get(k)!=current.get(k)}
from scipy.stats import spearmanr, kendalltau
import gc
SAMPLE_SEED=20261203
SIZES=[6,8,10,14,20]
N_PER_SIZE=6
DOWN,EXPECTED_DOWNSTREAM_SHA=load_downstream(EXPECTED_MANIFEST_SHA,EXPECTED_SEARCH_SHA,development_manifest)
OUT=Path('proxy')
# Match v3 evaluator representation exactly, including UNSW numpy conversion.
PROXY_DATA={}
for d,(xt,yt,xv,yv) in DEV.items():
    if d=='UNSW-NB15':
        xt,yt,xv,yv=xt.to_numpy(dtype=np.float64),yt.to_numpy(dtype=np.int64),xv.to_numpy(dtype=np.float64),yv.to_numpy(dtype=np.int64)
    PROXY_DATA[d]=(pd.DataFrame(xt).reset_index(drop=True),
                   pd.Series(yt).reset_index(drop=True),
                   pd.DataFrame(xv).reset_index(drop=True),
                   pd.Series(yv).reset_index(drop=True))

rng=np.random.default_rng(SAMPLE_SEED)
design=[]
for d,(xt,yt,xv,yv) in DEV.items():
    excluded={tuple(row['features']) for (ds,a,s),row in records.items() if ds==d}
    # Canonical order by original column order; exclude all finalists.
    excluded={tuple(f for f in xt.columns if f in set(fs)) for fs in excluded}
    seen=set(excluded)
    for k in SIZES:
        for i in range(N_PER_SIZE):
            while True:
                ix=sorted(rng.choice(xt.shape[1],size=k,replace=False).tolist())
                fs=tuple(xt.columns[ix])
                if fs not in seen:
                    seen.add(fs);break
            design.append({'dataset':d,'candidate_id':f'{d}_k{k:02d}_{i+1:02d}',
                           'n_features':k,'features':list(fs),
                           'evaluation_order':'proxy_first' if i%2==0 else 'stacking_first'})

OUT.mkdir(exist_ok=True)
manifest={'protocol':'paired_candidate_cost_and_rank_v5_validation_only',
          'source_search_manifest_sha256':EXPECTED_MANIFEST_SHA,
          'source_downstream_sha256':EXPECTED_DOWNSTREAM_SHA,
          'fingerprints':prior['fingerprints'],'environment':current,
          'environment_differences_from_search':diffs,'config':CONFIG,
          'proxy_seed':PROXY_SEED,'stacking_seed':MODEL_SEED,
          'sample_seed':SAMPLE_SEED,'sizes':SIZES,'masks_per_size':N_PER_SIZE,
          'design':design,'timing':'fit + predict_proba + trapezoidal PR-AUC; slices and constructors excluded; warmup excluded',
          'script_sha256':sha_file(Path(__file__))}
mp=OUT/'manifest.json'
if mp.exists():
    assert json.loads(mp.read_text(encoding='utf-8'))==manifest, 'Resume manifest mismatch; do not mix timings.'
else:
    assert not list(OUT.glob('candidate_*.json')), 'Existing candidates without manifest'
    write_json(mp,manifest)

def score_model(model,xt,yt,xv,yv):
    t=time.perf_counter()
    model.fit(xt,yt)
    p=model.predict_proba(xv)[:,1]
    prec,rec,_=precision_recall_curve(yv,p)
    ap=float(auc(rec,prec))
    elapsed=time.perf_counter()-t
    return ap,elapsed

def evaluate(d,fs,order):
    xt,yt,xv,yv=DEV[d]
    pt,py,pv,pvy=PROXY_DATA[d]
    ix=[xt.columns.get_loc(f) for f in fs]
    # Proxy uses original v3 input representation; stack uses v4 input.
    xp=pt.iloc[:,ix]; vp=pv.iloc[:,ix]
    xs=xt.loc[:,fs]; vs=xv.loc[:,fs]
    def proxy():
        model=LGBMClassifier(n_estimators=CONFIG['surrogate_estimators'],
                            learning_rate=CONFIG['surrogate_learning_rate'],
                            random_state=PROXY_SEED,n_jobs=-1,verbose=-1)
        return score_model(model,xp,py,vp,pvy)
    def stack():
        model=build_dms_xai_stacking(seed=MODEL_SEED)
        return score_model(model,xs,yt,vs,yv)
    if order=='proxy_first':
        pa,ps=proxy(); sa,ss=stack()
    else:
        sa,ss=stack(); pa,ps=proxy()
    k=len(fs); bonus=CONFIG['target_zone_bonus'] if CONFIG['min_features']<=k<=CONFIG['max_features'] else 0
    c=CONFIG['compactness_weight']*(1-k/xt.shape[1])+bonus
    return {'proxy_pr_auc':pa,'stacking_pr_auc':sa,
            'proxy_fitness':CONFIG['performance_weight']*pa+c,
            'stacking_fitness':CONFIG['performance_weight']*sa+c,
            'proxy_eval_s':ps,'stacking_eval_s':ss,
            'speedup_ratio':ss/ps,'absolute_pr_auc_error':abs(pa-sa)}

# Excluded warmup / QA: compare fixed seed-42 finalists with saved scores.
# Record drift explicitly, without silently altering the protocol.
qa=[]
for d in DEV:
    oldrow=records[(d,'QBPSO',42)]
    dr=json.loads((DOWN/f'downstream_{d}_QBPSO_42.json').read_text(encoding='utf-8'))
    res=evaluate(d,oldrow['features'],'proxy_first')
    qa.append({'dataset':d,'reference_proxy':oldrow['proxy_val_pr_auc'],
               'reference_stacking':dr['val_pr_auc'],**res,
               'proxy_abs_drift':abs(res['proxy_pr_auc']-oldrow['proxy_val_pr_auc']),
               'stacking_abs_drift':abs(res['stacking_pr_auc']-dr['val_pr_auc'])})
    print('WARMUP_QA',d,qa[-1]['proxy_abs_drift'],qa[-1]['stacking_abs_drift'],flush=True)
pd.DataFrame(qa).to_csv(OUT/'warmup_qa.csv',index=False)
assert all(x['proxy_abs_drift']<=1e-8 and x['stacking_abs_drift']<=1e-8 for x in qa), \
    'Warmup scores differ from saved scores; Inspect warmup_qa.csv before continuing.'

results=[]
for i,row in enumerate(design,1):
    path=OUT/f"candidate_{row['candidate_id']}.json"
    if path.exists():
        rec=json.loads(path.read_text(encoding='utf-8'))
        assert all(rec.get(k)==v for k,v in row.items()),f'Cached candidate mismatch: {path}'
    else:
        gc.collect()
        rec={**row,**evaluate(row['dataset'],row['features'],row['evaluation_order'])}
        write_json(path,rec)
    results.append(rec)
    frame=pd.DataFrame(results)
    frame.assign(features=frame.features.map('|'.join)).to_csv(OUT/'paired_candidate_runs.csv',index=False)
    print(f"[{i}/{len(design)}] {row['candidate_id']} proxy={rec['proxy_pr_auc']:.6f} stack={rec['stacking_pr_auc']:.6f} speedup={rec['speedup_ratio']:.2f}x",flush=True)

def summarize(g,scope):
    return {'dataset':g.dataset.iloc[0],'scope':scope,'n':len(g),
            'spearman_pr_auc':float(spearmanr(g.proxy_pr_auc,g.stacking_pr_auc).statistic),
            'kendall_pr_auc':float(kendalltau(g.proxy_pr_auc,g.stacking_pr_auc).statistic),
            'spearman_fitness':float(spearmanr(g.proxy_fitness,g.stacking_fitness).statistic),
            'mean_absolute_pr_auc_error':g.absolute_pr_auc_error.mean(),
            'proxy_mean_s':g.proxy_eval_s.mean(),'stacking_mean_s':g.stacking_eval_s.mean(),
            'proxy_median_s':g.proxy_eval_s.median(),'stacking_median_s':g.stacking_eval_s.median(),
            'median_paired_speedup':g.speedup_ratio.median(),
            'aggregate_speedup':g.stacking_eval_s.sum()/g.proxy_eval_s.sum(),
            'min_speedup':g.speedup_ratio.min(),'max_speedup':g.speedup_ratio.max()}
summary=[]
for d,g in frame.groupby('dataset'):
    summary.append(summarize(g,'all'))
    for k,h in g.groupby('n_features'):
        summary.append(summarize(h,f'k={k}'))
pd.DataFrame(summary).to_csv(OUT/'paired_candidate_summary.csv',index=False)
write_json(OUT/'status.json',{'completed_runs':len(results),'expected_runs':len(design),
                            'external_test_used':False,'search_rerun':False})
print('PROXY_AUDIT_COMPLETE:',len(results),'/',len(design),flush=True)
