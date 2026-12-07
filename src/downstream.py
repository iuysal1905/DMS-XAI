"""Stacking validation for all optimizer finalists."""
from common import *
DEV, development_manifest=load_development()
prior,records,EXPECTED_MANIFEST_SHA,EXPECTED_SEARCH_SHA=load_search(DEV,development_manifest)
ROOT=Path('search')
old=prior['environment']; current=environment()
diffs={k:{'previous':old.get(k),'current':current.get(k)} for k in sorted(set(old)|set(current)) if old.get(k)!=current.get(k)}
OUT=Path('downstream')
OUT.mkdir(exist_ok=True)
manifest={'protocol':'downstream_only_v4_validation_no_external_test','search_manifest_sha256':EXPECTED_MANIFEST_SHA,'search_record_sha256':EXPECTED_SEARCH_SHA,'search_environment':old,'downstream_environment':current,'environment_differences':diffs,'fingerprints':prior['fingerprints'],'config':CONFIG,'seeds':SEEDS,'algorithms':ALGORITHMS,'downstream_seed':MODEL_SEED,'script_sha256':sha_file(Path(__file__))}
mp2=OUT/'manifest.json'
if mp2.exists():
    assert json.loads(mp2.read_text(encoding='utf-8'))==manifest, 'Downstream resume manifest differs. Do not mix results.'
else:
    assert not list(OUT.glob('downstream_*.json')), 'Existing results without manifest.'
    write_json(mp2,manifest)
random.seed(MODEL_SEED); np.random.seed(MODEL_SEED)
results=[]
for idx,((d,a,s),row) in enumerate(records.items(),1):
    path=OUT/f'downstream_{d}_{a}_{s}.json'
    key={'dataset':d,'algorithm':a,'seed':s,'features':row['features'],'search_record_sha256':EXPECTED_SEARCH_SHA[f'{d}_{a}_{s}.json']}
    if path.exists():
        result=json.loads(path.read_text(encoding='utf-8'))
        assert all(result.get(k)==v for k,v in key.items()), f'Cached result mismatch: {path}'
        print(f'[{idx}/80] SKIP {d} {a} {s}',flush=True)
    else:
        result=downstream_validation(d,row['features'])
        result.update(key)
        write_json(path,result)
        print(f"[{idx}/80] {d} {a} {s} PR-AUC={result['val_pr_auc']:.8f} F1={result['val_f1']:.8f}",flush=True)
    results.append(result)
    frame=pd.DataFrame(results)
    frame.assign(features=frame.features.map('|'.join)).to_csv(OUT/'downstream_validation_runs.csv',index=False)
assert len(results)==80
metrics=[c for c in frame.columns if c.startswith('val_') or c=='stacking_training_s']
summary=frame.groupby(['dataset','algorithm'])[metrics].agg(['mean','std','min','max'])
summary.columns=['_'.join(x) for x in summary.columns]
summary['runs']=frame.groupby(['dataset','algorithm']).size()
summary.to_csv(OUT/'downstream_validation_summary.csv')
write_json(OUT/'status.json',{'completed_runs':len(results),'expected_runs':80,'external_test_used':False,'search_rerun':False})
print('DOWNSTREAM_COMPLETE: 80/80',flush=True)
