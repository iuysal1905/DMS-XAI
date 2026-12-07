"""Export fitted stacking models without training or threshold tuning."""
import json, hashlib, zipfile, shutil, tempfile, struct, sys, platform
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.metrics import confusion_matrix, precision_recall_curve, auc
ROOT=Path.cwd(); SRC=ROOT/'models'; HERE=Path(__file__).resolve().parent
DEST=ROOT/'DMS_XAI_EDGE_PAYLOAD'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fp(x):
 h=hashlib.sha256(); h.update(str(list(x.columns) if isinstance(x,pd.DataFrame) else x.name).encode()); h.update(pd.util.hash_pandas_object(x,index=True).values.tobytes()); return h.hexdigest()
def require(b,msg):
 if not b: raise ValueError(msg)
def number(v): return format(float(v),'.17g')
def line(f,*a): f.write(' '.join(str(x) for x in a)+'\n')
def write_model(model,p,k,threshold):
 require(list(model.named_estimators_.keys())==['xgb','cat','lgbm'],'unexpected estimator order')
 require(list(model.classes_)==[0,1] and not model.passthrough and model.stack_method_==['predict_proba']*3,'unexpected stack structure')
 x,c,l=[model.named_estimators_[i] for i in ['xgb','cat','lgbm']]; lr=model.final_estimator_
 require(lr.coef_.shape==(1,3) and list(lr.classes_)==[0,1],'unexpected meta model')
 with tempfile.TemporaryDirectory() as td:
  t=Path(td)/'x.json'; x.get_booster().save_model(t); j=json.loads(t.read_text())['learner']; t=Path(td)/'c.json'; c.save_model(str(t),format='json'); cj=json.loads(t.read_text())
 require(j['objective']['name']=='binary:logistic' and j['gradient_booster']['name']=='gbtree','unsupported xgb model')
 base=j['learner_model_param']['base_score']; base=float(str(base).strip('[]')); require(0<base<1,'unexpected XGB base score')
 xt=j['gradient_booster']['model']['trees']; require(x.get_booster().num_boosted_rounds()==len(xt),'unexpected tree count')
 require(getattr(x,'best_iteration',len(xt)-1)==len(xt)-1,'early stopping not supported')
 lj=l.booster_.dump_model(); require(lj['objective']=='binary sigmoid:1' and not lj['average_output'] and not lj.get('pandas_categorical'), 'unsupported LGB model')
 require(l.booster_.current_iteration()==len(lj['tree_info']),'unexpected LGB iterations')
 require(not cj['features_info'].get('categorical_features') and 'oblivious_trees' in cj,'unsupported CAT model')
 scale,bias=cj['scale_and_bias']; require(len(bias)==1,'CAT multiclass unsupported')
 fmap={v['feature_index']:v['flat_feature_index'] for v in cj['features_info']['float_features']}
 with p.open('w',encoding='ascii',newline='\n') as f:
  line(f,'EDGE1',k,number(threshold),*(number(v) for v in [lr.intercept_[0],*lr.coef_[0]])); line(f,number(base),len(xt))
  for t in xt:
   require(not any(t['split_type']),'categorical XGB split')
   line(f,len(t['left_children']))
   for a,b,i,v,dl in zip(t['left_children'],t['right_children'],t['split_indices'],t['split_conditions'],t['default_left']): line(f,a,b,i,number(v),int(dl))
  ct=cj['oblivious_trees']; line(f,number(scale),number(bias[0]),len(ct))
  for t in ct:
   splits=t['splits'] or []; line(f,len(splits))
   for s in splits:
    require(s['split_type']=='FloatFeature','unsupported CAT split'); line(f,fmap[s['float_feature_index']],number(s['border']))
   require(len(t['leaf_values'])==2**len(splits),'CAT leaf count'); line(f,*(number(v) for v in t['leaf_values']))
  line(f,len(lj['tree_info']))
  for t in lj['tree_info']:
   nodes=[]
   def walk(n):
    i=len(nodes); nodes.append(None)
    if 'leaf_value' in n: nodes[i]=(-1,-1,0,number(n['leaf_value']),0,0)
    else:
     require(n['decision_type']=='<=' and n['missing_type'] in ['None','NaN','Zero'],'unsupported LGB split'); a=walk(n['left_child']); b=walk(n['right_child']); nodes[i]=(a,b,n['split_feature'],number(n['threshold']),int(n['default_left']),int(n['missing_type']=='Zero'))
    return i
   walk(t['tree_structure']); line(f,len(nodes))
   for n in nodes: line(f,*n)

def write_data(model,X,threshold,p):
 arr=X.to_numpy(dtype=np.float64); require(np.isfinite(arr).all(),'nonfinite input unsupported'); require(np.isfinite(arr.astype(np.float32)).all(),'float overflow')
 probs=np.column_stack([model.named_estimators_[n].predict_proba(X)[:,1] for n in ['xgb','cat','lgbm']]); final=model.predict_proba(X)[:,1]; ref=np.column_stack([probs,final,(final>=threshold).astype(float)])
 with p.open('wb') as f:
  f.write(struct.pack('<II',len(X),X.shape[1])); np.column_stack([arr,ref]).astype('<f8').tofile(f)
 return final

def main():
 require(SRC.is_dir(),f'Folder missing: {SRC}'); require(not DEST.exists(),f'{DEST} exists; rename it to preserve prior run')
 DEST.mkdir(); records={d:{'audit':json.loads((ROOT/'external'/f'{d}_external_data_audit.json').read_text()),**{m:json.loads((ROOT/'external'/f'external_{d}_{m}.json').read_text()) for m in ['All_Features','MI6','QBPSO']}} for d in ['NSL-KDD','UNSW-NB15']}; meta=[]
 for d in ['NSL-KDD','UNSW-NB15']:
  data=joblib.load(SRC/f'{d}_edge_test_data.joblib'); X=data['encoded_features']; y=data['labels']; audit=records[d]['audit']; require(fp(X)==audit['encoded_test_sha256'] and fp(y)==audit['test_labels_sha256'],f'{d} data hash mismatch')
  for method in ['All_Features','MI6','QBPSO']:
   stem=f'{d}_{method}'; r=records[d][method]; mp=SRC/f'{stem}.joblib'; require(sha(mp)==r['model_sha256'],f'{stem} model hash mismatch'); b=joblib.load(mp); require(b['features']==r['features'] and b['threshold']==r['threshold'] and b['dataset']==d and b['method']==method,'bundle mismatch'); model=b['model']; out=DEST/stem; out.mkdir(); sub=X.loc[:,b['features']]; write_model(model,out/'model.txt',sub.shape[1],b['threshold']); pr=write_data(model,sub,b['threshold'],out/'data.bin'); cm=confusion_matrix(y,pr>=b['threshold'],labels=[0,1]).ravel(); pp,rr,_=precision_recall_curve(y,pr); require(list(cm)==[r['test_'+k] for k in ['tn','fp','fn','tp']] and abs(auc(rr,pp)-r['test_pr_auc'])<=1e-8,stem+' reference predictions differ from v6'); meta.append(dict(stem=stem,features=b['features'],threshold=b['threshold'],rows=len(sub),source_model_sha256=sha(mp),source_test_sha256=fp(X),portable_model_bytes=(out/'model.txt').stat().st_size)); print('EXPORTED',stem,len(sub),flush=True)
 for name in ['edge.cpp','run_edge.sh','analyze_power.py','marker.py'] : shutil.copy2(HERE/name,DEST/name)
 (DEST/'export_manifest.json').write_text(json.dumps({'python':sys.version,'platform':platform.platform(),'models':meta},indent=2))
 files=sorted(p for p in DEST.rglob('*') if p.is_file()); (DEST/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(DEST).as_posix()}\n' for p in files),encoding='ascii',newline='\n')
 with zipfile.ZipFile(ROOT/'DMS_XAI_EDGE_PAYLOAD.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in DEST.rglob('*'):
   if p.is_file(): z.write(p,p.relative_to(DEST))
 print('EXPORT_OK:',ROOT/'DMS_XAI_EDGE_PAYLOAD.zip')
if __name__=='__main__': main()
