import pandas as pd, numpy as np, json, pathlib, sys
from scipy.stats import wilcoxon, friedmanchisquare
p=pathlib.Path(sys.argv[1]).resolve()
output=pathlib.Path(sys.argv[2]).resolve() if len(sys.argv)>2 else pathlib.Path('edge_analysis').resolve()
b=pd.read_csv(p/'bench.csv'); eq=pd.read_csv(p/'equivalence.csv'); m=json.loads((p/'export_manifest.json').read_text()); oml_files=list(p.glob('*.oml')); assert len(oml_files)==1; o=pd.read_csv(oml_files[0],skiprows=8,sep=r'\s+',header=None,names=['received','schema','seq','s','us','w','v','i']); t=o.s.to_numpy()+o.us.to_numpy()/1e6; w=o.w.to_numpy(); dt=np.diff(t)
assert len(b)==60 and b.groupby(['model','round']).size().eq(1).all() and b.groupby('model').size().eq(10).all(); assert (b.predictions==b.latency_n).all(); assert np.isfinite(b.select_dtypes('number')).all().all(); assert (b.start_epoch.iloc[1:].to_numpy()>b.end_epoch.iloc[:-1].to_numpy()).all(); assert np.all(np.diff(o.seq)==1) and np.all(dt>0) and np.isfinite(o).all().all(); assert (eq.passed==1).all(); print('AUDIT',len(o),dt.mean(),np.median(dt),dt.min(),dt.max(),(t[-1]-t[0])/60, 'VIerr',np.max(abs(o.w-o.v*o.i)), 'predictions',b.predictions.sum(),'duration',b.duration_s.sum(),'max epoch mono diff',max(abs(b.end_epoch-b.start_epoch-b.duration_s)))
# piecewise linear integration, clipped at exact boundaries

def energy(a,z):
 assert t[0]<=a<z<=t[-1]; ix=np.searchsorted(t,[a,z]); tt=np.r_[a,t[ix[0]:ix[1]],z]; ww=np.interp(tt,t,w); return np.trapezoid(ww,tt)
markers={}
for name in ['before','after']:
 j=json.loads((p/f'marker_{name}.json').read_text()); a=j['load_start_epoch'];z=j['load_end_epoch']; idle=np.mean([energy(j['idle_start_epoch']+1,a-1)/(a-j['idle_start_epoch']-2),energy(z+1,j['idle_end_epoch']-1)/(j['idle_end_epoch']-z-2)]); load=energy(a+1,z-1)/(z-a-2); mid=(idle+load)/2
 # closest crossing around each boundary
 up=np.where((w[:-1]<mid)&(w[1:]>=mid)&(abs(t[:-1]-a)<2))[0];dn=np.where((w[:-1]>mid)&(w[1:]<=mid)&(abs(t[:-1]-z)<2))[0];
 def cross(ix,x):
  k=ix[np.argmin(abs(t[ix]-x))];return t[k]+(mid-w[k])/(w[k+1]-w[k])*(t[k+1]-t[k])-x
 markers[name]=dict(idle_w=idle,load_w=load,rise_s=cross(up,a),fall_s=cross(dn,z));print('marker',name,markers[name])
for k,r in b.iterrows():
 a,z=r.start_epoch,r.end_epoch; en=energy(a,z); shifts=[energy(a+s,z+s) for s in np.linspace(-.25,.25,101)]; b.loc[k,'energy_j']=en;b.loc[k,'mean_power_w']=en/(z-a);b.loc[k,'energy_mj_per_prediction']=en*1000/r.predictions;b.loc[k,'shift_range_pct']=100*(max(shifts)-min(shifts))/en;b.loc[k,'clock_shift_min_j']=min(shifts);b.loc[k,'clock_shift_max_j']=max(shifts);b.loc[k,'max_gap_s']=max(dt[max(0,np.searchsorted(t,a)-1):np.searchsorted(t,z)]);b.loc[k,'peak_rss_mib']=r.peak_rss_kib/1024;b.loc[k,'model_loaded_rss_mib']=r.model_loaded_rss_kib/1024
print('sens max',b.shift_range_pct.max(),'maxgap',b.max_gap_s.max()); cols=['mean_ms','p50_ms','p95_ms','p99_ms','throughput_s','cpu_pct_one_core','peak_rss_mib','model_loaded_rss_mib','mean_power_w','energy_j','energy_mj_per_prediction']; summary=b.groupby('model')[cols].agg(['mean','std']);print(summary.to_string()); print('sizes',[(x['stem'],x['portable_model_bytes']) for x in m['models']]);
# family Holm across 5 primary/secondary metrics *2 contrasts *2 data =20, also report raw.
rows=[]
for ds in ['NSL-KDD','UNSW-NB15']:
 sub=b[b.model.str.startswith(ds)]
 for c in ['mean_ms','p99_ms','throughput_s','peak_rss_mib','energy_mj_per_prediction']:
  piv=sub.pivot(index='round',columns='model',values=c);q=piv[ds+'_QBPSO']
  for comp in ['All_Features','MI6']:
   v=piv[ds+'_'+comp]; diff=q-v;test=wilcoxon(q,v,method='auto'); rows.append(dict(dataset=ds,metric=c,comparison='QBPSO vs '+comp,q_mean=q.mean(),comp_mean=v.mean(),change_pct=100*(q.mean()/v.mean()-1),median_paired_diff=diff.median(),p=test.pvalue,lower=int((diff<0).sum()),higher=int((diff>0).sum()),ties=int((diff==0).sum())))
stat=pd.DataFrame(rows); order=np.argsort(stat.p.to_numpy()); adj=np.maximum.accumulate(stat.p.to_numpy()[order]*(len(stat)-np.arange(len(stat))));stat['holm_p']=0.;stat.loc[order,'holm_p']=np.minimum(adj,1);print(stat.to_string(index=False))
# outputs
out=output;out.mkdir(parents=True,exist_ok=True);b.to_csv(out/'energy_per_run.csv',index=False);summary.columns=['_'.join(x) for x in summary.columns];summary.to_csv(out/'summary.csv');stat.to_csv(out/'paired_tests.csv',index=False);eq.to_csv(out/'equivalence.csv',index=False);(out/'audit.json').write_text(json.dumps(dict(experiment=int(next(line.split(':',1)[1] for line in oml_files[0].open() if line.startswith('domain:'))),oml_records=len(o),sample_interval_mean_s=float(dt.mean()),sample_interval_median_s=float(np.median(dt)),sample_interval_min_s=float(dt.min()),sample_interval_max_s=float(dt.max()),duration_min=float((t[-1]-t[0])/60),seq_gaps=0,power_vi_max_abs_error_w=float(max(abs(o.w-o.v*o.i))),total_predictions=int(b.predictions.sum()),total_duration_s=float(b.duration_s.sum()),markers=markers,clock_offset_assumed_s=0,clock_sensitivity_s=0.25,max_energy_sensitivity_range_pct=float(b.shift_range_pct.max()),max_window_sample_gap_s=float(b.max_gap_s.max()),scope='gross board-level power, pre-encoded single-record inference; marker transition includes clock and physical response delay; sensitivity not independently established clock bound',test_scope='exploratory paired Wilcoxon across 10 rounds on one device, Holm over 20 tests, no independent device replication'),indent=2));
