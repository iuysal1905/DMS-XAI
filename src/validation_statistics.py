"""Paired finalist comparisons and surrogate rank diagnostics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, spearmanr, kendalltau


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('search',type=Path);p.add_argument('downstream',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    r=pd.read_csv(a.search/'search_runs.csv');v=pd.read_csv(a.downstream/'downstream_validation_runs.csv')
    keys=['dataset','algorithm','seed']; f=r.merge(v,on=keys,validate='one_to_one',suffixes=('_search','_stack'))
    assert len(r)==len(v)==len(f)==80
    methods=['QBPSO','BPSO','GA','Threshold-GWO']; rows=[]; corr=[]
    for ds,g in f.groupby('dataset'):
        for scope,h in [('all_finalists',g),('QBPSO_finalists',g[g.algorithm=='QBPSO'])]:
            corr.append(dict(dataset=ds,scope=scope,n=len(h),spearman_pr_auc=spearmanr(h.proxy_val_pr_auc,h.val_pr_auc).statistic,kendall_pr_auc=kendalltau(h.proxy_val_pr_auc,h.val_pr_auc).statistic))
        for metric in ['val_pr_auc','val_f1','val_accuracy']:
            t=g.pivot(index='seed',columns='algorithm',values=metric)[methods]; assert t.shape==(10,4) and not t.isna().any().any()
            fr,pv=(0.,1.) if np.all(np.ptp(t.to_numpy(),axis=1)==0) else friedmanchisquare(*[t[m] for m in methods]); rows.append(dict(dataset=ds,metric=metric,comparison='Friedman',statistic=fr,p=pv,p_holm=np.nan))
            local=[]
            for m in methods[1:]:
                delta=t.QBPSO-t[m];w,q=(0.,1.) if np.all(delta==0) else wilcoxon(t.QBPSO,t[m],alternative='two-sided',zero_method='wilcox')
                local.append(dict(dataset=ds,metric=metric,comparison='QBPSO vs '+m,statistic=w,p=q,median_difference=float(np.median(delta)),p_holm=0.))
            order=sorted(range(len(local)),key=lambda i:local[i]['p']); running=0.
            for rank,i in enumerate(order):
                running=max(running,(len(local)-rank)*local[i]['p']);local[i]['p_holm']=min(1.,running)
            rows.extend(local)
    pd.DataFrame(rows).to_csv(a.output/'downstream_paired_statistics.csv',index=False)
    pd.DataFrame(corr).to_csv(a.output/'finalist_rank_agreement.csv',index=False)
if __name__=='__main__':main()
