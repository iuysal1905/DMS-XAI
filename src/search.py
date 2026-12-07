"""Equal-proposal optimizer search, convergence and stability analysis."""
from common import *
from itertools import combinations
from scipy.stats import friedmanchisquare, wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
class StabilizedQBPSO:
    """
    Surrogate-assisted Quantum-Inspired Binary PSO
    for feature selection.

    Fitness:
        performance_weight * PR-AUC
        + compactness_weight * (1 - selected_features / total_features)
        + target-zone bonus

    IMPORTANT
    ---------
    - Surrogate is trained ONLY on optimization-training data.
    - Fitness is evaluated ONLY on validation data.
    - KDDTest+ is never accessed.
    """

    def __init__(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        n_particles=25,
        max_iter=40,
        alpha_start=1.0,
        alpha_end=0.5,
        random_state=42,
        min_features=6,
        max_features=10,
        performance_weight=0.92,
        compactness_weight=0.06,
        target_zone_bonus=0.015,
        surrogate_estimators=80,
        surrogate_learning_rate=0.05
    ):

        self.X_train = pd.DataFrame(X_train).reset_index(drop=True)
        self.y_train = pd.Series(y_train).reset_index(drop=True)

        self.X_val = pd.DataFrame(X_val).reset_index(drop=True)
        self.y_val = pd.Series(y_val).reset_index(drop=True)

        self.n_particles = n_particles
        self.max_iter = max_iter

        self.alpha_start = alpha_start
        self.alpha_end = alpha_end

        self.random_state = random_state

        self.min_features = min_features
        self.max_features = max_features

        self.performance_weight = performance_weight
        self.compactness_weight = compactness_weight
        self.target_zone_bonus = target_zone_bonus

        self.surrogate_estimators = surrogate_estimators
        self.surrogate_learning_rate = surrogate_learning_rate

        self.dim = self.X_train.shape[1]

        # Reproducible RNG local to the optimizer
        self.rng = np.random.default_rng(self.random_state)

        # Optimization history
        self.history = []
        self.best_feature_history = []

        # Final state
        self.best_mask_ = None
        self.best_score_ = None
        self.best_pr_auc_ = None
        self.best_compactness_ = None
        self.best_bonus_ = None
        self.selected_features_ = None
        self.elapsed_time_ = None
        self.n_fitness_evaluations_ = 0

    # --------------------------------------------------------
    # Target-zone bonus
    # --------------------------------------------------------
    def _target_bonus(self, n_features):

        if self.min_features <= n_features <= self.max_features:
            return self.target_zone_bonus

        return 0.0

    # --------------------------------------------------------
    # LightGBM surrogate
    # --------------------------------------------------------
    def _build_surrogate(self):

        return LGBMClassifier(
            n_estimators=self.surrogate_estimators,
            learning_rate=self.surrogate_learning_rate,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1
        )

    # --------------------------------------------------------
    # Fitness
    # --------------------------------------------------------
    def fitness(self, mask, return_components=False):

        mask = np.asarray(mask, dtype=int)

        n_selected = int(mask.sum())

        # Preserve the stabilized formulation
        if n_selected < self.min_features:

            if return_components:
                return {
                    "fitness": 0.0,
                    "pr_auc": np.nan,
                    "compactness": 0.0,
                    "bonus": 0.0,
                    "n_features": n_selected
                }

            return 0.0

        selected_columns = self.X_train.columns[mask == 1]

        Xtr = self.X_train.loc[:, selected_columns]
        Xvl = self.X_val.loc[:, selected_columns]

        surrogate = self._build_surrogate()

        surrogate.fit(
            Xtr,
            self.y_train
        )

        val_prob = surrogate.predict_proba(Xvl)[:, 1]

        # Precision-Recall AUC / Average Precision
        precision, recall, _ = precision_recall_curve(
            self.y_val,
            val_prob
        )

        pr_auc = auc(
            recall,
            precision
        )

        compactness = 1.0 - (n_selected / self.dim)

        bonus = self._target_bonus(n_selected)

        score = (
            self.performance_weight * pr_auc
            + self.compactness_weight * compactness
            + bonus
        )

        self.n_fitness_evaluations_ += 1

        if return_components:

            return {
                "fitness": float(score),
                "pr_auc": float(pr_auc),
                "compactness": float(compactness),
                "bonus": float(bonus),
                "n_features": n_selected
            }

        return float(score)

    # --------------------------------------------------------
    # Optimization
    # --------------------------------------------------------
    def optimize(self, feature_names, verbose=True):

        feature_names = np.asarray(feature_names)

        if len(feature_names) != self.dim:
            raise ValueError(
                "feature_names length does not match optimizer dimension."
            )

        start_time = time.perf_counter()

        # Continuous probability-like positions
        positions = self.rng.random(
            (self.n_particles, self.dim)
        )

        pbest_pos = positions.copy()

        pbest_score = np.full(
            self.n_particles,
            -np.inf
        )

        gbest_pos = None
        gbest_score = -np.inf

        if verbose:
            print("=" * 65)
            print("STABILIZED SURROGATE-ASSISTED QBPSO")
            print("=" * 65)

            print(
                f"Particles       : {self.n_particles}"
            )

            print(
                f"Iterations      : {self.max_iter}"
            )

            print(
                f"Feature space   : {self.dim}"
            )

            print(
                f"Target zone     : "
                f"{self.min_features}-{self.max_features}"
            )

            print(
                f"Random seed     : {self.random_state}"
            )

            print()

        # ----------------------------------------------------
        # QBPSO iterations
        # ----------------------------------------------------
        for t in range(self.max_iter):

            # Linear exploration -> exploitation schedule
            alpha = (
                self.alpha_start
                - (
                    self.alpha_start
                    - self.alpha_end
                )
                * (
                    t /
                    max(1, self.max_iter - 1)
                )
            )

            # ------------------------------------------------
            # Fitness evaluation
            # ------------------------------------------------
            for i in range(self.n_particles):

                mask = (
                    positions[i] > 0.5
                ).astype(int)

                score = self.fitness(mask)

                if score > pbest_score[i]:

                    pbest_score[i] = score

                    pbest_pos[i] = (
                        positions[i].copy()
                    )

                if score > gbest_score:

                    gbest_score = score

                    gbest_pos = (
                        positions[i].copy()
                    )

            # ------------------------------------------------
            # Mean best position
            # ------------------------------------------------
            mbest = np.mean(
                pbest_pos,
                axis=0
            )

            # ------------------------------------------------
            # Quantum-inspired position update
            # ------------------------------------------------
            for i in range(self.n_particles):

                phi = self.rng.random(self.dim)

                p = (
                    phi * pbest_pos[i]
                    + (1.0 - phi) * gbest_pos
                )

                u = self.rng.random(self.dim)

                u = np.clip(
                    u,
                    1e-12,
                    1.0
                )

                sign = np.where(
                    self.rng.random(self.dim) > 0.5,
                    1.0,
                    -1.0
                )

                L = (
                    alpha
                    * np.abs(
                        mbest - positions[i]
                    )
                )

                positions[i] = (
                    p
                    + sign
                    * L
                    * np.log(1.0 / u)
                )

                positions[i] = np.clip(
                    positions[i],
                    0.0,
                    1.0
                )

            # ------------------------------------------------
            # Store convergence
            # ------------------------------------------------
            best_mask = (
                gbest_pos > 0.5
            ).astype(int)

            best_count = int(
                best_mask.sum()
            )

            self.history.append(
                float(gbest_score)
            )

            self.best_feature_history.append(
                best_count
            )

            if verbose:

                print(
                    f"Iter {t + 1:02d}/{self.max_iter} | "
                    f"Best Fitness: {gbest_score:.6f} | "
                    f"Features: {best_count:2d} | "
                    f"Alpha: {alpha:.4f}"
                )

        # ----------------------------------------------------
        # Final solution
        # ----------------------------------------------------
        self.elapsed_time_ = (
            time.perf_counter()
            - start_time
        )

        self.best_mask_ = (
            gbest_pos > 0.5
        ).astype(int)

        components = self.fitness(
            self.best_mask_,
            return_components=True
        )

        self.best_score_ = components["fitness"]
        self.best_pr_auc_ = components["pr_auc"]
        self.best_compactness_ = components["compactness"]
        self.best_bonus_ = components["bonus"]

        self.selected_features_ = list(
            feature_names[
                self.best_mask_ == 1
            ]
        )

        if verbose:

            print("\n" + "=" * 65)
            print("QBPSO OPTIMIZATION COMPLETED")
            print("=" * 65)

            print(
                f"Best fitness       : "
                f"{self.best_score_:.6f}"
            )

            print(
                f"Validation PR-AUC  : "
                f"{self.best_pr_auc_:.6f}"
            )

            print(
                f"Selected features  : "
                f"{len(self.selected_features_)}"
            )

            print(
                f"Feature reduction  : "
                f"{100 * (1 - len(self.selected_features_) / self.dim):.2f}%"
            )

            print(
                f"Fitness evaluations: "
                f"{self.n_fitness_evaluations_:,}"
            )

            print(
                f"Elapsed time       : "
                f"{self.elapsed_time_:.2f} s"
            )

            print("\nSelected feature names:")

            for j, feature in enumerate(
                self.selected_features_,
                start=1
            ):
                print(
                    f"  {j:02d}. {feature}"
                )

        return self.selected_features_


class AuditedQBPSO(StabilizedQBPSO):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.attempts=0
        self.valid_masks=set()
    def _build_surrogate(self):
        m=super()._build_surrogate()
        m.set_params(random_state=PROXY_SEED)
        return m
    def fitness(self,mask,return_components=False):
        # The final audit is not a search proposal.
        if not return_components:
            self.attempts += 1
            m=np.asarray(mask,dtype=np.uint8)
            if m.sum()>=self.min_features: self.valid_masks.add(m.tobytes())
        return super().fitness(mask,return_components=return_components)

def evaluator(dataset,data,seed):
    xt,yt,xv,yv=data
    # The original UNSW run passed numeric arrays to the optimizer.
    if dataset=="UNSW-NB15":
        xt,yt,xv,yv=xt.to_numpy(dtype=np.float64),yt.to_numpy(dtype=np.int64),xv.to_numpy(dtype=np.float64),yv.to_numpy(dtype=np.int64)
    return AuditedQBPSO(xt,yt,xv,yv,n_particles=CONFIG['n_particles'],max_iter=CONFIG['max_iterations'],
        alpha_start=CONFIG['alpha_start'],alpha_end=CONFIG['alpha_end'],random_state=seed,
        min_features=CONFIG['min_features'],max_features=CONFIG['max_features'],
        performance_weight=CONFIG['performance_weight'],compactness_weight=CONFIG['compactness_weight'],
        target_zone_bonus=CONFIG['target_zone_bonus'],surrogate_estimators=CONFIG['surrogate_estimators'],
        surrogate_learning_rate=CONFIG['surrogate_learning_rate'])

def compare_search(method,ev):
    rng=np.random.default_rng(ev.random_state)
    n,d,T=ev.n_particles,ev.dim,ev.max_iter
    pos=rng.random((n,d))
    bits=(pos>0.5).astype(np.int8)
    velocity=np.zeros((n,d))
    personal=bits.copy(); personal_score=np.full(n,-np.inf)
    best_score=-np.inf; best_mask=None; history=[]; counts=[]
    # Archive of the three best distinct valid positions for threshold-GWO.
    leaders=[]
    def tournament(scores):
        ids=rng.integers(0,n,size=3)
        return bits[ids[np.argmax(scores[ids])]].copy()
    start=time.perf_counter()
    for t in range(T):
        if method=='Threshold-GWO': bits=(pos>0.5).astype(np.int8)
        scores=np.asarray([ev.fitness(mask) for mask in bits])
        for i,score in enumerate(scores):
            if score>best_score:
                best_score=float(score); best_mask=bits[i].copy()
            if score>personal_score[i]:
                personal_score[i]=score; personal[i]=bits[i].copy()
        history.append(best_score); counts.append(int(best_mask.sum()))
        if t==T-1: break
        if method=='BPSO':
            velocity=np.clip(0.729*velocity+1.49445*rng.random((n,d))*(personal-bits)+1.49445*rng.random((n,d))*(best_mask-bits),-6,6)
            bits=(rng.random((n,d))<1/(1+np.exp(-velocity))).astype(np.int8)
        elif method=='GA':
            new=[bits[int(np.argmax(scores))].copy()]
            while len(new)<n:
                a,b=tournament(scores),tournament(scores)
                child=np.where(rng.random(d)<0.5,a,b) if rng.random()<0.9 else a.copy()
                flip=rng.random(d)<1/d
                child[flip]=1-child[flip]
                new.append(child)
            bits=np.asarray(new,dtype=np.int8)
        elif method=='Threshold-GWO':
            candidates=leaders+[(float(s),p.copy(),m.tobytes()) for s,p,m in zip(scores,pos,bits)]
            candidates.sort(key=lambda item:item[0],reverse=True)
            leaders=[]; seen=set()
            for item in candidates:
                if item[2] not in seen:
                    leaders.append(item); seen.add(item[2])
                if len(leaders)==3: break
            while len(leaders)<3: leaders.append(leaders[-1])
            a=2*(1-t/max(1,T-1))
            steps=[]
            for _,leader,_ in leaders:
                A=2*a*rng.random((n,d))-a; C=2*rng.random((n,d))
                steps.append(leader-A*np.abs(C*leader-pos))
            pos=np.clip(np.mean(steps,axis=0),0,1)
        else: raise ValueError(method)
    elapsed=time.perf_counter()-start
    assert best_mask is not None and best_mask.sum()>=ev.min_features, 'No valid solution'
    result=ev.fitness(best_mask,return_components=True)
    assert np.isclose(result['fitness'],best_score,atol=1e-10,rtol=0)
    return best_mask,result,history,counts,elapsed

def run_search(dataset,method,seed):
    ev=evaluator(dataset,DEV[dataset],seed)
    names=np.asarray(DEV[dataset][0].columns)
    if method=='QBPSO':
        ev.optimize(names,verbose=False)
        mask=ev.best_mask_
        comp={'fitness':ev.best_score_,'pr_auc':ev.best_pr_auc_,'compactness':ev.best_compactness_,'bonus':ev.best_bonus_}
        hist,counts,elapsed=ev.history,ev.best_feature_history,ev.elapsed_time_
    else:
        mask,comp,hist,counts,elapsed=compare_search(method,ev)
    assert ev.attempts==CONFIG['n_particles']*CONFIG['max_iterations']
    assert mask.sum()>=CONFIG['min_features']
    fits=ev.n_fitness_evaluations_-1 # exclude winning-mask audit
    assert 0<=len(ev.valid_masks)<=fits<=ev.attempts
    return dict(dataset=dataset,algorithm=method,seed=int(seed),fitness=float(comp['fitness']),proxy_val_pr_auc=float(comp['pr_auc']),n_features=int(mask.sum()),features=names[mask==1].tolist(),search_time_s=float(elapsed),candidate_proposals=ev.attempts,valid_fit_calls=int(fits),invalid_proposals=int(ev.attempts-fits),unique_valid_masks=len(ev.valid_masks),history=[float(x) for x in hist],feature_count_history=[int(x) for x in counts])

def save_run(row):
    path=OUT/f"{row['dataset']}_{row['algorithm']}_{row['seed']}.json"
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(row,indent=2),encoding='utf-8'); tmp.replace(path)

def get_run(dataset,method,seed):
    path=OUT/f'{dataset}_{method}_{seed}.json'
    if path.exists(): return json.loads(path.read_text(encoding='utf-8'))
    row=run_search(dataset,method,seed); save_run(row)
    print(dataset,method,seed,'fitness',round(row['fitness'],6),'k',row['n_features'],'fits',row['valid_fit_calls'],'s',round(row['search_time_s'],2),flush=True)
    return row


if __name__=='__main__':
    random.seed(MODEL_SEED); np.random.seed(MODEL_SEED)
    DEV, dm=load_development()
    OUT=Path('search'); OUT.mkdir(exist_ok=True)
    manifest={'protocol':'equal_proposals_1000_no_cache','environment':environment(),'config':CONFIG,'seeds':SEEDS,'algorithms':ALGORITHMS,'proxy_seed':PROXY_SEED,'downstream_seed':MODEL_SEED,'fingerprints':dm['fingerprints'],'data_audit':dm['data_audit'],'script_sha256':sha_file(Path(__file__))}
    mp=OUT/'manifest.json'
    if mp.exists(): assert json.loads(mp.read_text(encoding='utf-8'))==manifest, 'Incompatible search output directory'
    else: write_json(mp,manifest)
    for dataset in DEV:
        for seed in SEEDS:
            for method in ALGORITHMS:
                get_run(dataset,method,seed)
    display=print
    rows=[]
    for dataset in DEV:
        for method in ALGORITHMS:
            for seed in SEEDS:
                path=OUT/f'{dataset}_{method}_{seed}.json'
                if path.exists(): rows.append(json.loads(path.read_text(encoding='utf-8')))
    assert rows, 'Run Stage A first.'
    R=pd.DataFrame(rows)
    R.assign(features=R.features.map(lambda x:'|'.join(x))).drop(columns=['history','feature_count_history']).to_csv(OUT/'search_runs.csv',index=False)
    metrics=['fitness','proxy_val_pr_auc','n_features','search_time_s','valid_fit_calls','invalid_proposals','unique_valid_masks']
    summary=R.groupby(['dataset','algorithm'])[metrics].agg(['mean','std','min','max']); summary.columns=['_'.join(x) for x in summary.columns]; summary['runs']=R.groupby(['dataset','algorithm']).size(); summary.to_csv(OUT/'search_summary.csv')
    stab=[]; freqs=[]; pairs=[]; histories=[]
    for (dataset,method),g in R.groupby(['dataset','algorithm']):
        sets=[set(x) for x in g.features]; names=list(DEV[dataset][0].columns); n=len(sets)
        j=[]; exact=[]
        for (i,a),(k,b) in combinations(enumerate(sets),2):
            z=len(a&b)/len(a|b); j.append(z); exact.append(a==b)
            pairs.append(dict(dataset=dataset,algorithm=method,seed_a=int(g.iloc[i].seed),seed_b=int(g.iloc[k].seed),jaccard=z))
        Z=np.array([[int(x in s) for x in names] for s in sets],dtype=float)
        pbar=Z.mean(); den=pbar*(1-pbar)
        nog=1-Z.var(axis=0,ddof=1).mean()/den if n>1 and den>0 else np.nan
        stab.append(dict(dataset=dataset,algorithm=method,runs=n,mean_jaccard=np.mean(j) if j else np.nan,sd_jaccard=np.std(j,ddof=1) if len(j)>1 else np.nan,exact_match_rate=np.mean(exact) if exact else np.nan,nogueira_stability=nog,distinct_subsets=len(set(tuple(sorted(s)) for s in sets))))
        for feature,f in zip(names,Z.mean(axis=0)): freqs.append(dict(dataset=dataset,algorithm=method,feature=feature,selection_frequency=f))
        for row in g.itertuples():
            for i,(f,k) in enumerate(zip(row.history,row.feature_count_history),1): histories.append(dict(dataset=dataset,algorithm=method,seed=row.seed,iteration=i,fitness=f,n_features=k))
    S=pd.DataFrame(stab); S.to_csv(OUT/'subset_stability.csv',index=False); display(S)
    F=pd.DataFrame(freqs); F.to_csv(OUT/'feature_frequency.csv',index=False)
    pd.DataFrame(pairs,columns=['dataset','algorithm','seed_a','seed_b','jaccard']).to_csv(OUT/'pairwise_jaccard.csv',index=False)
    H=pd.DataFrame(histories); H.to_csv(OUT/'convergence.csv',index=False)
    for dataset in DEV:
        fig,ax=plt.subplots(figsize=(8,4.5))
        for method,g in H[H.dataset==dataset].groupby('algorithm'):
            a=g.groupby('iteration').fitness.agg(['mean','std']); ax.plot(a.index,a['mean'],label=method); ax.fill_between(a.index,a['mean']-a['std'].fillna(0),a['mean']+a['std'].fillna(0),alpha=.15)
        ax.set(xlabel='Iteration',ylabel='Best-so-far fitness',title=dataset); ax.legend(); fig.tight_layout(); fig.savefig(OUT/f'{dataset}_convergence.png',dpi=200); plt.close(fig)
        f=F[(F.dataset==dataset)&(F.algorithm=='QBPSO')].sort_values('selection_frequency',ascending=True)
        fig,ax=plt.subplots(figsize=(8,10)); ax.barh(f.feature,f.selection_frequency); ax.set(xlim=(0,1),xlabel='Selection frequency',title=f'{dataset} — QBPSO'); fig.tight_layout(); fig.savefig(OUT/f'{dataset}_qbspo_frequency.png',dpi=200); plt.close(fig)
    stat=[]
    for dataset in DEV:
        for metric in ['fitness','proxy_val_pr_auc']:
            P=R[R.dataset==dataset].pivot(index='seed',columns='algorithm',values=metric).reindex(index=SEEDS,columns=ALGORITHMS)
            if P.isna().any().any(): continue
            if np.all(np.ptp(P.values,axis=1)==0): fr,pv=0.,1.
            else: fr,pv=friedmanchisquare(*[P[m] for m in ALGORITHMS])
            stat.append(dict(dataset=dataset,metric=metric,comparison='Friedman',statistic=fr,p=pv,p_holm=np.nan))
            local=[]
            for m in ALGORITHMS[1:]:
                delta=P.QBPSO-P[m]
                if np.all(delta==0): w,q=0.,1.
                else: w,q=wilcoxon(P.QBPSO,P[m],alternative='two-sided',zero_method='wilcox')
                local.append(dict(dataset=dataset,metric=metric,comparison='QBPSO vs '+m,statistic=w,p=q,median_difference=float(np.median(delta)),p_holm=0.))
            order=sorted(range(len(local)),key=lambda i:local[i]['p']); running=0.
            for rank,i in enumerate(order):
                running=max(running,(len(local)-rank)*local[i]['p']); local[i]['p_holm']=min(1.,running)
            stat.extend(local)
    pd.DataFrame(stat,columns=['dataset','metric','comparison','statistic','p','p_holm','median_difference']).to_csv(OUT/'paired_statistics.csv',index=False)
    assert len(R)==80
    print('SEARCH_COMPLETE: 80/80')
