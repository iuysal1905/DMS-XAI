"""Recompute the final manuscript's extended summaries from the supplied archive.
No fitting, network access, or serialized model loading is performed.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dmsxai.stats import compare_to_reference
from dmsxai.stability import stability_summary

ARCHIVE = ROOT / 'archived_results'
REFERENCE = ROOT.parent / 'reference'
SEEDS = list(range(42, 333, 10))
METHODS = ['QBPSO', 'BPSO', 'GA', 'GWO', 'WOA', 'DE', 'RandomSearch']
METRICS = ['Accuracy', 'Precision', 'Recall', 'F1', 'PR_AUC_trapz', 'FPR', 'FNR']


def summarize(frame, prefix, dataset, method):
    row = dict(dataset=dataset, method=method, n=len(frame))
    for metric in METRICS:
        values = frame[prefix + metric]
        key = 'PR_AUC' if metric == 'PR_AUC_trapz' else metric
        row[key + '_mean'] = values.mean()
        row[key + '_sd'] = values.std(ddof=1) if len(values) > 1 else np.nan
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'recomputed')
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ARCHIVE.resolve() or ARCHIVE.resolve() in output.parents or output == REFERENCE.resolve() or REFERENCE.resolve() in output.parents:
        raise ValueError('Use a separate output directory; never overwrite archived records.')
    output.mkdir(parents=True, exist_ok=True)
    selections = json.loads((ARCHIVE / 'comparison_subsets.json').read_text())
    search_summary, stability, validation, external, frozen, random_rows, tests, omnibus, alignment = ([] for _ in range(9))
    audit = {}
    for dataset, label, expected_distinct in [('nsl_kdd', 'NSL-KDD', 203), ('unsw_nb15', 'UNSW-NB15', 205)]:
        s = pd.read_csv(ARCHIVE / 'search' / f'{dataset}_search_runs.csv')
        d = pd.read_csv(ARCHIVE / 'downstream' / f'{dataset}_stacking_evals.csv')
        assert len(s) == 210 and set(s.optimizer) == set(METHODS)
        assert all(sorted(g.seed.tolist()) == SEEDS for _, g in s.groupby('optimizer'))
        assert s.n_calls.eq(1000).all() and s.lgbm_threads.eq(-1).all()
        assert s.n_particles.eq(25).all() and s.max_iter.eq(40).all()
        assert d.model_seed.eq(42).all() and d.subset_key.is_unique
        s['subset_key'] = s.features.map(lambda x: '|'.join(sorted(x.split('|'))))
        assert s.subset_key.nunique() == expected_distinct
        p = s.merge(d.drop(columns=['features', 'n_features']), on='subset_key', validate='many_to_one')
        assert len(p) == 210
        features = selections[dataset]['All features']
        for method in METHODS:
            g = p[p.optimizer == method]
            search_summary.append(dict(dataset=label, method=method, n=len(g), fitness_mean=g.fitness.mean(), fitness_sd=g.fitness.std(), proxy_pr_auc_mean=g.val_pr_auc_proxy.mean(), proxy_pr_auc_sd=g.val_pr_auc_proxy.std(), k_mean=g.n_features.mean(), k_min=g.n_features.min(), k_max=g.n_features.max(), distinct_fits_mean=g.n_unique_trained.mean(), search_seconds_mean=g.search_time_s.mean(), search_seconds_sd=g.search_time_s.std()))
            masks = np.array([[f in set(k.split('|')) for f in features] for k in g.subset_key], dtype=int)
            stability.append(dict(dataset=label, method=method, **stability_summary(masks)))
            validation.append(summarize(g, 'val_', label, method))
            external.append(summarize(g, 'test_', label, method))
        for metric in ['fitness', 'val_PR_AUC_trapz', 'test_PR_AUC_trapz']:
            summary, pair = compare_to_reference(p, metric)
            omnibus.append(dict(dataset=label, metric=metric, **summary))
            tests.extend(pair.assign(dataset=label, metric=metric).to_dict('records'))
        q = p[p.optimizer == 'QBPSO']; assert q.n_features.eq(6).all()
        keys = ['|'.join(sorted(np.random.default_rng(seed).choice(features, 6, replace=False))) for seed in SEEDS]
        random = d.set_index('subset_key').loc[keys].reset_index()
        random_rows.extend(random.assign(dataset=label, random_seed=SEEDS).to_dict('records'))
        external.append(summarize(random, 'test_', label, 'Random six'))
        frozen.append(summarize(q, 'test_', label, 'QBPSO (30)'))
        frozen.append(summarize(random, 'test_', label, 'Random six (30)'))
        for method in ['All_Features', 'MI6', 'QBPSO']:
            record = json.loads((REFERENCE / 'external' / f'external_{label}_{method}.json').read_text())
            row = {f'test_{m}': record['test_' + ('pr_auc' if m == 'PR_AUC_trapz' else m.lower())] for m in METRICS}
            frozen.append(summarize(pd.DataFrame([row]), 'test_', label, method))
        rho, pv = spearmanr(q.fitness, q.test_PR_AUC_trapz)
        alignment.append(dict(dataset=label, n=len(q), spearman_rho=rho, p=pv))
        audit[label] = dict(search_runs=len(s), candidate_proposals=int(s.n_calls.sum()), distinct_finalists=expected_distinct, archived_downstream_rows=len(d), qbpso_pr_auc_mean=q.test_PR_AUC_trapz.mean(), random_six_pr_auc_mean=random.test_PR_AUC_trapz.mean(), random_six_pr_auc_sd=random.test_PR_AUC_trapz.std())
    # Assert the published rounded values from the manuscript, not historical AP summaries.
    assert round(audit['NSL-KDD']['qbpso_pr_auc_mean'], 4) == .9615
    assert round(audit['UNSW-NB15']['qbpso_pr_auc_mean'], 4) == .9835
    assert round(audit['NSL-KDD']['random_six_pr_auc_mean'], 4) == .9052
    assert round(audit['UNSW-NB15']['random_six_pr_auc_mean'], 4) == .9391
    for filename, rows in [('table4_search.csv', search_summary), ('table5_stability.csv', stability), ('table6_validation.csv', validation), ('tables8_9_reference_and_distributions.csv', frozen), ('table10_external.csv', external), ('random_six_runs.csv', random_rows), ('tables7_10_pairwise.csv', tests), ('qbpso_validation_test_alignment.csv', alignment)]:
        pd.DataFrame(rows).to_csv(output / filename, index=False)
    (output / 'friedman_and_ranks.json').write_text(json.dumps(omnibus, indent=2) + '\n')
    (output / 'archive_check.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))
    print('EXTENDED_ARCHIVE_CHECK_OK')

if __name__ == '__main__':
    main()
