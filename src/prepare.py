"""Reconstruct development matrices using training-only preprocessing."""
from common import *
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from imblearn.over_sampling import SMOTENC
from imblearn.under_sampling import TomekLinks
NSL_FEATURES = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate']

def prepare():
    if SNAPSHOT.exists() or Path('development.json').exists():
        raise FileExistsError('Development artifacts already exist. Use a separate work directory for a new run.')
    dev={}; audits={}; raw_hashes={}
    for ds,name,cats,n in [('NSL-KDD','KDDTrain+.txt',['protocol_type','service','flag'],125973),('UNSW-NB15','UNSW_NB15_testing-set.csv',['proto','service','state'],175341)]:
        p=Path('data')/name
        if ds=='NSL-KDD':
            raw=pd.read_csv(p,header=None,names=NSL_FEATURES+['label','difficulty'])
            fs=NSL_FEATURES; y=raw.label.astype(str).str.strip().str.lower().ne('normal').astype(np.int8); y.name='target'
            assert raw.shape==(n,43)
        else:
            raw=pd.read_csv(p); assert raw.shape==(n,45)
            fs=[c for c in raw.columns if c not in ['id','attack_cat','label']]; y=raw.label.astype(int)
        assert len(fs)==(41 if ds=='NSL-KDD' else 42) and set(y.unique())=={0,1}
        xt,xv,yt,yv=train_test_split(raw[fs],y,test_size=CONFIG['validation_size'],random_state=42,stratify=y)
        xt,xv,yt,yv=[x.reset_index(drop=True) for x in (xt,xv,yt,yv)]
        enc=OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1,dtype=np.float64)
        xt[cats]=enc.fit_transform(xt[cats]); xv[cats]=enc.transform(xv[cats]); xt=xt.astype(np.float64); xv=xv.astype(np.float64)
        assert np.isfinite(xt.to_numpy()).all() and np.isfinite(xv.to_numpy()).all()
        ix=[xt.columns.get_loc(c) for c in cats]
        xs,ys=SMOTENC(categorical_features=ix,random_state=42,sampling_strategy='auto',k_neighbors=5).fit_resample(xt,yt)
        xs=pd.DataFrame(xs,columns=fs); ys=pd.Series(ys if ds=='NSL-KDD' else np.asarray(ys),name=y.name)
        kwargs={} if ds=='NSL-KDD' else {'n_jobs':-1}
        xb,yb=TomekLinks(sampling_strategy='auto',**kwargs).fit_resample(xs,ys)
        xb=pd.DataFrame(xb,columns=fs); yb=pd.Series(yb if ds=='NSL-KDD' else np.asarray(yb),name=y.name)
        assert all(set(xb[c].unique())<=set(xt[c].unique()) for c in cats)
        dev[ds]=(xb,yb,xv,yv); raw_hashes[ds]=sha_file(p)
        audits[ds]={'raw_train_counts':yt.value_counts().sort_index().tolist(),'smotenc_counts':ys.value_counts().sort_index().tolist(),'balanced_counts':yb.value_counts().sort_index().tolist(),'validation_counts':yv.value_counts().sort_index().tolist(),'train_shape':list(xb.shape),'validation_shape':list(xv.shape)}
    fps={k:[fingerprint(x) for x in v] for k,v in dev.items()}
    ref=json.loads((REFERENCE/'search/manifest.json').read_text(encoding='utf-8'))
    manifest={'environment':environment(),'config':CONFIG,'fingerprints':fps,'raw_development_sha256':raw_hashes,'data_audit':audits,'reference_fingerprint_match':fps==ref['fingerprints']}
    joblib.dump(dev,SNAPSHOT,compress=3); write_json(Path('development.json'),manifest)
    print(json.dumps(manifest,indent=2))
if __name__=='__main__': prepare()
