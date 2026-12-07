"""Verify archived provenance and reproduce the physical energy summary."""
import hashlib,json,subprocess,sys,tempfile
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'reference'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text(encoding='utf-8'))
d=load(R/'downstream/manifest.json'); p=load(R/'proxy/manifest.json'); e=load(R/'external/manifest.json')
assert sha(R/'search/manifest.json')==d['search_manifest_sha256']==p['source_search_manifest_sha256']==e['source_search_manifest_sha256']
for path,hashes,n in [(R/'search',d['search_record_sha256'],80),(R/'downstream',p['source_downstream_sha256'],84),(R/'downstream',e['source_downstream_sha256'],84),(R/'proxy',e['source_proxy_sha256'],65)]:
    assert len(hashes)==n and all(sha(path/f)==h for f,h in hashes.items())
freeze=load(R/'external/pretest_freeze.json'); assert len(freeze['frozen_records'])==12
for stem,h in freeze['frozen_records'].items(): assert sha(R/'external'/f'frozen_{stem}.json')==h
b=pd.read_csv(R/'edge/raw/bench.csv'); q=pd.read_csv(R/'edge/raw/equivalence.csv')
assert len(b)==60 and b.groupby('model').size().eq(10).all()
assert len(q)==6 and q.passed.eq(1).all() and q.class_mismatch.eq(0).all()
with tempfile.TemporaryDirectory() as td:
    subprocess.run([sys.executable,str(ROOT/'edge/analyze_full.py'),str(R/'edge/raw'),td],check=True,stdout=subprocess.DEVNULL)
    for fn in ['summary.csv','energy_per_run.csv','paired_tests.csv','equivalence.csv']:
        a=pd.read_csv(R/'edge/analysis'/fn); z=pd.read_csv(Path(td)/fn)
        pd.testing.assert_frame_equal(a,z,check_exact=False,rtol=1e-10,atol=1e-12)
print('REFERENCE_CHECK_OK')
