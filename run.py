"""Run the DMS-XAI experiments in an isolated working directory."""
import argparse, os, subprocess, sys, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STAGES={'prepare':'src/prepare.py','search':'src/search.py','downstream':'src/downstream.py','proxy':'src/proxy.py','external':'src/external.py','export':'edge/export_edge.py'}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=[*STAGES,'all','reference-search','reference-validation','reference-energy'])
    p.add_argument('--workdir',type=Path,default=ROOT/'work')
    a=p.parse_args(); w=a.workdir.resolve(); w.mkdir(parents=True,exist_ok=True)
    def run(stage):
        subprocess.run([sys.executable,str(ROOT/STAGES[stage])],cwd=w,check=True,env={**os.environ,'PYTHONHASHSEED':'42'})
    if a.stage=='reference-energy':
        subprocess.run([sys.executable,str(ROOT/'edge/analyze_full.py'),str(ROOT/'reference/edge/raw'),str(w/'edge_analysis')],check=True)
    elif a.stage in ('reference-search','reference-validation'):
        # Archived runs and fresh runs are never merged into the same directory.
        folders=['search'] if a.stage=='reference-search' else ['search','downstream','proxy']
        for f in folders:
            if (w/f).exists(): raise FileExistsError(w/f)
        for f in folders: shutil.copytree(ROOT/'reference'/f,w/f)
    elif a.stage=='all':
        for stage in STAGES: run(stage)
    else: run(a.stage)
if __name__=='__main__': main()
