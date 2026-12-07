"""Run on Windows/Jupyter after downloading result folder and complete OML file.
Requires explicit clock offset bound from device/frontend clock check; no silent offset assumption.
"""
import argparse,csv,json,math,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('oml');p.add_argument('--offset-s',type=float,required=True,help='OML clock minus Pi clock in seconds, independently verified');p.add_argument('--uncertainty-s',type=float,required=True);a=p.parse_args(); assert 0<=a.uncertainty_s<=0.25,'clock alignment insufficient; check clock synchronization'
rows=[]
for line in Path(a.oml).read_text(errors='replace').splitlines():
 s=line.split()
 if len(s)!=8 or s[1]!='1':continue
 try: t=int(s[3])+int(s[4])/1e6; power=float(s[5]);v=float(s[6]);i=float(s[7]);seq=int(s[2])
 except ValueError:continue
 if math.isfinite(power) and power>=0:rows.append((t,power,seq))
assert len(rows)>10 and all(b[0]>a_[0] for a_,b in zip(rows,rows[1:])),'nonmonotonic or missing OML timestamps'
interval=statistics.median(b[0]-c[0] for c,b in zip(rows,rows[1:])); print('Actual median sample interval',interval)
def integrate(lo,hi):
 s=0.; covered=0.; n=0; maxgap=0.
 for (t,x,_),(u,y,__) in zip(rows,rows[1:]):
  l=max(t,lo);h=min(u,hi)
  if h<=l:continue
  gap=u-t;maxgap=max(maxgap,gap);s+=(h-l)*(x+(y-x)*(l-t)/gap+x+(y-x)*(h-t)/gap)/2;covered+=h-l;n+=1
 if abs(covered-(hi-lo))>1e-3 or maxgap>3*interval:raise ValueError('incomplete power coverage or measurement gap')
 return s,n,maxgap
out=Path(a.results); bench=list(csv.DictReader((out/'bench.csv').open())); result=[]
for r in bench:
 lo=float(r['start_epoch'])+a.offset_s;hi=float(r['end_epoch'])+a.offset_s; e,n,g=integrate(lo,hi); bounds=[integrate(lo+z,hi+z)[0] for z in [-a.uncertainty_s,a.uncertainty_s]]; result.append({**r,'energy_j':e,'mean_power_w':e/(hi-lo),'energy_mj_per_prediction':e*1000/int(r['predictions']),'power_intervals':n,'max_gap_s':g,'clock_shift_energy_min_j':min([e]+bounds),'clock_shift_energy_max_j':max([e]+bounds)})
with (out/'energy.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
summary=[]
for m in sorted({r['model'] for r in result}):
 rr=[r for r in result if r['model']==m];row={'model':m,'repeats':len(rr)}
 for k in ['mean_ms','p50_ms','p95_ms','p99_ms','throughput_s','cpu_pct_one_core','peak_rss_kib','mean_power_w','energy_j','energy_mj_per_prediction']:
  v=[float(r[k]) for r in rr];row[k+'_mean']=statistics.mean(v);row[k+'_sd']=statistics.stdev(v) if len(v)>1 else ''
 summary.append(row)
with (out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
(out/'power_audit.json').write_text(json.dumps({'offset_s':a.offset_s,'uncertainty_s':a.uncertainty_s,'median_interval_s':interval,'records':len(rows),'scope':'gross board-level power, pre-encoded single-record inference'},indent=2));print('ENERGY_OK',len(result))
