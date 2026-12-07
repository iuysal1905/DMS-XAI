# Timestamped idle/load transition for independent alignment diagnostics; not IDS results.
import sys,time,multiprocessing,json,math
from pathlib import Path
def load(end):
 x=1.0
 while time.monotonic()<end:
  for i in range(2000):x=math.sin(x)+0.1
if __name__=='__main__':
 r={'idle_start_epoch':time.time()};time.sleep(8)
 end=time.monotonic()+12;r['load_start_epoch']=time.time();ps=[multiprocessing.Process(target=load,args=(end,)) for _ in range(4)]
 for p in ps:p.start()
 for p in ps:p.join()
 r['load_end_epoch']=time.time();r['workers']=4;time.sleep(8);r['idle_end_epoch']=time.time();Path(sys.argv[1]).write_text(json.dumps(r,indent=2));print('CLOCK_MARKER',r,flush=True)
