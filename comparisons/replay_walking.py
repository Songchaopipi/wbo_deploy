"""Portable offline closed-curve replay; never opens a DDS connection."""
import sys, argparse, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'walking'))
from closed_curve_sim import replay
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grid',nargs='+',default=['1.2:1.2','1.5:1.2'])
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--output',type=Path,default=ROOT/'comparisons'/'walking_replay')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for g,b in [('Dynamic',ROOT/'comparisons/walking/Dynamic'),('BASE-H',ROOT/'comparisons/walking/BASE-H'),('NWBO',ROOT/'walking/policies/model_15999')]:
        jobs=[(g,b,s,w,d,c,i,a.output) for s,w in (tuple(map(float,x.split(':'))) for x in a.grid) for d in (-1,1) for c in ('circle2','figure8') for i in range(a.repeats)]
        # Separate pools avoid importing the previous group's deployment adapter.
        with ProcessPoolExecutor(max_workers=a.jobs) as pool: rows.extend(pool.map(replay,jobs))
    with (a.output/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('complete',sum(x['complete'] for x in rows),'of',len(rows))
if __name__=='__main__':main()
