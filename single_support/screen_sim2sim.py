#!/usr/bin/env python3
"""Run selected DDC bundles on the packaged native loopback MuJoCo/DDS controller.

Reports task completion separately from the more stringent physical deployment
report. A finite successful process alone does not qualify a motion.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import json
import re
import subprocess
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parent

def inspect_trial(path, meta, reference_frames):
    with (path/'measurement_cutoff.tsv').open() as f:
        cutoff=dict(csv.reader(f,delimiter='\t'))
    def read(filename, rows):
        with (path/filename).open() as f:
            return [row for i,row in enumerate(csv.DictReader(f)) if i < rows-1]
    plant=read('plant.csv',int(cutoff['plant_rows']))
    ctrl=read('controller.csv',int(cutoff['controller_rows']))
    final=plant[-1]
    tracking=[r for r in ctrl if r['mode']=='tracking']
    standing=[r for r in ctrl if r['mode']=='nominal_stand']
    log=(path/'controller.log').read_text()
    min_z=min(float(r['body_z_m']) for r in plant)
    max_forbidden=max(float(r['forbidden_floor_count']) for r in plant)
    max_arm=max(float(r['arm_torso_count']) for r in plant)
    final_z=float(final['body_z_m'])
    roll=float(final['roll_rad'])
    pitch=float(final['pitch_rad'])
    lf=float(final['left_ground_force_n'])
    rf=float(final['right_ground_force_n'])
    reached='Clip completed:' in log and max((int(float(r['reference_frame'])) for r in tracking),default=-1)>=reference_frames-2
    stand_end=bool(standing) and ctrl[-1]['mode']=='nominal_stand'
    last_hold=len(standing)*meta['control_dt']
    faults=re.findall(r'Safety stop: ([^\r\n]+)',log)
    faults=[r for r in faults if 'Process shutdown requested' not in r]
    no_fall=min_z>=.35 and max_forbidden==0
    accepted=reached and stand_end and no_fall and max_arm==0 and final_z>=.5 and abs(roll)<=.5 and abs(pitch)<=.5 and min(lf,rf)>=10 and last_hold>=3 and not faults
    return dict(completed=bool(reached),no_fall=bool(no_fall),stand_end=bool(stand_end),nominal_stand_s=last_hold,
                min_z_m=min_z,final_z_m=final_z,final_roll_rad=roll,final_pitch_rad=pitch,left_force_n=lf,right_force_n=rf,
                forbidden_floor=max_forbidden,arm_torso=max_arm,faults='; '.join(faults),accepted=bool(accepted))

def run_trial(bundle,entry,domain):
    meta=json.loads((bundle/'params/config.json').read_text())
    with np.load(bundle/'motions'/entry['file'],allow_pickle=False) as ref:
        reference_frames=len(ref['joint_pos'])
        duration=reference_frames*meta['control_dt']+9.5
    name=entry['name']
    logfile=ROOT/'logs'/f'screen_{bundle.name}_{name}.log'
    cmd=['bash',str(ROOT/'sim2sim/run_ddc.sh'),'--policy-dir',str(bundle),'--clip',name,'--headless',
         '--duration',str(duration),'--domain-id',str(domain)]
    process=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=duration+45)
    raw=process.stdout+process.stderr
    logfile.write_text(raw)
    match=re.search(r'starting native MuJoCo C\+\+ plant; log: ([^\r\n]+)',raw)
    row=dict(bundle=bundle.name,clip=name,checkpoint_sha256=meta['checkpoint_sha256'],policy_sha256=meta['policy_sha256'],
             mirrored='_mirror_' in name,exit_code=process.returncode,log=str(logfile.relative_to(ROOT)))
    if match:
        result=Path(match.group(1)).parent
        row['native_log_dir']=str(result.relative_to(ROOT))
        try:
            row.update(inspect_trial(result,meta,reference_frames))
            row['accepted']=row['accepted'] and process.returncode==0
        except (OSError,ValueError,KeyError,IndexError) as exc:
            row.update(accepted=False,faults=f'missing measured lifecycle evidence: {exc}')
    else:
        row.update(accepted=False,faults='native plant did not start')
    print(bundle.name,name,row['accepted'],row.get('faults',''),flush=True)
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundles',nargs='+')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--first-domain',type=int,default=100)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    jobs=[]
    for label in a.bundles:
        bundle=ROOT/'policies'/label
        for entry in yaml.safe_load((bundle/'motions/manifest.yaml').read_text())['clips']:
            jobs.append((bundle,entry,a.first_domain+len(jobs)))
    if not 1<=a.first_domain<=200 or jobs[-1][2]>200:
        p.error('DDS loopback domains must be between 1 and 200')
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        rows=list(pool.map(lambda args:run_trial(*args),jobs))
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with a.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,delimiter='\t')
        writer.writeheader();writer.writerows(rows)

if __name__=='__main__':
    main()
