#!/usr/bin/env python3
"""Rank library motions by moderate reference kinematics and reserve mirror pairs for Sim2Sim screening."""
import csv
import hashlib
import json
from pathlib import Path
import argparse
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--library',type=Path,required=True)
p.add_argument('--fixed-panel',type=Path,required=True)
p.add_argument('--first-selection',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
library=a.library.resolve()
manifest=json.loads((library/'mirror_manifest.json').read_text())['files']
by_pair={}
for path,meta in manifest.items():
 by_pair.setdefault((path.split('/')[0],meta['source_clip']),[]).append(path)
assert all(len(x)==2 for x in by_pair.values())
excluded={r['clip'] for r in json.loads(a.first_selection.read_text())['clips']}
fixed={row['clip'] for row in csv.DictReader(a.fixed_panel.open())}
fixed_groups=[(key,paths) for key,paths in by_pair.items() if set(paths).issubset(fixed) and not any(Path(p).stem in excluded for p in paths)]
with a.fixed_panel.open() as f: measured={r['clip']:r for r in csv.DictReader(f)}
def fixed_score(entry):
 return min(float(measured[p]['support_fraction']) for p in entry[1]),-max(float(measured[p]['peak_torso_tilt_deg']) for p in entry[1])
fixed_groups.sort(key=fixed_score,reverse=True)
# Use 20 fixed motions, pairing the original and its sagittal mirror.
fixed_groups=fixed_groups[:10]
selected_keys={e[0] for e in fixed_groups}
records=[]
for key, paths in by_pair.items():
 src=next(p for p in paths if not manifest[p]['mirrored'])
 if key in selected_keys or any(p in fixed or Path(p).stem in excluded for p in paths):continue
 with np.load(library/src,allow_pickle=False) as data:
  side=0 if key[1].startswith('sample_left_') else 1
  labels=data['reference_support_state']
  single=labels==side+1
  if single.sum()<100:continue
  names=data['body_names'].tolist()
  pos=data['body_pos_w']
  h=pos[:,names.index('pelvis'),2]
  quat=data['body_quat_w'][:,names.index('torso_link')]
  up=1-2*(quat[:,1]**2+quat[:,2]**2)
  swing=pos[:,names.index(('right' if side==0 else 'left')+'_ankle_roll_link'),2]
  stance=pos[:,names.index(('left' if side==0 else 'right')+'_ankle_roll_link'),2]
  clearance=float(np.max((swing-stance)[single]))
  if not .15<=clearance<=.8:continue
  speed=float(np.sqrt(np.mean(data['joint_vel'][single,6:]**2)))
  height=float(h.min())
  upright=float(up.min())
  # Moderate demand in a genuine sustained single-support motion.
  score=2*height+.4*upright-.10*speed
  records.append(dict(key=key,paths=paths,side=side,score=score,min_height=height,min_up=upright,
                      joint_velocity_rms=speed,clearance=clearance,support_frames=int(single.sum())))
records.sort(key=lambda r:r['score'],reverse=True)
extra=[]
for side in (0,1):extra.extend([r for r in records if r['side']==side][:10])
assert len(extra)==20
with (a.output/'screening_reference_scores.json').open('w') as f:json.dump(records,f,indent=2)
cohorts=[]
for i in range(0,len(fixed_groups),5):cohorts.append(('fixed',fixed_groups[i:i+5]))
for i in range(0,len(extra),5):cohorts.append(('additional',[(r['key'],r['paths']) for r in extra[i:i+5]]))
for i,(kind,entries) in enumerate(cohorts):
 rows=[]
 for _,pair in entries:
  for path in pair:
   source=library/path
   with source.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
   rows.append(dict(clip=source.stem,source=str(source),file_sha256=sha))
 assert len(rows)==10,len(rows)
 (a.output/f'cohort{i+1:02d}_{kind}.json').write_text(json.dumps({'clips':rows},indent=2)+'\n')
 print(i+1,kind,[row['clip'] for row in rows])
