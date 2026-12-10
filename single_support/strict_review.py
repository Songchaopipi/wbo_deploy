#!/usr/bin/env python3
"""Recompute the original DDC C++ lifecycle criteria using measured cutoffs."""
from pathlib import Path
import argparse
import csv
import json
import importlib.util
import numpy as np
import yaml

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--trials',type=Path,required=True)
p.add_argument('--validator',type=Path,required=True,help='original cpp_validation.py')
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
spec=importlib.util.spec_from_file_location('strict_ddc_validation',a.validator)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root=Path(__file__).resolve().parent
with a.trials.open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
results=[]
for row in rows:
 if row['accepted']!='True' or not row['bundle'].startswith('r4_8000'): continue
 bundle=root/'policies'/row['bundle']
 clip=next(r['file'] for r in yaml.safe_load((bundle/'motions/manifest.yaml').read_text())['clips'] if r['name']==row['clip'])
 meta=json.loads((bundle/'params/config.json').read_text())
 path=root/row['native_log_dir']
 with (path/'measurement_cutoff.tsv').open() as f: cutoff=dict(csv.reader(f,delimiter='\t'))
 try:
  plant_extra=[f'{prefix}_{i}' for prefix in ('q','dq','command_target','pvt_target','raw_tau','executed_tau') for i in range(29)]
  ctrl_extra=[f'{prefix}_{i}' for prefix in ('q','dq','raw_target','executed_target') for i in range(29)]
  plant=module.read_table(path/'plant.csv',(*module.PLANT_COLUMNS,*plant_extra))
  ctrl=module.read_table(path/'controller.csv',(*module.CONTROLLER_COLUMNS,*ctrl_extra),strings=('mode',))
  plant={k:v[:int(cutoff['plant_rows'])-1] for k,v in plant.items()}
  ctrl={k:v[:int(cutoff['controller_rows'])-1] for k,v in ctrl.items()}
  with np.load(bundle/'motions'/clip,allow_pickle=False) as data: ref={k:data[k].copy() for k in data.files}
  ref['body_names']=[x.decode() if isinstance(x,bytes) else str(x) for x in ref['body_names']]
  result=module.evaluate_tables(plant,ctrl,np.asarray(meta['default_joint_pos']),ref)
 except (ValueError,TypeError,KeyError,OSError,IndexError) as e:
  result=dict(success=False,failures=['missing_or_invalid_cpp_physical_evidence'],error=str(e))
 results.append(dict(bundle=row['bundle'],clip=row['clip'],**result))
 print(row['clip'],result['success'],result['failures'],flush=True)
a.output.write_text(json.dumps({'num_clips':len(results),'success_count':sum(r['success'] for r in results),'clips':results},indent=2)+'\n')
