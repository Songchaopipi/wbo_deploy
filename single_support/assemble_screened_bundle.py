#!/usr/bin/env python3
"""Assemble measured, byte-identical motions and scenes for one R4 actor."""
from pathlib import Path
import csv
import hashlib
import json
import os
import argparse
import shutil
from datetime import datetime
import yaml

ROOT=Path(__file__).resolve().parent

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def record(p):
    return dict(sha256=sha(p),size=p.stat().st_size)

def create_bundle(label,selected,controller,simulator,provenance):
    dest=ROOT/'policies'/label
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir()
    first=ROOT/'policies'/selected[0]['bundle']
    metadata=json.loads((first/'params/config.json').read_text())
    checkpoint=metadata['checkpoint_sha256'];actor=metadata['policy_sha256']
    assert sha(first/'params/policy.onnx')==actor
    shutil.copytree(first/'params',dest/'params',copy_function=os.link)
    shutil.copytree(first/'robot/assets',dest/'robot/assets',copy_function=os.link)
    (dest/'motions').mkdir()
    prepared=[]
    scene_map={}
    for row in selected:
        source=ROOT/'policies'/row['bundle']
        cfg=json.loads((source/'params/config.json').read_text())
        assert cfg['checkpoint_sha256']==checkpoint and cfg['policy_sha256']==actor
        assert sha(source/'params/policy.onnx')==actor
        # Compare every actual inference parameter byte, except selection metadata/reference parity/export report.
        for path in (first/'params').glob('*'):
            if path.name not in ('config.json','feature_parity.npz','export_report.json'):
                assert sha(path)==sha(source/'params'/path.name),path.name
        entry=next(x for x in yaml.safe_load((source/'motions/manifest.yaml').read_text())['clips'] if x['name']==row['clip'])
        orig=source/'motions'/entry['file']
        reference=dest/'motions'/(row['clip']+'.npz')
        os.link(orig,reference)
        original_scene=source/'robot/scene.xml'
        scene_digest=sha(original_scene)
        scenefile=f'robot/scene_{scene_digest[:12]}.xml'
        if not (dest/scenefile).is_file():os.link(original_scene,dest/scenefile)
        for asset in (source/'robot/assets').rglob('*'):
            if asset.is_file(): assert sha(asset)==sha(dest/'robot/assets'/asset.relative_to(source/'robot/assets')),asset.name
        scene_map[row['clip']]=(scenefile,scene_digest)
        prepared.append(dict(clip=row['clip'],file=reference.name,reference_sha256=sha(reference),scene=scenefile,scene_sha256=scene_digest,
            source_bundle=row['bundle'],source_motion=provenance.get(row['clip'],{}),measured_log_dir=row['native_log_dir']))
    # Scene fallback is the first selected motion's actually measured plant scene.
    os.link(dest/prepared[0]['scene'],dest/'robot/scene.xml')
    playlist={'clips':[dict(name=r['clip'],file=r['file']) for r in prepared],'default':prepared[0]['clip']}
    (dest/'motions/manifest.yaml').write_text(yaml.safe_dump(playlist,sort_keys=False))
    with (dest/'motions/scenes.tsv').open('w',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['clip','scene','scene_sha256'])
        for name,(scene,digest) in scene_map.items():w.writerow([name,scene,digest])
    (dest/'motions/motion_manifest.json').write_text(json.dumps(dict(schema_version='wbc_motion_library_v1',
        files={name:record(dest/'motions'/name) for name in ['manifest.yaml','scenes.tsv',*[r['file'] for r in prepared]]}),indent=2)+'\n')
    selection={'clips':prepared,'purpose':'selected completed native simulation trials; not hardware authorization',
               'checkpoint_sha256':checkpoint,'policy_sha256':actor}
    (dest/'source_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    metadata['selected_clips']=[r['clip'] for r in prepared]
    metadata['selection_sha256']=sha(dest/'source_selection.json')
    metadata['motion_manifest_sha256']=sha(dest/'motions/motion_manifest.json')
    metadata['controller_sha256']=sha(controller)
    metadata['simulator_sha256']=sha(simulator)
    # New package with selected subset. Do not attach a report from another
    # bundle or mark hardware validated. Break the copied config hardlink.
    metadata.pop('validation_report_file',None);metadata.pop('validation_report_sha256',None)
    tmp=dest/'params/config.updated.json';tmp.write_text(json.dumps(metadata,indent=2)+'\n')
    os.replace(tmp,dest/'params/config.json')
    files={str(p.relative_to(dest)):record(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    (dest/'bundle_manifest.json').write_text(json.dumps(dict(schema='ddc_deploy_bundle_v1',hardware_validated=False,
        files=files,simulator_sha256=sha(simulator)),indent=2)+'\n')
    return dest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials',type=Path,required=True)
    a=p.parse_args()
    controller=ROOT/'../native/build/wbc_g1_ctrl'
    simulator=ROOT/'../native/build-plant/unitree_mujoco_wbc'
    with a.trials.open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
    # Require runs to start after the final native binary was rebuilt.
    compiled=controller.stat().st_mtime
    accepted=[]
    for r in rows:
        started=datetime.strptime(Path(r['native_log_dir']).name[:15],'%Y%m%d_%H%M%S').timestamp()
        if r['accepted']=='True' and r['bundle'].startswith('r4_8000') and r['mirrored']=='False' and started>=compiled:
            accepted.append(r)
    selected=[]
    for side in ('left','right'):
        available=[r for r in accepted if r['clip'].startswith(f'sample_{side}_')]
        assert len(available)>=10,(side,len(available))
        available.sort(key=lambda r:(-float(r['min_z_m']),r['clip']))
        selected.extend(available[:10])
    assert len({r['clip'] for r in selected})==20
    originals={}
    for path in [ROOT/'source_selection.json',*sorted((ROOT/'candidates').glob('*.json'))]:
        d=json.loads(path.read_text())
        if isinstance(d,dict):
            originals.update({r['clip']:dict(path=Path(r['source']).name,split=Path(r['source']).parent.name,sha256=r['file_sha256']) for r in d.get('clips',[])})
    default=create_bundle('r4_8000_selected20',selected,controller,simulator,originals)
    # The inherited runtime gate is defined for exactly ten candidate
    # motions per reference bundle. Keep two compact disjoint groups for
    # future strict qualifying reports; both start unqualified.
    groups={}
    for i,group in enumerate((selected[:5]+selected[10:15],selected[5:10]+selected[15:])):
        label=f'r4_8000_group_{"ab"[i]}'
        create_bundle(label,group,controller,simulator,originals)
        for r in group:groups[r['clip']]=label
    with (ROOT/'selected20.tsv').open('w',newline='') as f:
        names=[*selected[0],'hardware_candidate_bundle']
        writer=csv.DictWriter(f,fieldnames=names,delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for r in selected:writer.writerow(dict(r,hardware_candidate_bundle=groups[r['clip']]))
    print('assembled',default, 'with',len(selected),'distinct sources on the same actor')
if __name__=='__main__':main()
