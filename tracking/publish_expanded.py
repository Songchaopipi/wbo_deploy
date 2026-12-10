"""Publish the native-screened high-dynamics library without modifying source clips."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import yaml

from launch import digest
from screen_expanded import passes_screening

ROOT=Path(__file__).resolve().parent
OLD_PLANT="4ec923aaf62b137cb100d711f202126cae31099478f6278b9574e7436ff04616"
NEW_PLANT="d41068510f351a7433784de8f653a04e333e618105e3e8ec01ddf3f7fa181719"
CONTROLLER=ROOT.parent/"native/build/wbc_g1_ctrl"


def file_record(path):
    return {"sha256":digest(path),"size":path.stat().st_size}


def collect():
    selections=[]
    trials=[]
    catalogs={}
    for staging,selection in ((ROOT/"screening",ROOT/"expanded_selection.csv"),
                              (ROOT/"screening_extension",ROOT/"extension_selection.csv")):
        if not (staging/"trials.csv").is_file():
            continue
        sel=pd.read_csv(selection)
        sel["screening_batch"]=staging.name
        selections.append(sel)
        d=pd.read_csv(staging/"trials.csv")
        d["physical_pass"] = d.fillna({"faults": ""}).apply(passes_screening, axis=1)
        d["screening_batch"]=staging.name
        hashes=[]
        for row in d.itertuples():
            info=ROOT/str(row.logs)/"native_binary.json"
            if info.is_file():
                hashes.append(json.loads(info.read_text())["simulator_sha256"])
            else:
                hashes.append(OLD_PLANT)
        d["simulator_sha256"]=hashes
        d["controller_sha256"]=digest(CONTROLLER)
        trials.append(d)
        records=json.loads((staging/"policy/motions/motion_manifest.json").read_text())["clips"]
        catalogs[staging.name]={r["name"]:r for r in records}
    selection=pd.concat(selections,ignore_index=True)
    all_trials=pd.concat(trials,ignore_index=True)
    all_trials.to_csv(ROOT/"expanded_attempts.csv",index=False)
    latest=all_trials.drop_duplicates("clip",keep="last")
    final=selection.merge(latest,on=["clip","screening_batch"],how="left",validate="one_to_one")
    final["physical_pass"]=final.physical_pass.fillna(False).astype(bool)
    final["reason"]=final.reason.fillna("not_evaluated")
    final.to_csv(ROOT/"expanded_trials.csv",index=False)
    return final,catalogs


def main():
    final,catalogs=collect()
    passed=final[final.physical_pass].copy()
    if len(passed)<100:
        raise RuntimeError(f"Only {len(passed)} real physical passes, cannot publish")
    source_policy=ROOT/"policy"
    source_scenes=ROOT/"scenes"
    stage=ROOT/"screening"/"release"
    stage.mkdir(exist_ok=False)
    policy=stage/"policy"
    scenes=stage/"scenes"
    # Keep only actually successful references in the active library.
    shutil.copytree(source_policy,policy,ignore=shutil.ignore_patterns("motions"))
    motions=policy/"motions"
    motions.mkdir()
    scenes.mkdir()
    shutil.copy2(source_scenes/"base.xml",scenes/"base.xml")
    shutil.copytree(source_scenes/"assets",scenes/"assets")
    old_motions=json.loads((source_policy/"motions/motion_manifest.json").read_text())
    catalog=old_motions["clips"]
    old_records={r["name"]:r for r in catalog}
    old_results=pd.read_csv(ROOT/"sim2sim_results.csv")
    original_passes=old_results.query("exit_code==0 and reason=='completed_reference' and max_forbidden_floor_contact_count==0")
    records=[]
    for name in original_passes["clip"]:
        if name=="fight_combo_02":
            continue
        rec=old_records[name]
        shutil.copy2(source_policy/"motions"/rec["file"],motions/rec["file"])
        shutil.copy2(source_scenes/(name+".xml"),scenes/(name+".xml"))
        records.append(rec)
    n_original=len(records)
    # Preserve deterministic category-balanced ordering; no mirrored repetitions.
    for row in passed.sort_values(["name_class","family","reference_torso_world_wz_rms_radps"],ascending=[True,True,False]).itertuples():
        rec=catalogs[row.screening_batch][row.clip]
        source=ROOT/row.screening_batch
        shutil.copy2(source/"policy/motions"/rec["file"],motions/rec["file"])
        if digest(motions/rec["file"])!=row.reference_sha256:
            raise RuntimeError(f"Reference changed after screening: {row.clip}")
        shutil.copy2(source/"scenes"/(row.clip+".xml"),scenes/(row.clip+".xml"))
        records.append(rec)
    table={"default":"walk_01","clips":[{"name":r["name"],"file":r["file"]} for r in records]}
    (motions/"manifest.yaml").write_text(yaml.safe_dump(table,sort_keys=False))
    old_motions.update(default="walk_01",clips=records,
                       files={f.name:file_record(f) for f in motions.iterdir()})
    (motions/"motion_manifest.json").write_text(json.dumps(old_motions,indent=2)+"\n")
    manifest=json.loads((policy/"bundle_manifest.json").read_text())
    manifest["files"]={k:v for k,v in manifest["files"].items() if not k.startswith("motions/")}
    for f in motions.iterdir():
        manifest["files"][f"motions/{f.name}"]=file_record(f)
    manifest["hardware_validated"]=False
    (policy/"bundle_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    env=os.environ.copy()
    env.update(NWBO_TRACKING_BUNDLE=str(policy),NWBO_TRACKING_SCENES=str(scenes))
    subprocess.run([sys.executable,str(ROOT/"launch.py"),"qualify"],cwd=ROOT,env=env,check=True)
    # All library entries passed offline on the exact rebuilt controller.
    preserved=ROOT/"screening"/"original_15"
    preserved.mkdir()
    source_policy.rename(preserved/"policy")
    source_scenes.rename(preserved/"scenes")
    policy.rename(source_policy)
    scenes.rename(source_scenes)
    summary=dict(candidate_evaluations=int((final.reason!="not_evaluated").sum()),
                 candidate_prepared=len(final),novel_dynamic_passes=len(passed),
                 original_passes_included=n_original,playable_clips=len(records),
                 high_dynamic_reference_wz_rms_min=float(passed.reference_torso_world_wz_rms_radps.min()),
                 high_dynamic_reference_wz_rms_median=float(passed.reference_torso_world_wz_rms_radps.median()),
                 high_dynamic_reference_wz_rms_max=float(passed.reference_torso_world_wz_rms_radps.max()),
                 physical_min_pelvis_height=float(passed.min_pelvis_height_m.min()),
                 max_abs_roll_pitch_deg=float(passed.peak_abs_roll_or_pitch_deg.max()),
                 families=int(passed.family.nunique()),
                 pass_by_class=passed.groupby("name_class").size().to_dict(),
                 pass_by_source_category=passed.groupby("source_category").size().to_dict(),
                 pass_by_simulator_sha256=passed.groupby("simulator_sha256").size().to_dict(),
                 controller_sha256=digest(CONTROLLER),hardware_validated=False)
    (ROOT/"expanded_release.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
