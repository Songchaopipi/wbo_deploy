"""Select diverse dynamic, historically successful complete reference motions."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
RAW_DEFAULT = Path.home()/"NWBO_archive/tracking_data/wbc_mjlab/data/g1/train_all"
HISTORY_DEFAULT = Path.home()/"paper_template/tase_WBO_RL/nwbo_program/analysis/supermimic_full_seed_comparison/results/paired_metrics.csv"
sys.path.insert(0,str(REPO/"tasks/single_support/ddc/deploy/wbc-g1-deploy/scripts"))
from prepare_motion_library import validate_clip, BODY_NAMES, JOINT_NAMES
from launch import digest


def candidates(raw, history, existing, *, extension=False):
    cohort = pd.read_csv(REPO/"nwbo_program/20_screens/W3_fast_tracking/cohort.csv")
    history = pd.read_csv(history, usecols=["canonical_hash","post_steps","nwbo_mean_joint_pos_rmse_rad",
                                         "nwbo_mean_root_relative_body_pos_error_m"])
    d = cohort.merge(history,on="canonical_hash",how="left",validate="one_to_one")
    d = d[d.nwbo_physical_success & ~d["clip"].str.endswith("_M") &
          d.source_category.str.startswith(("dances/", "locomotion/")) &
          ~d["clip"].isin(existing)].copy()
    # Keep varied non-interaction motion families from the fast-turn corpus.
    d = d[~d["clip"].str.contains(r"fight|punch|boxing|martial|strike|weapon|attack|kick|hit|shoot",case=False,regex=True)]
    d = d[d.post_steps.between(80,450)].copy()
    yaw_weight, duration_weight, tracking_weight = (.25,.25,.50) if extension else (.60,.25,.15)
    d["score"] = yaw_weight*d.reference_torso_world_wz_rms_radps.rank(pct=True)
    d["score"] += duration_weight*(1-d.post_steps.rank(pct=True))
    d["score"] += tracking_weight*(1-d.nwbo_mean_joint_pos_rmse_rad.rank(pct=True))
    d = d.sort_values(["score","clip"],ascending=[False,True])
    rows=[]
    # Prefer diverse motor behaviors/families; test all selected complete tracks.
    budgets=(("other turn",60), ("jump/hop/leap",30), ("spin/pivot",24)) if extension else (("other turn",130), ("jump/hop/leap",65), ("spin/pivot",45))
    for cls, budget in budgets:
        pool=d[d.name_class==cls].copy()
        pool["family_rank"]=pool.groupby("family").cumcount()
        # Max six different physical recordings per family, never use mirrored copies.
        pool=pool[pool.family_rank<6].sort_values(["family_rank","score"],ascending=[True,False])
        rows += [row for row in pool.head(budget).to_dict("records") if (raw/(row["clip"]+".npz")).is_file()]
    return pd.DataFrame(rows).sort_values("score",ascending=False).reset_index(drop=True)


def build():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=RAW_DEFAULT)
    p.add_argument("--history",type=Path,default=HISTORY_DEFAULT)
    p.add_argument("--python",default=str(Path.home()/"anaconda3/envs/g1_cp/bin/python"))
    p.add_argument("--extension",action="store_true")
    args=p.parse_args()
    staging=ROOT/("screening_extension" if args.extension else "screening")
    staging.mkdir(exist_ok=False)
    policy=staging/"policy"
    shutil.copytree(ROOT/"policy",policy,ignore=shutil.ignore_patterns("motions"))
    motions=policy/"motions"
    motions.mkdir()
    manifest=json.loads((policy/"bundle_manifest.json").read_text())
    manifest["files"]={k:v for k,v in manifest["files"].items() if not k.startswith("motions/")}
    original=yaml.safe_load((ROOT/"policy/motions/manifest.yaml").read_text())
    excluded={c["name"] for c in original["clips"]}
    if args.extension:
        excluded.update(pd.read_csv(ROOT/"expanded_selection.csv")["clip"])
    chosen=candidates(args.raw,args.history,excluded,extension=args.extension)
    chosen.to_csv(ROOT/("extension_selection.csv" if args.extension else "expanded_selection.csv"),index=False)
    results=[]
    records=[]
    for entry in chosen.to_dict("records"):
        source=args.raw/(entry["clip"]+".npz")
        try:
            arrays,report=validate_clip(source,.02)
        except Exception as exc:
            results.append({"clip":entry["clip"],"status":"export_rejected","reason":str(exc)})
            continue
        path=motions/source.name
        with path.open("xb") as stream:
            np.savez(stream,**arrays)
        report["sha256"]=digest(path)
        records.append(report)
        results.append({"clip":entry["clip"],"status":"export_ok","reason":""})
    pd.DataFrame(results).to_csv(staging/"export_results.csv",index=False)
    default=records[0]["name"]
    table={"default":default,"clips":[{"name":r["name"],"file":r["file"]} for r in records]}
    (motions/"manifest.yaml").write_text(yaml.safe_dump(table,sort_keys=False))
    files={x.name:{"size":x.stat().st_size,"sha256":digest(x)} for x in motions.iterdir()}
    report={"schema_version":"wbc_motion_library_v1","policy_step_dt":.02,
            "joint_names":list(JOINT_NAMES),"body_names":list(BODY_NAMES),
            "default":default,"motion_values_changed":False,
            "clips":records,"files":files}
    (motions/"motion_manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    for x in motions.iterdir():
        manifest["files"][f"motions/{x.name}"]={"size":x.stat().st_size,"sha256":digest(x)}
    (policy/"bundle_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    scenes=staging/"scenes"
    scenes.mkdir()
    shutil.copy2(ROOT/"scenes/base.xml",scenes/"base.xml")
    shutil.copytree(ROOT/"scenes/assets",scenes/"assets",copy_function=shutil.copy2)
    subprocess.run([args.python,str(ROOT/"generate_scenes.py"),"--motions",str(motions),"--scenes",str(scenes)],check=True)
    print(f"Selected {len(chosen)}; exported {len(records)}")


if __name__=="__main__":
    build()
