#!/usr/bin/env python3
"""Evaluate measured DDC lifecycles with active Holosoma standing at both ends.

The nominal joint reference remains a diagnostic. The qualification criterion
for return is physical bilateral support and the existing Holosoma readiness
limits held for three seconds, not proximity to a fixed 0.08 rad pose.
No hardware execution takes place here; no controller guards are changed.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
import yaml
from screen_sim2sim import inspect_trial

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"
PROFILE = NATIVE / "config/ddc_wbo_recovery/controller.yaml"
STAND = NATIVE / "config/policy/holosoma_g1_ppo/policy.onnx"
CONTROLLER = NATIVE / "build/wbc_g1_ctrl"
SIMULATOR = NATIVE / "build-plant/unitree_mujoco_wbc"
REVISION = "holosoma_stable_stand_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path):
    return {"sha256": sha(path), "size": path.stat().st_size}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_trace(path, cutoff, name, *, mixed=False):
    a = np.genfromtxt(path / (name + ".csv"), delimiter=",", names=True,
                      dtype=None if mixed else float, encoding=None)
    count = int(cutoff[name + "_rows"]) - 1
    require(count > 1 and len(a) >= count, "missing measurement rows")
    a = a[:count]
    for field in a.dtype.names:
        if a[field].dtype.kind in "fiu":
            require(np.isfinite(a[field]).all(), "nonfinite " + field)
    return a


def matrix(a, field, n=29):
    return np.column_stack([a[f"{field}_{i}"] for i in range(n)])


def stable_physics(a, nominal):
    """Use the unchanged strict Holosoma transition envelope and real support."""
    if len(a) < 2:
        return False
    displacement = np.max(np.abs(matrix(a, "q") - nominal))
    return bool(np.all(a["command_ready"] == 1)
        and np.min(a["body_z_m"]) >= .5
        and min(a["left_ground_force_n"].min(), a["right_ground_force_n"].min()) >= 10
        and np.max(np.hypot(a["roll_rad"], a["pitch_rad"])) < .3
        and np.max(a["root_ang_speed_rad_s"]) < .4
        and np.max(a["root_speed_m_s"]) < .1
        and np.max(np.abs(matrix(a, "dq"))) < 1.
        and displacement < .35)


def nearest_plant(plant, tick):
    i = np.clip(np.searchsorted(plant["lowstate_tick"], tick), 1, len(plant)-1)
    i -= np.abs(plant["lowstate_tick"][i]-tick) > np.abs(plant["lowstate_tick"][i-1]-tick)
    return plant[i]


def physical_window(plant, ctrl):
    return plant[(plant["lowstate_tick"] >= ctrl["lowstate_tick"][0])
                 & (plant["lowstate_tick"] <= ctrl["lowstate_tick"][-1])]


def segments(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def inspect(bundle, meta, clip, log, profile_path=PROFILE, controller=CONTROLLER):
    text = log.read_text()
    match = re.search(r"native C\+\+ sim2sim stopped cleanly\. Logs: (.+)", text)
    require(match, "native loopback did not complete cleanly")
    path = Path(match.group(1)).resolve()
    require(path.is_relative_to(ROOT / "single_support/logs/ddc_cpp_sim2sim"), "unexpected evidence directory")
    require(path.stat().st_mtime >= max(controller.stat().st_mtime, SIMULATOR.stat().st_mtime, profile_path.stat().st_mtime),
            "evidence predates current controller/profile")
    cfg = yaml.safe_load((path/"controller.yaml").read_text())
    profile = yaml.safe_load(profile_path.read_text())
    expected = profile
    expected.update(policy_dir=str(bundle), clips_dir=str(path/"motions"))
    for state in ("FixStand", "Wbc_Tracking"):
        expected["FSM"][state].update(policy_dir=str(bundle), clips_dir=str(path/"motions"))
    require(cfg == expected, "trial did not use the current deployment profile")
    playlist = yaml.safe_load((bundle/"motions/manifest.yaml").read_text())
    entries = [item for item in playlist["clips"] if item["name"] == clip]
    require(len(entries) == 1, "missing or ambiguous reference")
    file = entries[0]["file"]
    require(Path(file).name == file, "invalid reference path")
    trial_playlist = yaml.safe_load((path/"motions/manifest.yaml").read_text())
    require(trial_playlist == {"clips": entries, "default": clip}, "trial playlist changed")
    require(sha(path/"motions"/file) == sha(bundle/"motions"/file), "reference changed")
    with np.load(bundle/"motions"/file, allow_pickle=False) as ref:
        frames = len(ref["joint_pos"])
        phase = ref["support_phase"].copy()
        ref_dq = ref["joint_vel"].copy()
        ref_names = [n.decode() if isinstance(n, bytes) else str(n) for n in ref["body_names"]]
        ref_body_pos = ref["body_pos_w"].copy()
    base = inspect_trial(path, meta, frames)
    require(base["arm_torso"] == 0, f"arm/torso contact (peak count {base['arm_torso']:g})")
    require(base["accepted"], "physical lifecycle baseline failed: " + str(base))
    cutoff = dict(csv.reader((path/"measurement_cutoff.tsv").open(), delimiter="\t"))
    c = load_trace(path, cutoff, "controller", mixed=True)
    p = load_trace(path, cutoff, "plant")
    modes = [state for i,state in enumerate(c["mode"]) if i == 0 or state != c["mode"][i-1]]
    require(modes in (["passive","nominal_ready","tracking","nominal_stand"],
                      ["nominal_ready","tracking","nominal_stand"]), "wrong FSM sequence")
    require(np.all(np.diff(p["sim_time_s"])>0) and np.all(np.diff(p["lowstate_tick"])>0),
            "nonadvancing plant clock")
    require(np.all(np.diff(c["wall_time_s"])>0) and np.max(np.diff(c["wall_time_s"])) <= .1,
            "controller telemetry heartbeat gap")
    require(np.max(np.diff(p["sim_time_s"]))<=.1, "plant telemetry heartbeat gap")
    startup = c[c["mode"]=="nominal_ready"]
    tracking = c[c["mode"]=="tracking"]
    end = c[c["mode"]=="nominal_stand"]
    require(tracking["reference_frame"].max() == frames-1 and tracking["reference_finished"].any(),
            "reference not completed")
    # Controller's own readiness already includes 0.5 s stationary dwell.
    startup = startup[startup["wall_time_s"] >= startup["wall_time_s"][-1]-.6]
    end = end[end["wall_time_s"] >= end["wall_time_s"][-1]-3.1]
    require(startup["wall_time_s"][-1]-startup["wall_time_s"][0]>=.5 and startup["stand_confirmed"].all(),
            "startup standing not settled")
    require(end["wall_time_s"][-1]-end["wall_time_s"][0]>=3. and end["stand_confirmed"].all(),
            "terminal standing not settled for three seconds")
    nominal = np.asarray(meta["default_joint_pos"])
    initial_p, final_p = physical_window(p,startup), physical_window(p,end)
    require(stable_physics(initial_p,nominal), "initial support/stability")
    require(stable_physics(final_p,nominal), "terminal support/stability")
    require(final_p["sim_time_s"][-1]-final_p["sim_time_s"][0]>=3., "missing three-second physical return window")
    a = nearest_plant(p,tracking["lowstate_tick"])
    require(np.max(np.abs(a["lowstate_tick"]-tracking["lowstate_tick"])) <= 40,
            "missing corresponding controller heartbeat")
    frame = tracking["reference_frame"].astype(int)
    require(np.all((frame>=0)&(frame<frames)), "invalid reference frame")
    side = 0 if "_left_" in clip else 1
    stance, swing = ("left","right") if side==0 else ("right","left")
    pure = (phase[:,side]>.999)&(phase[:,1-side]<.001)
    swing_spheres = [i for i,n in enumerate(ref_names) if n.startswith(swing+"_ankle_roll_sphere_")]
    require(swing_spheres,"missing swing foot reference geometry")
    swing_z = ref_body_pos[:,swing_spheres,2].min(axis=1)
    # The reference starts with a low-amplitude weight-shift/toe-lift
    # preparation. Distinguish it from the sustained raised-foot plateau
    # using the reference geometry, not the observed contact outcomes.
    raised = pure & (swing_z - swing_z[0] >= .05)
    support_max_slip = 0.
    prep_swing_force = 0.
    observed = False
    for lo,hi in segments(pure):
        m = (frame>=lo+10)&(frame<hi-10)
        if not m.any():
            continue
        observed = True
        q = a[m]
        require(np.min(q[stance+"_ground_force_n"])>=10, "lost stance support")
        prep = ~raised[frame[m]]
        if prep.any():
            prep_swing_force = max(prep_swing_force,float(q[swing+"_ground_force_n"][prep].max()))
        support_max_slip = max(support_max_slip,float(q[stance+"_foot_xy_speed_m_s"].max()))
        require(np.max(q[stance+"_foot_xy_speed_m_s"])<.1,"stance foot sliding")
        xy = np.column_stack([q[stance+"_foot_x_m"],q[stance+"_foot_y_m"]])
        require(np.max(np.linalg.norm(xy-xy[0],axis=1))<.05,"stance foot drift")
    require(observed,"missing single-support evidence")
    fully_raised = a[raised[frame]]
    require(len(fully_raised)>=50 and np.max(fully_raised[swing+"_ground_force_n"])<10,
            "raised swing foot loaded or missing sustained raised-foot evidence")
    # Preserve an arm-settling check where the reference itself has settled.
    settled = pure & (np.abs(ref_dq[:,15:]).max(axis=1)<.1)
    lo,hi = max(segments(settled),key=lambda bounds: bounds[1]-bounds[0],default=(0,0))
    arm = a[(frame>=lo+10)&(frame<hi-10)]
    require(len(arm)>=30,"missing arm plateau evidence")
    arm_rms = float(np.sqrt(np.mean(matrix(arm,"dq")[:,15:]**2)))
    arm_drift = float(np.ptp(matrix(arm,"q")[:,15:],axis=0).max())
    require(arm_rms<.35 and arm_drift<.35,"arms not settled on single support plateau")
    return dict(clip=clip,success=True,failures=[],**base,
        terminal_rule=REVISION, final_joint_error_max_rad=float(np.max(np.abs(matrix(final_p,"q")[-1]-nominal))),
        physical_stand_hold_s=float(final_p["sim_time_s"][-1]-final_p["sim_time_s"][0]),
        support_max_slip_m_s=support_max_slip,preparatory_swing_force_max_n=prep_swing_force,
        plateau_arm_speed_rms_rad_s=arm_rms,
        plateau_arm_joint_drift_max_rad=arm_drift,
        evidence_dir=str(path.relative_to(ROOT)),
        evidence={name:record(path/name) for name in ("controller.csv","plant.csv","controller.log","plant.log",
            "controller.yaml","measurement_cutoff.tsv")},launcher_log=record(log))


def write_json(path,data):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--attach",action="store_true",help="attach only a completely passing report")
    args=parser.parse_args()
    b=args.bundle.resolve(); args.evidence=args.evidence.resolve()
    meta=json.loads((b/"params/config.json").read_text())
    manifest=json.loads((b/"bundle_manifest.json").read_text())
    for name,entry in manifest["files"].items():
        require(record(b/name)==entry,"bundle integrity changed: "+name)
    require(len(meta["selected_clips"])==len(set(meta["selected_clips"]))==10,"requires exactly ten references")
    direct = b == (ROOT/"single_support/policies/swinglinks3_24000_all1800_selected10")
    controller = NATIVE/"build/ddc_g1_ctrl" if direct else CONTROLLER
    profile = ROOT/"single_support/controller_24000.yaml" if direct else PROFILE
    # R4 exports a source JSON. The 24k author package supplies an indexed TSV
    # and a manifest binding the exact bytes of every referenced motion.
    if direct:
        table = ROOT/"single_support/latest24000_top10.tsv"
        with table.open() as file:
            rows = list(csv.DictReader(file, delimiter="\t"))
        require([row["index"] for row in rows] == [str(i) for i in range(1, 11)] and
                all(row["bundle"] == b.name for row in rows), "wrong top-ten numbering or bundle")
        clips = [row["clip"] for row in rows]
        playlist = yaml.safe_load((b/"motions/manifest.yaml").read_text())["clips"]
        require(clips == meta["selected_clips"] == [item["name"] for item in playlist],
                "author selection differs from the exported references")
        require(sha(table) == "2b65ce28ec956cb1c95dc701f1033120750807495509900612115dcddd996336",
                "24k selection table differs from the author package")
    else:
        require(sha(b/"source_selection.json") == meta["selection_sha256"], "source selection changed")
    for name,key in (("params/policy.onnx","policy_sha256"),("motions/motion_manifest.json","motion_manifest_sha256")):
        require(sha(b/name)==meta[key],"artifact mismatch: "+name)
    trials=[]
    for clip in meta["selected_clips"]:
        try:
            trial=inspect(b,meta,clip,args.evidence/(clip+".log"),profile,controller)
        except (OSError,ValueError,KeyError,IndexError) as exc:
            trial=dict(clip=clip,success=False,failures=[str(exc)])
        trials.append(trial)
        print(clip, "PASS" if trial["success"] else trial["failures"],flush=True)
    fields={key:meta[key] for key in ("checkpoint_sha256","policy_sha256","motion_manifest_sha256","selection_sha256")}
    fields.update(controller_sha256=sha(controller),simulator_sha256=sha(SIMULATOR))
    report=dict(schema="ddc_cpp_lifecycle_validation_v1",backend="cpp_loopback_dds",telemetry_schema="ddc_lifecycle_telemetry_v1",
        acceptance_revision=REVISION,profile_sha256=sha(profile),standing_policy_sha256=sha(STAND),
        num_clips=10,success_count=sum(t["success"] for t in trials),command_guards_enabled=True,
        reference_pose_freeze_used=False,hardware_used=False,clips=trials,**fields)
    if direct:
        report["selection_table_sha256"] = sha(table)
    write_json(args.evidence/"evaluation.json",report)
    require(report["success_count"]==10,"not all ten measured lifecycles qualified")
    if args.attach:
        # Bind actual measured results to current artifacts, never alter model bytes.
        report_path=b/"params/lifecycle_validation.json"
        write_json(report_path,report)
        meta.update(fields,validation_report_file="params/lifecycle_validation.json",validation_report_sha256=sha(report_path))
        write_json(b/"params/config.json",meta)
        manifest["simulator_sha256"]=fields["simulator_sha256"]
        for name in ("params/config.json","params/lifecycle_validation.json"):
            manifest["files"][name]=record(b/name)
        write_json(b/"bundle_manifest.json",manifest)
    print("10/10 measured lifecycles passed; hardware motion not tested")

if __name__=="__main__":
    main()
