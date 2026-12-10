#!/usr/bin/env python3
"""Matched N1a native-MuJoCo closed-curve replay with cyclic scripted upper-body targets.

No hardware, no training; position is used only for evaluation. The F0/F3
families have identical commands and initial state. F3 follows the training
waist-yaw / bilateral shoulder-roll ellipse at one-third amplitude, with
integer cycles and smooth phase ramps returning to neutral at each lobe.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "closed_curve_upper_results"
sys.path.insert(0, str(ROOT.parent / "walking"))
from closed_curve_sim import schedule
BUNDLE_ROOT = ROOT.parent / "comparisons" / "upper_body"
if not BUNDLE_ROOT.is_dir():
    BUNDLE_ROOT = RESULT / "bundles"
sys.path.insert(0, str(BUNDLE_ROOT / "BASE-H"))
from deploy import PolicyRuntime, angle, imu_rotation, yaw
from native import rotation_with_yaw

BUNDLES = {
    "BASE-H": BUNDLE_ROOT / "BASE-H",
    "NWBO": BUNDLE_ROOT / "NWBO",
    "H2-NWBO": ROOT / "policy",
}


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@lru_cache(maxsize=3)
def runtime_for(label):
    return PolicyRuntime(BUNDLES[label])


def upper_sequence(runtime, family, loop_dir, commands, begin, middle, end):
    dt = runtime.dt
    rest = runtime.rest[runtime.upper_ids]
    target = np.repeat(rest[None, :], len(commands)+1+round(.3/dt), axis=0)
    upper_names = [runtime.meta["joint_names"][i] for i in runtime.upper_ids]
    waist, left, right = [upper_names.index(n+"_joint") for n in
                          ("waist_yaw", "left_shoulder_roll", "right_shoulder_roll")]
    freq = []
    cycles = []
    for start, stop in ((begin, middle), (middle, end)):
        n = stop-start
        duration = n*dt
        count = max(1, round(.5*duration))
        ramp = min(round(.5/dt), n//2)
        rise = .5-.5*np.cos(np.pi*(np.arange(ramp)+.5)/ramp)
        weight = np.r_[rise, np.ones(n-2*ramp), rise[::-1]]
        phi = np.r_[0., np.cumsum(weight)/np.sum(weight)*2*np.pi*count]
        theta = np.pi + loop_dir*phi
        freq.append(count/duration)
        cycles.append(count)
        if family == "F3":
            target[start:stop+1, waist] += np.deg2rad(15)*np.sin(theta)
            outward = np.deg2rad(70/6)*(1.+np.cos(theta))
            target[start:stop+1, left] += outward
            target[start:stop+1, right] -= outward
            target[start] = rest
            target[stop] = rest
    ids = runtime.joints
    limits = runtime.model.jnt_range[np.asarray(ids)[runtime.upper_ids]]
    assert np.all(target >= limits[None,:,0]-1e-6) and np.all(target <= limits[None,:,1]+1e-6), "Script exceeds joint limits"
    return target, cycles, freq, (waist,left,right)


def audit_bundles(output):
    """Compare the complete controller/scene contract. Only actor/group may differ."""
    meta_fields = ("task","actor_width","decimation","step_dt","mujoco_version",
                   "joint_names","action_joint_indices","upper_joint_indices","default_q",
                   "default_dq","action_scale","action_offset","cam_std","action_bounds","clip_actions")
    dyn_fields = ("body_mass","body_inertia","body_ipos","body_iquat","jnt_range",
                  "body_pos","body_quat","jnt_pos","jnt_axis","jnt_type","jnt_qposadr",
                  "dof_damping","dof_armature","dof_frictionloss","actuator_gainprm",
                  "actuator_biasprm","actuator_trnid","actuator_gear","actuator_ctrlrange",
                  "actuator_forcerange","geom_friction","geom_pos","geom_quat","geom_size")
    base = runtime_for("BASE-H")
    stats = {}
    for label,path in BUNDLES.items():
        run = runtime_for(label)
        assert run.n_action==12 and run.meta["actor_width"]==147 and len(run.upper_ids)==17
        assert set(run.action_ids).isdisjoint(run.upper_ids) and len(set(run.action_ids)|set(run.upper_ids))==29
        for field in meta_fields:
            if run.meta[field] != base.meta[field]:
                raise ValueError(f"{label}: incompatible {field}")
        if run.meta["nwbo_sha256"] != base.meta["nwbo_sha256"]:
            raise ValueError("Different NWBO asset across groups")
        differences = {}
        for field in dyn_fields:
            a,b = getattr(run.model,field),getattr(base.model,field)
            differences[field] = float(np.max(np.abs(a-b))) if a.size else 0.
            if differences[field]>1e-6:
                raise ValueError(f"{label}: scene mismatch {field} {differences[field]}")
        init = np.load(path/"initial.npz")
        stats[label] = dict(checkpoint=run.meta["checkpoint"], sha256=run.meta["checkpoint_sha256"],
                            group=run.group, initial_hash=digest(init["qpos"],init["qvel"],init["ground_z"]),
                            dynamics_max_diffs=differences, obs=147, actions=12, preview=51)
    (output/"bundle_audit.json").write_text(json.dumps(stats,indent=2)+"\n")


def replay(job):
    label,speed,rate,direction,curve,seed,family,loop_dir,output = job
    runtime = runtime_for(label)
    model = runtime.model
    state = mujoco.MjData(model)
    # Freeze one common reset fixture, even if source bundle reset poses differ.
    with np.load(BUNDLES["BASE-H"]/"initial.npz") as init:
        state.qpos[:] = init["qpos"]
        state.qvel[:] = init["qvel"]
        ground_height = float(init["ground_z"])
    rng = np.random.default_rng(seed)
    a = float(rng.uniform(-.035,.035))
    qquat = state.qpos[runtime.root_qadr+3:runtime.root_qadr+7]
    qquat[:] = rotation_with_yaw(qquat.copy(),a)
    state.qvel[runtime.vadr] += rng.uniform(-.02,.02,len(runtime.vadr))
    initial_hash = digest(state.qpos,state.qvel)
    mujoco.mj_forward(model,state)
    runtime.reset()
    dt = runtime.dt
    commands,ref_path,ref_yaw,begin,middle,end = schedule(speed,rate,direction,curve,dt)
    targets,ncycles,freq,upper_axes = upper_sequence(runtime,family,loop_dir,commands,begin,middle,end)
    script_hash=digest(commands,targets)
    cmd_hash=digest(commands,ref_path,ref_yaw)
    origin = state.subtree_com[runtime.pelvis,:2].copy()
    c,s = math.cos(a),math.sin(a)
    local_mat = np.array([[c,s],[-s,c]])
    def local(p): return local_mat @ (p-origin)
    path = [local(state.subtree_com[runtime.pelvis,:2])]
    attitudes = []
    upper = []
    min_z = math.inf
    max_tilt = 0.
    reason = ""
    ground = {i for i in range(model.ngeom) if model.geom_bodyid[i]==0}
    feet = {i for i in range(model.ngeom) if "foot" in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or "")}
    gait=(.8,.75)
    preview_indices=np.rint(np.array([.1,.2,.3])/dt).astype(int)
    upper_qadr=runtime.qadr[runtime.upper_ids]
    for i,cmd in enumerate(commands):
        packet = runtime.packet_from_sim(state)
        preview = targets[i+preview_indices].reshape(51)
        out = runtime.control(packet,cmd,gait,targets[i],preview)
        rb = imu_rotation(packet.quaternion_wxyz)
        attitudes.append((angle(yaw(rb)-a),angle(out.whole_body_heading-a),angle(runtime.reference-a)))
        upper.append(state.qpos[upper_qadr].copy())
        state.ctrl[runtime.actuators]=out.target_rad
        mujoco.mj_step(model,state,nstep=int(runtime.meta["decimation"]))
        mujoco.mj_fwdPosition(model,state)
        path.append(local(state.subtree_com[runtime.pelvis,:2]))
        min_z=min(min_z,float(state.xpos[runtime.pelvis,2]-ground_height))
        max_tilt=max(max_tilt,float(np.arccos(np.clip(rb[2,2],-1,1))))
        illegal=any(contact.dist<=0 and ((contact.geom1 in ground and contact.geom2 not in ground|feet)
                                      or (contact.geom2 in ground and contact.geom1 not in ground|feet))
                    for contact in state.contact)
        if min_z<.5 or illegal or not np.isfinite(state.qpos).all():
            reason="low pelvis" if min_z<.5 else "non-foot ground contact" if illegal else "nonfinite"
            break
    path=np.asarray(path)
    angles=np.asarray(attitudes)
    upper=np.asarray(upper)
    complete=not reason and len(path)==len(ref_path)
    shift=path[min(begin,len(path)-1)].copy()
    path-=shift
    attained_end=min(end,len(path)-1)
    moving=attained_end-begin
    real_dist=float(np.linalg.norm(np.diff(path[begin:attained_end+1],axis=0),axis=1).sum()) if moving>0 else None
    window=slice(begin,attained_end)
    def mae(column):
        if moving<=0: return None
        e=angles[window,column]-angles[window,2]
        return float(np.rad2deg(np.mean(np.abs(np.arctan2(np.sin(e),np.cos(e))))))
    actual_amp=np.rad2deg(np.ptp(upper[window],axis=0)) if moving>0 else np.zeros(17)
    command_amp=np.rad2deg(np.ptp(targets[begin:end],axis=0))
    root_name=f"{label}_{curve}_{speed:g}_{rate:g}_{direction}_{seed}_{family}_{loop_dir}"
    np.savez_compressed(output/"raw"/(root_name+".npz"),actual_path=path,
        reference_path=ref_path,actor_headings_rad=angles,commands=commands,reference_heading=ref_yaw,
        upper_angle_rad=upper,upper_target_rad=targets,phase_indices=[begin,middle,end],dt=dt)
    return dict(policy=label,curve=curve,speed=speed,yaw_rate=rate,direction=direction,seed=seed,
        family=family,upper_loop_dir=loop_dir,complete=complete,fall_reason=reason,steps=len(angles),
        min_pelvis_z_m=min_z,max_pelvis_tilt_deg=float(np.rad2deg(max_tilt)),
        reference_closure_m=float(np.linalg.norm(ref_path[end])),reference_duration_s=(end-begin)*dt,
        reference_distance_m=float(np.linalg.norm(np.diff(ref_path[begin:end+1],axis=0),axis=1).sum()),
        first_lobe_error_m=float(np.linalg.norm(path[middle])) if len(path)>middle else None,
        closure_m=float(np.linalg.norm(path[end])) if len(path)>end else None,
        stop_closure_m=float(np.linalg.norm(path[-1])) if complete else None,
        path_rmse_m=float(np.sqrt(np.mean(np.sum((path[window]-ref_path[window])**2,axis=1)))) if moving>0 else None,
        measured_speed_mps=real_dist/(moving*dt) if moving>0 else None,
        base_heading_mae_deg=mae(0),nwbo_heading_mae_deg=mae(1),
        upper_rmse_deg=float(np.rad2deg(np.sqrt(np.mean((upper[window]-targets[window])**2)))) if moving>0 else None,
        waist_actual_ptp_deg=float(actual_amp[upper_axes[0]]),
        shoulder_l_actual_ptp_deg=float(actual_amp[upper_axes[1]]),
        shoulder_r_actual_ptp_deg=float(actual_amp[upper_axes[2]]),
        waist_cmd_ptp_deg=float(command_amp[upper_axes[0]]),
        shoulder_cmd_ptp_deg=float(command_amp[upper_axes[1]]),
        upper_cycles=ncycles[0],upper_frequency_hz=freq[0],
        first_loop_shape_error_deg=float(np.rad2deg(np.sqrt(np.mean((upper[middle]-targets[middle])**2)))) if len(upper)>middle else None,
        command_sha256=cmd_hash,initial_sha256=initial_hash,script_sha256=script_hash,
        checkpoint_sha256=runtime.meta["checkpoint_sha256"],raw_file=root_name+".npz")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=RESULT)
    p.add_argument("--grid",nargs="+",default=["1.0:0.8","1.2:0.8","1.2:1.2","1.5:1.2"])
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--jobs",type=int,default=10)
    p.add_argument("--policies",nargs="+",choices=list(BUNDLES),default=list(BUNDLES))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"raw").mkdir(exist_ok=True)
    audit_bundles(args.output)
    # Avoid sharing initialized ONNX sessions with subprocesses.
    runtime_for.cache_clear()
    grid=[tuple(map(float,x.split(":"))) for x in args.grid]
    jobs=[(label,speed,rate,direction,curve,seed,family,1 if seed%2==0 else -1,args.output)
          for speed,rate in grid for curve in ("circle2","figure8") for direction in (-1,1)
          for seed in range(args.repeats) for family in ("F0","F3") for label in args.policies]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool, (args.output/"trials.csv").open("w",newline="") as f:
        for row in pool.map(replay,jobs):
            if not rows:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            rows.append(row)
            if len(rows)%12==0: print(f"{len(rows)}/{len(jobs)} trials",flush=True)
    keys=("curve","speed","yaw_rate","direction","seed","family","upper_loop_dir")
    groups={}
    for row in rows: groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    for group in groups.values():
        assert len(group)==len(args.policies)
        for key in ("command_sha256","initial_sha256","script_sha256"):
            assert len({row[key] for row in group})==1,key
    print(json.dumps(dict(trials=len(rows),completed=sum(r["complete"] for r in rows),
                          exact_pair_groups=len(groups)),indent=2))
    (args.output/"pairing.json").write_text(json.dumps(dict(trials=len(rows),exact_pairs=len(groups),
        policies=args.policies,command_initial_script_hash_equal=True),indent=2)+"\n")


if __name__=="__main__":
    main()
