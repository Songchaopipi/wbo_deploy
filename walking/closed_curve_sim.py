"""Proprioceptive closed-curve velocity-command replay, physical position for scoring only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=Path.home()/"tase_WBO_RL_round5/checkpoints/hw/sim2sim/walking"


def lobe(speed, yaw_rate, direction, dt):
    """Constant-curvature turn with identical velocity/turn-rate ramps and exact 2π command."""
    ramp=round(1.5/dt)
    plateau=round((2*math.pi/yaw_rate-1.5)/dt)
    phase=(np.arange(ramp)+.5)/ramp
    rise=.5-.5*np.cos(np.pi*phase)
    profile=np.concatenate((rise,np.ones(plateau),rise[::-1]))
    w=profile*(2*np.pi/(dt*profile.sum()))
    v=w*speed/yaw_rate
    return np.stack((v,np.zeros_like(v),direction*w),axis=1)


def schedule(speed, rate, direction, curve, dt):
    first=lobe(speed,rate,direction,dt)
    second=first if curve=="circle2" else lobe(speed,rate,-direction,dt)
    n=int(round(3/dt))
    commands=np.concatenate((np.zeros((n,3)),first,second,np.zeros((n,3))))
    headings=np.r_[0,np.cumsum(commands[:,2])*dt]
    average=(headings[:-1]+headings[1:])/2
    displacement=commands[:,0,None]*np.stack((np.cos(average),np.sin(average)),axis=1)*dt
    path=np.concatenate((np.zeros((1,2)),np.cumsum(displacement,axis=0)))
    return commands,path,headings,n,n+len(first),n+len(first)+len(second)


def replay(job):
    label,bundle,speed,rate,direction,curve,seed,output=job
    sys.path.insert(0,str(bundle))
    from deploy import PolicyRuntime,angle,yaw,imu_rotation
    runtime=PolicyRuntime(bundle)
    model=runtime.model
    state=mujoco.MjData(model)
    with np.load(bundle/"initial.npz") as data:
        state.qpos[:]=data["qpos"]
        state.qvel[:]=data["qvel"]
        ground_height=float(data["ground_z"])
    # All controllers share the same randomized local yaw and joint rates.
    rng=np.random.default_rng(seed)
    a=float(rng.uniform(-.035,.035))
    r=state.qpos[runtime.root_qadr+3:runtime.root_qadr+7]
    r[:]=[math.cos(a/2),0,0,math.sin(a/2)]
    state.qvel[runtime.vadr]+=rng.uniform(-.02,.02,len(runtime.vadr))
    mujoco.mj_forward(model,state)
    runtime.reset()
    commands,ref_path,ref_yaw,begin,middle,end=schedule(speed,rate,direction,curve,runtime.dt)
    q0=state.qpos[runtime.qadr].copy()
    origin=state.subtree_com[runtime.pelvis,:2].copy()
    def local(p):
        delta=p-origin
        return np.array([math.cos(a)*delta[0]+math.sin(a)*delta[1],-math.sin(a)*delta[0]+math.cos(a)*delta[1]])
    all_path=[local(state.subtree_com[runtime.pelvis,:2])]
    estimated=[]
    min_z=float("inf")
    fallen=False
    gait=(.8,.75)
    ground={i for i in range(model.ngeom) if model.geom_bodyid[i]==0}
    feet={i for i in range(model.ngeom) if "foot" in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or "")}
    for cmd in commands:
        packet=runtime.packet_from_sim(state)
        out=runtime.control(packet,cmd,gait)
        base_yaw=angle(yaw(imu_rotation(packet.quaternion_wxyz))-a)
        estimated.append((base_yaw,angle(out.whole_body_heading-a),angle(runtime.reference-a)))
        state.ctrl[runtime.actuators]=out.target_rad
        mujoco.mj_step(model,state,nstep=int(runtime.meta["decimation"]))
        mujoco.mj_fwdPosition(model,state)
        all_path.append(local(state.subtree_com[runtime.pelvis,:2]))
        min_z=min(min_z,float(state.xpos[runtime.pelvis,2]-ground_height))
        illegal=any(c.dist<=0 and ((c.geom1 in ground and c.geom2 not in ground|feet) or
                    (c.geom2 in ground and c.geom1 not in ground|feet)) for c in state.contact)
        if min_z<.5 or illegal or not np.isfinite(state.qpos).all():
            fallen=True
            break
    path=np.asarray(all_path)
    angles=np.asarray(estimated)
    complete=not fallen and len(path)==len(ref_path)
    dist=float(np.linalg.norm(np.diff(ref_path,axis=0),axis=1).sum())
    # Align translation to the start of the actual and ideal moving interval.
    shift=path[min(begin,len(path)-1)]
    path=path-shift
    if complete:
        real_path=path[begin:end+1]
        ideal_path=ref_path[begin:end+1]-ref_path[begin]
        first_error=float(np.linalg.norm(path[middle]))
        second_error=float(np.linalg.norm(path[end]))
        rms=float(np.sqrt(np.mean(np.sum((real_path-ideal_path)**2,axis=1))))
        # Yaw is the measured actor attitude; it is not an external feedback input.
        yaw_mae=float(np.degrees(np.mean(np.abs(np.arctan2(np.sin(angles[begin:end,1]-angles[begin:end,2]),
                                                        np.cos(angles[begin:end,1]-angles[begin:end,2]))))))
        q_rms=float(np.sqrt(np.mean((state.qpos[runtime.qadr]-q0)**2)))
    else:
        first_error=second_error=rms=yaw_mae=q_rms=None
    np.savez_compressed(output/f"{label}_{curve}_{speed:g}_{rate:g}_{direction}_{seed}.npz",actual_path=path,
                        reference_path=ref_path,actor_headings_rad=angles,command=commands,ref_heading=ref_yaw)
    return dict(policy=label,curve=curve,speed=speed,yaw_rate=rate,direction=direction,seed=seed,complete=complete,
                min_pelvis_z_m=min_z,reference_closure_m=float(np.linalg.norm(ref_path[end])),
                reference_distance_m=dist,first_lobe_error_m=first_error,closure_m=second_error,
                path_rmse_m=rms,nwbo_heading_mae_deg=yaw_mae,terminal_shape_rmse_rad=q_rms)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--output",type=Path,default=ROOT/"closed_curve_pilot")
    parser.add_argument("--nwbo-bundle",type=Path,default=None)
    parser.add_argument("--grid",nargs="+",default=["0.5:0.4","0.8:0.6"],help="speed:yaw-rate pairs")
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    jobs=[(g,(args.nwbo_bundle if g=="NWBO" and args.nwbo_bundle else args.source/b),s,w,d,c,i,args.output) for g,b in (("BASE-H","baseline"),("NWBO","nwbo_source"))
          for s,w in (tuple(map(float,x.split(":"))) for x in args.grid) for d in (-1,1) for c in ("circle2","figure8") for i in range(args.repeats)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows=list(pool.map(replay,jobs))
    with (args.output/"trials.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"trials":len(rows),"complete":sum(x["complete"] for x in rows)},indent=2))


if __name__=="__main__":
    main()
