"""Synthetic-feedback FSM regression, isolated lo/186. No physical plant."""
import os, sys, time, subprocess
from pathlib import Path
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'walking'))
import g1_common as gc
from cyclonedds.domain import DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC
# Fixed, nonzero domain, loopback only.
domain=186
gc.init_dds(domain,'lo')
participant=DomainParticipant(domain)
state_pub=DataWriter(participant,Topic(participant,'rt/lowstate',LowState_))
reader=DataReader(participant,Topic(participant,'rt/lowcmd',LowCmd_))
config=next((ROOT/'single_support/logs/ddc_cpp_sim2sim').glob('20261210_013945*_sample_left_5924_mj'))/'controller.yaml'
env=os.environ.copy()
env['LD_LIBRARY_PATH']=':'.join([str(ROOT/'native/sdk-local/lib'),str(ROOT/'native/thirdparty/onnxruntime-linux-x64-1.22.0/lib'),env.get('LD_LIBRARY_PATH','')])
out=Path(__file__).parent/'prepare-loopback-controller.log'
state=unitree_hg_msg_dds__LowState_()
state.mode_machine=5
state.mode_pr=0
state.imu_state.quaternion=[1.,0.,0.,0.]
state.imu_state.gyroscope=[0.,0.,0.]
for motor in state.motor_state: motor.temperature=[30,30]
q=np.array(yaml.safe_load((ROOT/'native/config/policy/holosoma_g1_ppo/policy.yaml').read_text())['default_joint_pos'],float)
q[18]+=.65
crc=CRC()
cmd=None
tick=0
with out.open('w') as f:
 p=subprocess.Popen([str(ROOT/'native/build/wbc_g1_ctrl'),'--config',str(config),'--network','lo','--domain-id',str(domain)],cwd=ROOT/'native',env=env,stdout=f,stderr=subprocess.STDOUT)
 try:
  start=time.monotonic(); activated=None; prepared=False
  while time.monotonic()-start<12:
   t=time.monotonic()
   log=out.read_text()
   if 'FSM: Start Passive' in log and activated is None:activated=t+.3
   press=activated is not None and activated<=t<activated+.35
   state.wireless_remote[2],state.wireless_remote[3]=gc.keys_from_names(['L2','up'] if press else [])
   samples=reader.take(64)
   if samples:cmd=samples[-1]
   dq=np.zeros(29)
   if cmd is not None:
    target=np.array([m.q for m in cmd.motor_cmd[:29]])
    kp=np.array([m.kp for m in cmd.motor_cmd[:29]])
    dq=np.clip((target-q)*5.,-.5,.5)*(kp>0)
    q+=dq*.004
   for i,m in enumerate(state.motor_state[:29]):m.q=float(q[i]);m.dq=float(dq[i])
   tick+=8;state.tick=tick;state.crc=crc.Crc(state);state_pub.write(state)
   if 'supported preparation complete' in log:
    prepared=True
    if 'zero-speed stand settled' in log:break
   if p.poll() is not None:raise RuntimeError('controller exited: '+log)
   time.sleep(max(0.,t+.004-time.monotonic()))
  log=out.read_text()
  if not prepared or 'zero-speed stand settled' not in log:raise RuntimeError(log[-4000:])
  if 'Safety stop:' in log:raise RuntimeError(log[-4000:])
  print('PASS: out-of-envelope elbow -> supported preparation -> original Holosoma guard -> settled standing (synthetic feedback)')
 finally:
  p.terminate()
  try:p.wait(timeout=4)
  except subprocess.TimeoutExpired:p.kill();p.wait()
