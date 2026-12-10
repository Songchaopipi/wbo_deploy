"""CPU NWBO policy adapter for IMU/encoder packets and native MuJoCo checks."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort


def angle(value):
    return float(math.atan2(math.sin(value), math.cos(value)))


def yaw(rotation):
    return float(math.atan2(rotation[1, 0], rotation[0, 0]))


def vector(value, size):
    out = np.asarray(value, dtype=np.float32)
    if out.shape != (size,) or not np.isfinite(out).all():
        raise ValueError(f"Expected {size} finite sensor values")
    return out


def imu_rotation(quaternion):
    norm = float(np.linalg.norm(quaternion))
    if abs(norm - 1.) > 1e-3:
        raise ValueError(f"Expected a unit wxyz quaternion, norm is {norm}")
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, quaternion.astype(np.float64) / norm)
    return r.reshape(3, 3)


@dataclass(frozen=True)
class SensorPacket:
    """Pelvis IMU and encoders, with joint order from the bundle metadata."""

    quaternion_wxyz: np.ndarray
    gyro_rad_s: np.ndarray
    joint_rad: np.ndarray
    joint_rate_rad_s: np.ndarray


@dataclass(frozen=True)
class PolicyStep:
    observation: np.ndarray
    action: np.ndarray
    target_rad: np.ndarray
    whole_body_heading: float


class PolicyRuntime:
    """Run deterministic ONNX inference from proprioception at the fixed control period."""

    def __init__(self, bundle: Path):
        self.meta = json.loads((bundle / "controller.json").read_text())
        self.model = mujoco.MjModel.from_binary_path(str(bundle / "scene.mjb"))
        self.nominal = mujoco.MjData(self.model)
        self.joints = [self.model.joint("robot/" + name).id for name in self.meta["joint_names"]]
        self.qadr = self.model.jnt_qposadr[self.joints]
        self.vadr = self.model.jnt_dofadr[self.joints]
        self.pelvis = self.model.body("robot/pelvis").id
        self.root_joint = int(self.model.body_jntadr[self.pelvis])
        self.root_qadr = int(self.model.jnt_qposadr[self.root_joint])
        self.root_vadr = int(self.model.jnt_dofadr[self.root_joint])
        if self.model.jnt_type[self.root_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("A free pelvis joint is required by the deployment contract")
        self.rest = vector(self.meta["default_q"], 29)
        self.rest_dq = vector(self.meta["default_dq"], 29)
        self.cam_std = vector(self.meta["cam_std"], 3)
        self.action_ids = np.asarray(self.meta["action_joint_indices"])
        self.upper_ids = np.asarray(self.meta["upper_joint_indices"], dtype=np.int64)
        self.n_action = len(self.action_ids)
        self.scale = vector(self.meta["action_scale"], self.n_action)
        self.offset = vector(self.meta["action_offset"], self.n_action)
        self.clip = self.meta["clip_actions"]
        self.bounds = self.meta["action_bounds"]
        self.dt = self.meta["step_dt"]
        self.kind = self.meta["task"]
        self.group = self.meta["group"]
        if self.group != "NWBO" and (self.kind != "N0" or self.group not in ("BASE-H", "Dynamic")):
            raise ValueError(f"Unsupported deployment feedback group: {self.group}")
        if self.meta["actor_width"] != {"N0": 113, "N1a": 147, "N1b": 181}[self.kind]:
            raise ValueError("Unsupported walking-family actor observation width")
        matches = [np.flatnonzero(self.model.actuator_trnid[:, 0] == joint) for joint in self.joints]
        if any(len(ids) != 1 for ids in matches):
            raise ValueError("Each actuator must serve exactly one encoder joint")
        self.actuators = [int(ids[0]) for ids in matches]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.actor = ort.InferenceSession(str(bundle / "actor.onnx"), opts, providers=["CPUExecutionProvider"])
        self.wbo = ort.InferenceSession(str(bundle / "nwbo.onnx"), opts, providers=["CPUExecutionProvider"])
        self.last_action = np.zeros(self.n_action, dtype=np.float32)
        self.reference = None
        self.step_index = 0

    def reset(self, initial_heading=None):
        """Initialize the episode heading from the first measured pelvis heading."""
        self.reference = initial_heading
        self.step_index = 0
        self.last_action.fill(0.)

    def momentum(self, raw_q, q, dq, gyro):
        # Evaluate the nominal rigid tree with measured attitudes and encoders.
        # World translation cancels from angular momentum about the COM.
        self.nominal.qpos[self.root_qadr + 3:self.root_qadr + 7] = raw_q
        self.nominal.qpos[self.qadr] = q
        self.nominal.qvel[self.root_vadr + 3:self.root_vadr + 6] = gyro
        self.nominal.qvel[self.vadr] = dq
        mujoco.mj_kinematics(self.model, self.nominal)
        mujoco.mj_comPos(self.model, self.nominal)
        mujoco.mj_comVel(self.model, self.nominal)
        mujoco.mj_subtreeVel(self.model, self.nominal)
        return self.nominal.subtree_angmom[self.pelvis].copy()

    def observe(self, packet, twist, gait, previous_action, reference_heading, step_index,
                upper_target=None, upper_preview=None):
        """Pack observations in training order using the deployed WBO and nominal CAM."""
        w = vector(packet.gyro_rad_s, 3)
        q = vector(packet.joint_rad, 29)
        dq = vector(packet.joint_rate_rad_s, 29)
        raw_q = vector(packet.quaternion_wxyz, 4)
        rb = imu_rotation(raw_q)
        twist = vector(twist, 3)
        gait = vector(gait, 2)
        if gait[0] <= 0:
            raise ValueError("Gait period must be greater than zero")
        rel_rotation, rel_rate = self.wbo.run(None, {"q": q[None, :], "dq": dq[None, :]})
        rf = rb @ rel_rotation[0]
        wf = rb @ (w + rel_rate[0])
        by, fy = yaw(rb), yaw(rf)
        relative_yaw = fy - by
        feedback_yaw = by if self.group == "BASE-H" else fy
        radians = np.clip(angle(feedback_yaw - reference_heading), -math.pi / 6., math.pi / 6.)
        own_sign = 1. if self.kind == "N0" else -1.
        h_world = self.momentum(raw_q, q, dq, w)
        c, s = math.cos(by), math.sin(by)
        h = np.array([c*h_world[0] + s*h_world[1], -s*h_world[0] + c*h_world[1], h_world[2]])
        phase = 2. * math.pi * (step_index * self.dt / gait[0])
        phase_features = [math.sin(phase), math.cos(phase)]
        if float(np.linalg.norm(twist[:2])) + abs(float(twist[2])) < .1:
            phase_features = [0., 0.]
        features = [
            w, -rb[2], twist, phase_features, q - self.rest, dq - self.rest_dq,
            vector(previous_action, self.n_action), gait, -rf[2], rf.T @ wf,
            [math.sin(relative_yaw), math.cos(relative_yaw)], h / self.cam_std,
            ([0., 0.] if self.group == "Dynamic" else [own_sign * math.sin(radians), math.cos(radians)]),
        ]
        if self.kind != "N0":
            features.append(vector(upper_preview, 51))
        if self.kind == "N1b":
            features.append(vector(upper_target, 17))
        observation = np.concatenate(features).astype(np.float32)
        return vector(observation, self.meta["actor_width"]), fy

    def infer(self, observation):
        raw = self.actor.run(None, {"obs": observation[None, :]})[0][0]
        return vector(raw, self.n_action)

    def targets(self, action, upper_target=None):
        """Map the actor action and the scripted N1a setpoints to joint angles."""
        scaled = action * self.scale + self.offset
        if self.bounds is not None:
            bounds = np.asarray(self.bounds, dtype=np.float32)
            scaled = np.clip(scaled, bounds[:, 0], bounds[:, 1])
        targets = self.rest.copy()
        targets[self.action_ids] = scaled
        if self.kind == "N1a":
            targets[self.upper_ids] = vector(upper_target, 17)
        return targets

    def integrate_reference(self, packet, yaw_rate):
        """Advance the episode reference using the policy control step."""
        if self.reference is None:
            self.reference = yaw(imu_rotation(vector(packet.quaternion_wxyz, 4)))
        elif self.step_index > 0:
            self.reference = angle(self.reference + self.dt * float(yaw_rate))
        return self.reference

    def control(self, packet, twist, gait, upper_target=None, upper_preview=None):
        self.integrate_reference(packet, twist[2])
        obs, fy = self.observe(
            packet, twist, gait, self.last_action, self.reference, self.step_index,
            upper_target, upper_preview,
        )
        action = self.infer(obs)
        self.last_action[:] = np.clip(action, -self.clip, self.clip) if self.clip is not None else action
        self.step_index += 1
        return PolicyStep(obs, action, self.targets(self.last_action, upper_target), fy)

    def packet_from_sim(self, data):
        """Encode only the signals that are available from the robot."""
        return SensorPacket(
            data.qpos[self.root_qadr + 3:self.root_qadr + 7],
            data.qvel[self.root_vadr + 3:self.root_vadr + 6],
            data.qpos[self.qadr], data.qvel[self.vadr],
        )
