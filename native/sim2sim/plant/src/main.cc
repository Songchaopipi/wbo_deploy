// Copyright 2021 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// !!! hack code: make glfw_adapter.window_ public
#define private public
#include "glfw_adapter.h"
#undef private

#include <chrono>
#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>
#include <array>
#include <fstream>
#include <iomanip>

#include <mujoco/mujoco.h>
#include "simulate.h"
#include "array_safety.h"
#include "unitree_sdk2_bridge.h"
#include "param.h"

#define MUJOCO_PLUGIN_DIR "mujoco_plugin"
#define NUM_MOTOR_IDL_GO 20

void *UnitreeSdk2BridgeThread(void *arg);

extern "C"
{
#if defined(_WIN32) || defined(__CYGWIN__)
#include <windows.h>
#else
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <sys/errno.h>
#include <unistd.h>
#endif
}

class ElasticBand
{
public:
  ElasticBand(){};
  void Advance(std::vector<double> x, std::vector<double> dx)
  {
    std::vector<double> delta_x = {0.0, 0.0, 0.0};
    delta_x[0] = point_[0] - x[0];
    delta_x[1] = point_[1] - x[1];
    delta_x[2] = point_[2] - x[2];
    double distance = sqrt(delta_x[0] * delta_x[0] + delta_x[1] * delta_x[1] + delta_x[2] * delta_x[2]);

    std::vector<double> direction = {0.0, 0.0, 0.0};
    direction[0] = delta_x[0] / distance;
    direction[1] = delta_x[1] / distance;
    direction[2] = delta_x[2] / distance;

    double v = dx[0] * direction[0] + dx[1] * direction[1] + dx[2] * direction[2];

    f_[0] = (stiffness_ * (distance - length_) - damping_ * v) * direction[0];
    f_[1] = (stiffness_ * (distance - length_) - damping_ * v) * direction[1];
    f_[2] = (stiffness_ * (distance - length_) - damping_ * v) * direction[2];
  }


  double stiffness_ = 200;
  double damping_ = 100;
  std::vector<double> point_ = {0, 0, 3};
  double length_ = 0.0;
  bool enable_ = true;
  std::vector<double> f_ = {0, 0, 0};
};
inline ElasticBand elastic_band;


namespace
{
  namespace mj = ::mujoco;
  namespace mju = ::mujoco::sample_util;

  // constants
  const double syncMisalign = 0.1;       // maximum mis-alignment before re-sync (simulation seconds)
  const double simRefreshFraction = 0.7; // fraction of refresh available for simulation
  const int kErrorLength = 1024;         // load error string length

  // model and data
  mjModel *m = nullptr;
  mjData *d = nullptr;
  mj::Simulate *active_sim = nullptr;
  std::atomic_bool headless_exit_requested{false};

  // control noise variables
  mjtNum *ctrlnoise = nullptr;

  std::vector<std::string> G1JointNames()
  {
    return {
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"};
  }

  void SetNamedJointPosition(const std::string &joint_name, double q)
  {
    const int joint_id = mj_name2id(m, mjOBJ_JOINT, joint_name.c_str());
    if (joint_id < 0)
    {
      std::cerr << "[unitree_mujoco] G1 stand pose missing joint: " << joint_name << std::endl;
      return;
    }
    const int qpos_adr = m->jnt_qposadr[joint_id];
    if (qpos_adr >= 0 && qpos_adr < m->nq)
    {
      d->qpos[qpos_adr] = q;
    }
  }

  void SetG1RootPose(double z)
  {
    for (int joint_id = 0; joint_id < m->njnt; ++joint_id)
    {
      if (m->jnt_type[joint_id] == mjJNT_FREE)
      {
        const int adr = m->jnt_qposadr[joint_id];
        if (adr >= 0 && adr + 6 < m->nq)
        {
          d->qpos[adr + 0] = 0.0;
          d->qpos[adr + 1] = 0.0;
          d->qpos[adr + 2] = z;
          d->qpos[adr + 3] = 1.0;
          d->qpos[adr + 4] = 0.0;
          d->qpos[adr + 5] = 0.0;
          d->qpos[adr + 6] = 0.0;
        }
        return;
      }
    }

    bool set_x = false;
    bool set_y = false;
    bool set_z = false;
    bool set_ball = false;
    for (int joint_id = 0; joint_id < m->njnt; ++joint_id)
    {
      const int adr = m->jnt_qposadr[joint_id];
      if (adr < 0 || adr >= m->nq)
      {
        continue;
      }
      if (m->jnt_type[joint_id] == mjJNT_SLIDE)
      {
        const double ax = m->jnt_axis[3 * joint_id + 0];
        const double ay = m->jnt_axis[3 * joint_id + 1];
        const double az = m->jnt_axis[3 * joint_id + 2];
        if (!set_x && std::abs(ax) > 0.5)
        {
          d->qpos[adr] = 0.0;
          set_x = true;
        }
        else if (!set_y && std::abs(ay) > 0.5)
        {
          d->qpos[adr] = 0.0;
          set_y = true;
        }
        else if (!set_z && std::abs(az) > 0.5)
        {
          d->qpos[adr] = z;
          set_z = true;
        }
      }
      else if (!set_ball && m->jnt_type[joint_id] == mjJNT_BALL && adr + 3 < m->nq)
      {
        d->qpos[adr + 0] = 1.0;
        d->qpos[adr + 1] = 0.0;
        d->qpos[adr + 2] = 0.0;
        d->qpos[adr + 3] = 0.0;
        set_ball = true;
      }
      if (set_x && set_y && set_z && set_ball)
      {
        return;
      }
    }
  }

  void ApplyStepExternalForces()
  {
    if (param::config.enable_elastic_band == 1 && elastic_band.enable_)
    {
      std::vector<double> x = {d->qpos[0], d->qpos[1], d->qpos[2]};
      std::vector<double> dx = {d->qvel[0], d->qvel[1], d->qvel[2]};
      elastic_band.Advance(x, dx);
      d->xfrc_applied[param::config.band_attached_link] = elastic_band.f_[0];
      d->xfrc_applied[param::config.band_attached_link + 1] = elastic_band.f_[1];
      d->xfrc_applied[param::config.band_attached_link + 2] = elastic_band.f_[2];
    }
  }

  bool BodyDescendsFrom(int body_id, int ancestor_id)
  {
    while (body_id > 0)
    {
      if (body_id == ancestor_id)
      {
        return true;
      }
      body_id = m->body_parentid[body_id];
    }
    return body_id == ancestor_id;
  }

  std::array<double, 2> CurrentFootNormalForces()
  {
    static const mjModel *cached_model = nullptr;
    static int left_foot_id = -1;
    static int right_foot_id = -1;
    if (cached_model != m)
    {
      cached_model = m;
      left_foot_id = mj_name2id(m, mjOBJ_BODY, "left_ankle_roll_link");
      right_foot_id = mj_name2id(m, mjOBJ_BODY, "right_ankle_roll_link");
    }

    std::array<double, 2> out{0.0, 0.0};
    for (int i = 0; i < d->ncon; ++i)
    {
      const mjContact &contact = d->contact[i];
      if (contact.geom1 < 0 || contact.geom1 >= m->ngeom ||
          contact.geom2 < 0 || contact.geom2 >= m->ngeom)
      {
        continue;
      }
      const int body1 = m->geom_bodyid[contact.geom1];
      const int body2 = m->geom_bodyid[contact.geom2];
      // Only external floor support, never foot-foot or foot-body collision.
      const bool floor1 = body1 == 0 && m->geom_type[contact.geom1] == mjGEOM_PLANE;
      const bool floor2 = body2 == 0 && m->geom_type[contact.geom2] == mjGEOM_PLANE;
      if (!floor1 && !floor2) continue;
      double force6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      mj_contactForce(m, d, i, force6);
      const double normal_force = std::abs(force6[0] * contact.frame[2] +
                                           force6[1] * contact.frame[5] +
                                           force6[2] * contact.frame[8]);
      if (left_foot_id >= 0 &&
          (BodyDescendsFrom(body1, left_foot_id) || BodyDescendsFrom(body2, left_foot_id)))
      {
        out[0] += normal_force;
      }
      if (right_foot_id >= 0 &&
          (BodyDescendsFrom(body1, right_foot_id) || BodyDescendsFrom(body2, right_foot_id)))
      {
        out[1] += normal_force;
      }
    }
    return out;
  }

  // Truth from native mjData, never controller-inferred support or a replayed pose.
  void WriteLifecycleTelemetry(const std::array<double, 2>& feet)
  {
    static std::ofstream csv;
    static bool initialized = false;
    static double last_time = -1.0;
    static std::vector<int> qadr, vadr;
    if (!initialized) {
      initialized = true;
      const char* path = std::getenv("WBC_DDC_PLANT_CSV");
      if (!path || !*path) return;
      csv.open(path);
      if (!csv) throw std::runtime_error("Cannot create WBC_DDC_PLANT_CSV");
      csv << "sim_time_s,lowstate_tick,command_ready,body_z_m,roll_rad,pitch_rad,root_speed_m_s,root_ang_speed_rad_s,left_ground_force_n,right_ground_force_n,left_floor_distance_m,right_floor_distance_m,forbidden_floor_count,arm_torso_count";
      for (const char* prefix : {"q", "dq", "command_target", "pvt_target", "raw_tau", "executed_tau"})
        for (int i=0;i<29;++i) csv << ',' << prefix << '_' << i;
      csv << ",pvt_hit_count,torque_clip_count,left_foot_x_m,left_foot_y_m,left_foot_z_m,right_foot_x_m,right_foot_y_m,right_foot_z_m,left_foot_xy_speed_m_s,right_foot_xy_speed_m_s\n";
      for (const auto& name:G1JointNames()) {
        const int j=mj_name2id(m,mjOBJ_JOINT,name.c_str());
        if(j<0) throw std::runtime_error("Lifecycle telemetry requires all 29 named G1 joints");
        qadr.push_back(m->jnt_qposadr[j]); vadr.push_back(m->jnt_dofadr[j]);
      }
    }
    if (!csv || d->time-last_time < 0.019999) return;
    last_time=d->time;
    int pelvis=mj_name2id(m,mjOBJ_BODY,"pelvis");
    int lf=mj_name2id(m,mjOBJ_BODY,"left_ankle_roll_link");
    int rf=mj_name2id(m,mjOBJ_BODY,"right_ankle_roll_link");
    int torso=mj_name2id(m,mjOBJ_BODY,"torso_link");
    if(pelvis<0 || lf<0 || rf<0) throw std::runtime_error("Missing G1 lifecycle body");
    const mjtNum* q=d->xquat+4*pelvis;
    const double roll=std::atan2(2*(q[0]*q[1]+q[2]*q[3]),1-2*(q[1]*q[1]+q[2]*q[2]));
    const double pitch=std::asin(std::clamp(2*(q[0]*q[2]-q[3]*q[1]),-1.0,1.0));
    mjtNum vel[6]; mj_objectVelocity(m,d,mjOBJ_BODY,pelvis,vel,0);
    double fd[2]={1e3,1e3};
    for(int g=0;g<m->ngeom;++g) {
      int side=BodyDescendsFrom(m->geom_bodyid[g],lf)?0:(BodyDescendsFrom(m->geom_bodyid[g],rf)?1:-1);
      if(side<0 || (!m->geom_contype[g] && !m->geom_conaffinity[g])) continue;
      for(int floor=0;floor<m->ngeom;++floor) if(m->geom_bodyid[floor]==0 && m->geom_type[floor]==mjGEOM_PLANE)
        fd[side]=std::min(fd[side],double(mj_geomDistance(m,d,g,floor,1e3,nullptr)));
    }
    int forbidden=0, arm_torso=0;
    for(int c=0;c<d->ncon;++c) {
      const auto& con=d->contact[c];
      if(con.geom1<0 || con.geom2<0) continue;
      int b1=m->geom_bodyid[con.geom1],b2=m->geom_bodyid[con.geom2];
      mjtNum f[6]; mj_contactForce(m,d,c,f);
      if(std::abs(f[0]) <= 5.0) continue;
      auto isfloor=[&](int geom,int body){return body==0 && m->geom_type[geom]==mjGEOM_PLANE;};
      int robot=isfloor(con.geom1,b1)?b2:(isfloor(con.geom2,b2)?b1:-1);
      if(robot>0 && !BodyDescendsFrom(robot,lf) && !BodyDescendsFrom(robot,rf)) ++forbidden;
      auto arm=[&](int b){const char* n=mj_id2name(m,mjOBJ_BODY,b); std::string name=n?n:"";
        return name.find("elbow")!=std::string::npos || name.find("wrist")!=std::string::npos || name.find("hand")!=std::string::npos || name.find("shoulder_yaw")!=std::string::npos;};
      if(torso>=0 && ((b1==torso && arm(b2)) || (b2==torso && arm(b1)))) ++arm_torso;
    }
    csv << std::setprecision(12) << d->time << ',' << std::llround(d->time/kUnitreeBridgePeriodS)
        << ',' << g_unitree_control_command_ready.load() << ',' << d->xpos[3*pelvis+2] << ',' << roll << ',' << pitch
        << ',' << std::sqrt(vel[3]*vel[3]+vel[4]*vel[4]+vel[5]*vel[5])
        << ',' << std::sqrt(vel[0]*vel[0]+vel[1]*vel[1]+vel[2]*vel[2])
        << ',' << feet[0] << ',' << feet[1] << ',' << fd[0] << ',' << fd[1] << ',' << forbidden << ',' << arm_torso;
    for(int i=0;i<29;++i) csv << ',' << d->qpos[qadr[i]];
    for(int i=0;i<29;++i) csv << ',' << d->qvel[vadr[i]];
    for(int i=0;i<29;++i) csv << ',' << g_command_target[i].load();
    for(int i=0;i<29;++i) csv << ',' << g_pvt_target[i].load();
    for(int i=0;i<29;++i) csv << ',' << g_raw_tau[i].load();
    for(int i=0;i<29;++i) csv << ',' << g_unitree_control_buffer[i].load();
    csv << ',' << g_pvt_hits.load() << ',' << g_torque_clips.load();
    for(int body:{lf,rf}) for(int axis=0;axis<3;++axis) csv << ',' << d->xpos[3*body+axis];
    for(int body:{lf,rf}) {mjtNum fv[6];mj_objectVelocity(m,d,mjOBJ_BODY,body,fv,0);csv << ',' << std::sqrt(fv[3]*fv[3]+fv[4]*fv[4]);}
    csv << '\n';
    csv.flush();
  }

  void PublishUnitreeSnapshot()
  {
    if (!m || !d)
    {
      return;
    }
    const std::array<double, 2> foot_force = CurrentFootNormalForces();
    WriteLifecycleTelemetry(foot_force);
    std::lock_guard<std::mutex> lock(g_unitree_snapshot_mutex);
    auto copy = [](std::vector<double> &target, const mjtNum *source, int count)
    {
      target.resize(static_cast<std::size_t>(count));
      std::copy(source, source + count, target.begin());
    };
    copy(g_unitree_snapshot.sensordata, d->sensordata, m->nsensordata);
    copy(g_unitree_snapshot.qpos, d->qpos, m->nq);
    copy(g_unitree_snapshot.qvel, d->qvel, m->nv);
    copy(g_unitree_snapshot.qfrc_actuator, d->qfrc_actuator, m->nv);
    copy(g_unitree_snapshot.xpos, d->xpos, 3 * m->nbody);
    copy(g_unitree_snapshot.cvel, d->cvel, 6 * m->nbody);
    g_unitree_snapshot.time = d->time;
    g_unitree_snapshot.foot_normal_force = foot_force;
    g_unitree_snapshot.valid = true;
  }

  void ApplyUnitreeControlBuffer()
  {
    const int count = std::min(m->nu, kUnitreeMaxActuators);
    for (int i = 0; i < count; ++i)
    {
      d->ctrl[i] = g_unitree_control_buffer[i].load(std::memory_order_relaxed);
    }
  }

  void ApplyG1StandPoseIfRequested()
  {
    if (!m || !d || param::config.init_stand_pose != 1 ||
        param::config.robot.find("g1") == std::string::npos)
    {
      return;
    }
    const std::vector<double> q_stand = {
        -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
        -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
        0.0, 0.0, 0.0,
        0.7, 0.0, 0.0, -0.5, 0.0, -0.5, 0.0,
        0.7, 0.0, 0.0, -0.5, 0.0, -0.5, 0.0};
    const std::vector<std::string> joint_names = G1JointNames();

    SetG1RootPose(param::config.init_root_z);
    for (std::size_t i = 0; i < joint_names.size() && i < q_stand.size(); ++i)
    {
      SetNamedJointPosition(joint_names[i], q_stand[i]);
    }
    d->time = 0.0;
    mju_zero(d->qvel, m->nv);
    mju_zero(d->qacc, m->nv);
    mju_zero(d->ctrl, m->nu);
    mju_zero(d->qfrc_applied, m->nv);
    mju_zero(d->xfrc_applied, 6 * m->nbody);
    g_unitree_control_command_ready.store(false);
    mj_forward(m, d);
    PublishUnitreeSnapshot();
    std::cout << "[unitree_mujoco] initialized G1 nominal stand pose"
              << " root_z=" << param::config.init_root_z << std::endl;
  }

  using Seconds = std::chrono::duration<double>;

  //---------------------------------------- plugin handling -----------------------------------------

  // return the path to the directory containing the current executable
  // used to determine the location of auto-loaded plugin libraries
  std::string getExecutableDir()
  {
#if defined(_WIN32) || defined(__CYGWIN__)
    constexpr char kPathSep = '\\';
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      DWORD buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        DWORD written = GetModuleFileNameA(nullptr, realpath.get(), buf_size);
        if (written < buf_size)
        {
          success = true;
        }
        else if (written == buf_size)
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
        else
        {
          std::cerr << "failed to retrieve executable path: " << GetLastError() << "\n";
          return "";
        }
      }
      return realpath.get();
    }();
#else
    constexpr char kPathSep = '/';
#if defined(__APPLE__)
    std::unique_ptr<char[]> buf(nullptr);
    {
      std::uint32_t buf_size = 0;
      _NSGetExecutablePath(nullptr, &buf_size);
      buf.reset(new char[buf_size]);
      if (!buf)
      {
        std::cerr << "cannot allocate memory to store executable path\n";
        return "";
      }
      if (_NSGetExecutablePath(buf.get(), &buf_size))
      {
        std::cerr << "unexpected error from _NSGetExecutablePath\n";
      }
    }
    const char *path = buf.get();
#else
    const char *path = "/proc/self/exe";
#endif
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      std::uint32_t buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        std::size_t written = readlink(path, realpath.get(), buf_size);
        if (written < buf_size)
        {
          realpath.get()[written] = '\0';
          success = true;
        }
        else if (written == -1)
        {
          if (errno == EINVAL)
          {
            // path is already not a symlink, just use it
            return path;
          }

          std::cerr << "error while resolving executable path: " << strerror(errno) << '\n';
          return "";
        }
        else
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
      }
      return realpath.get();
    }();
#endif

    if (realpath.empty())
    {
      return "";
    }

    for (std::size_t i = realpath.size() - 1; i > 0; --i)
    {
      if (realpath.c_str()[i] == kPathSep)
      {
        return realpath.substr(0, i);
      }
    }

    // don't scan through the entire file system's root
    return "";
  }

  // scan for libraries in the plugin directory to load additional plugins
  void scanPluginLibraries()
  {
    // check and print plugins that are linked directly into the executable
    int nplugin = mjp_pluginCount();
    if (nplugin)
    {
      std::printf("Built-in plugins:\n");
      for (int i = 0; i < nplugin; ++i)
      {
        std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
      }
    }

    // define platform-specific strings
#if defined(_WIN32) || defined(__CYGWIN__)
    const std::string sep = "\\";
#else
    const std::string sep = "/";
#endif

    // try to open the ${EXECDIR}/plugin directory
    // ${EXECDIR} is the directory containing the simulate binary itself
    const std::string executable_dir = getExecutableDir();
    if (executable_dir.empty())
    {
      return;
    }

    const std::string plugin_dir = getExecutableDir() + sep + MUJOCO_PLUGIN_DIR;
    mj_loadAllPluginLibraries(
        plugin_dir.c_str(), +[](const char *filename, int first, int count)
                            {
        std::printf("Plugins registered by library '%s':\n", filename);
        for (int i = first; i < first + count; ++i) {
          std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
        } });
  }

  //------------------------------------------- simulation -------------------------------------------

  mjModel *LoadModel(const char *file, mj::Simulate &sim)
  {
    // this copy is needed so that the mju::strlen call below compiles
    char filename[mj::Simulate::kMaxFilenameLength];
    mju::strcpy_arr(filename, file);

    // make sure filename is not empty
    if (!filename[0])
    {
      return nullptr;
    }

    // load and compile
    char loadError[kErrorLength] = "";
    mjModel *mnew = 0;
    if (mju::strlen_arr(filename) > 4 &&
        !std::strncmp(filename + mju::strlen_arr(filename) - 4, ".mjb",
                      mju::sizeof_arr(filename) - mju::strlen_arr(filename) + 4))
    {
      mnew = mj_loadModel(filename, nullptr);
      if (!mnew)
      {
        mju::strcpy_arr(loadError, "could not load binary model");
      }
    }
    else
    {
      mnew = mj_loadXML(filename, nullptr, loadError, kErrorLength);
      // remove trailing newline character from loadError
      if (loadError[0])
      {
        int error_length = mju::strlen_arr(loadError);
        if (loadError[error_length - 1] == '\n')
        {
          loadError[error_length - 1] = '\0';
        }
      }
    }

    mju::strcpy_arr(sim.load_error, loadError);

    if (!mnew)
    {
      std::printf("%s\n", loadError);
      return nullptr;
    }

    // compiler warning: print and pause
    if (loadError[0])
    {
      // mj_forward() below will print the warning message
      std::printf("Model compiled, but simulation warning (paused):\n  %s\n", loadError);
      sim.run = 0;
    }

    return mnew;
  }

  // simulate in background thread (while rendering in main thread)
  void PhysicsLoop(mj::Simulate &sim)
  {
    // cpu-sim syncronization point
    std::chrono::time_point<mj::Simulate::Clock> syncCPU;
    mjtNum syncSim = 0;
    const auto pausedStartCPU = mj::Simulate::Clock::now();
    bool auto_started = false;

    // ChannelFactory::Instance()->Init(0);
    // UnitreeDds ud(d);

    // run until asked to exit
    while (!sim.exitrequest.load())
    {
      if (sim.droploadrequest.load())
      {
        sim.LoadMessage(sim.dropfilename);
        mjModel *mnew = LoadModel(sim.dropfilename, sim);
        sim.droploadrequest.store(false);

        mjData *dnew = nullptr;
        if (mnew)
          dnew = mj_makeData(mnew);
        if (dnew)
        {
          sim.Load(mnew, dnew, sim.dropfilename);

          mj_deleteData(d);
          mj_deleteModel(m);

          m = mnew;
          d = dnew;
          ApplyG1StandPoseIfRequested();
          mj_forward(m, d);
          PublishUnitreeSnapshot();

          // allocate ctrlnoise
          free(ctrlnoise);
          ctrlnoise = (mjtNum *)malloc(sizeof(mjtNum) * m->nu);
          mju_zero(ctrlnoise, m->nu);
        }
        else
        {
          sim.LoadMessageClear();
        }
      }

      if (sim.uiloadrequest.load())
      {
        sim.uiloadrequest.fetch_sub(1);
        sim.LoadMessage(sim.filename);
        mjModel *mnew = LoadModel(sim.filename, sim);
        mjData *dnew = nullptr;
        if (mnew)
          dnew = mj_makeData(mnew);
        if (dnew)
        {
          sim.Load(mnew, dnew, sim.filename);

          mj_deleteData(d);
          mj_deleteModel(m);

          m = mnew;
          d = dnew;
          ApplyG1StandPoseIfRequested();
          mj_forward(m, d);
          PublishUnitreeSnapshot();

          // allocate ctrlnoise
          free(ctrlnoise);
          ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
          mju_zero(ctrlnoise, m->nu);
        }
        else
        {
          sim.LoadMessageClear();
        }
      }

      // sleep for 1 ms or yield, to let main thread run
      //  yield results in busy wait - which has better timing but kills battery life
      if (sim.run && sim.busywait)
      {
        std::this_thread::yield();
      }
      else
      {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      {
        // lock the sim mutex
        const std::unique_lock<std::recursive_mutex> lock(sim.mtx);

        // run only if model is present
        if (m)
        {
          if (!auto_started && !sim.run && param::config.auto_start_delay_s >= 0.0)
          {
            const double paused_elapsed =
                std::chrono::duration<double>(mj::Simulate::Clock::now() - pausedStartCPU).count();
            if (paused_elapsed >= param::config.auto_start_delay_s &&
                g_unitree_control_command_ready.load())
            {
              ApplyG1StandPoseIfRequested();
              sim.run = 1;
              auto_started = true;
              sim.speed_changed = true;
              std::cout << "[unitree_mujoco] auto start after " << paused_elapsed
                        << "s with LowCmd ready" << std::endl;
            }
          }

          // running
          if (sim.run)
          {
            bool stepped = false;

            // record cpu time at start of iteration
            const auto startCPU = mj::Simulate::Clock::now();

            // elapsed CPU and simulation time since last sync
            const auto elapsedCPU = startCPU - syncCPU;
            double elapsedSim = d->time - syncSim;

            // inject noise
            if (sim.ctrl_noise_std)
            {
              // convert rate and scale to discrete time (Ornstein–Uhlenbeck)
              mjtNum rate = mju_exp(-m->opt.timestep / mju_max(sim.ctrl_noise_rate, mjMINVAL));
              mjtNum scale = sim.ctrl_noise_std * mju_sqrt(1 - rate * rate);

              for (int i = 0; i < m->nu; i++)
              {
                // update noise
                ctrlnoise[i] = rate * ctrlnoise[i] + scale * mju_standardNormal(nullptr);

                // apply noise
                d->ctrl[i] = ctrlnoise[i];
              }
            }

            // requested slow-down factor
            double slowdown = 100 / sim.percentRealTime[sim.real_time_index];

            // misalignment condition: distance from target sim time is bigger than syncmisalign
            bool misaligned =
                mju_abs(Seconds(elapsedCPU).count() / slowdown - elapsedSim) > syncMisalign;

            // out-of-sync (for any reason): reset sync times, step
            if (elapsedSim < 0 || elapsedCPU.count() < 0 || syncCPU.time_since_epoch().count() == 0 ||
                misaligned || sim.speed_changed)
            {
              // re-sync
              syncCPU = startCPU;
              syncSim = d->time;
              sim.speed_changed = false;

              // run single step, let next iteration deal with timing
              ApplyUnitreeControlBuffer();
              ApplyStepExternalForces();
              mj_step(m, d);
              PublishUnitreeSnapshot();
              stepped = true;
            }

            // in-sync: step until ahead of cpu
            else
            {
              bool measured = false;
              mjtNum prevSim = d->time;

              double refreshTime = simRefreshFraction / sim.refresh_rate;

              // step while sim lags behind cpu and within refreshTime
              while (Seconds((d->time - syncSim) * slowdown) < mj::Simulate::Clock::now() - syncCPU &&
                     mj::Simulate::Clock::now() - startCPU < Seconds(refreshTime))
              {
                // measure slowdown before first step
                if (!measured && elapsedSim)
                {
                  sim.measured_slowdown =
                      std::chrono::duration<double>(elapsedCPU).count() / elapsedSim;
                  measured = true;
                }

                ApplyUnitreeControlBuffer();
                ApplyStepExternalForces();

                // call mj_step
                mj_step(m, d);
                PublishUnitreeSnapshot();
                stepped = true;

                // break if reset
                if (d->time < prevSim)
                {
                  break;
                }
              }
            }

            // save current state to history buffer
            if (stepped)
            {
              sim.AddToHistory();
            }
          }

          // paused
          else
          {
            // run mj_forward, to update rendering and joint sliders
            mj_forward(m, d);
            PublishUnitreeSnapshot();
            sim.speed_changed = true;
          }
        }
      } // release std::lock_guard<std::mutex>
    }
  }

  mjModel *LoadHeadlessModel(const char *filename)
  {
    char load_error[kErrorLength] = "";
    mjModel *loaded = nullptr;
    const std::string path(filename ? filename : "");
    if (path.size() > 4 && path.substr(path.size() - 4) == ".mjb")
    {
      loaded = mj_loadModel(path.c_str(), nullptr);
    }
    else if (!path.empty())
    {
      loaded = mj_loadXML(path.c_str(), nullptr, load_error, kErrorLength);
    }
    if (!loaded)
    {
      std::cerr << "[unitree_mujoco] headless model load failed: "
                << (load_error[0] ? load_error : path) << std::endl;
      return nullptr;
    }
    return loaded;
  }

  void HeadlessSignalHandler(int)
  {
    headless_exit_requested.store(true);
  }

  int RunHeadless(const char *filename)
  {
    std::signal(SIGINT, HeadlessSignalHandler);
    std::signal(SIGTERM, HeadlessSignalHandler);

    m = LoadHeadlessModel(filename);
    d = m ? mj_makeData(m) : nullptr;
    if (!m || !d)
    {
      mj_deleteData(d);
      mj_deleteModel(m);
      d = nullptr;
      m = nullptr;
      return 1;
    }

    ApplyG1StandPoseIfRequested();
    mj_forward(m, d);
    PublishUnitreeSnapshot();
    ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
    mju_zero(ctrlnoise, m->nu);

    std::thread unitree_thread(UnitreeSdk2BridgeThread, nullptr);
    unitree_thread.detach();
    std::cout << "[unitree_mujoco] headless real-time mode enabled; no GLFW window created"
              << std::endl;

    const auto paused_start = std::chrono::steady_clock::now();
    bool started = param::config.start_paused != 1;
    while (!headless_exit_requested.load() && !started)
    {
      const double elapsed = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - paused_start).count();
      if (param::config.auto_start_delay_s >= 0.0 &&
          elapsed >= param::config.auto_start_delay_s &&
          g_unitree_control_command_ready.load())
      {
        ApplyG1StandPoseIfRequested();
        started = true;
        std::cout << "[unitree_mujoco] headless auto start after " << elapsed
                  << "s with LowCmd ready" << std::endl;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    auto next_step = std::chrono::steady_clock::now();
    while (!headless_exit_requested.load())
    {
      ApplyUnitreeControlBuffer();
      ApplyStepExternalForces();
      mj_step(m, d);
      PublishUnitreeSnapshot();

      next_step += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(m->opt.timestep));
      const auto now = std::chrono::steady_clock::now();
      if (next_step + std::chrono::milliseconds(100) < now)
      {
        next_step = now;
      }
      std::this_thread::sleep_until(next_step);
    }

    // The detached DDS bridge owns references to m/d until process exit.
    // Let the OS reclaim them after the real-time loop stops.
    return 0;
  }
} // namespace

//-------------------------------------- physics_thread --------------------------------------------

void PhysicsThread(mj::Simulate *sim, const char *filename)
{
  // request loadmodel if file given (otherwise drag-and-drop)
  if (filename != nullptr)
  {
    sim->LoadMessage(filename);
    m = LoadModel(filename, *sim);
    if (m)
      d = mj_makeData(m);
    if (d)
    {
      sim->Load(m, d, filename);
      ApplyG1StandPoseIfRequested();
      mj_forward(m, d);
      if (!param::config.camera_track_body.empty())
      {
        const int camera_body = mj_name2id(
            m, mjOBJ_BODY, param::config.camera_track_body.c_str());
        if (camera_body < 0 || !std::isfinite(param::config.camera_azimuth) ||
            !std::isfinite(param::config.camera_elevation) ||
            !std::isfinite(param::config.camera_distance) ||
            param::config.camera_distance <= 0.0)
        {
          throw std::runtime_error("Invalid GUI tracking camera configuration");
        }
        const std::lock_guard<std::recursive_mutex> lock(sim->mtx);
        sim->cam.type = mjCAMERA_TRACKING;
        sim->cam.fixedcamid = -1;
        sim->cam.trackbodyid = camera_body;
        sim->cam.azimuth = param::config.camera_azimuth;
        sim->cam.elevation = param::config.camera_elevation;
        sim->cam.distance = param::config.camera_distance;
        mju_copy3(sim->cam.lookat, d->xpos + 3 * camera_body);
      }
      PublishUnitreeSnapshot();
      if (param::config.start_paused == 1)
      {
        sim->run = 0;
        if (param::config.auto_start_delay_s >= 0.0)
        {
          std::cout << "[unitree_mujoco] start paused; auto-start in "
                    << param::config.auto_start_delay_s << "s" << std::endl;
        }
        else
        {
          std::cout << "[unitree_mujoco] start paused; press Space in the MuJoCo window to run" << std::endl;
        }
      }

      // allocate ctrlnoise
      free(ctrlnoise);
      ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
      mju_zero(ctrlnoise, m->nu);
    }
    else
    {
      sim->LoadMessageClear();
    }
  }

  PhysicsLoop(*sim);

  // delete everything we allocated
  free(ctrlnoise);
  mj_deleteData(d);
  mj_deleteModel(m);

  exit(0);
}

void *UnitreeSdk2BridgeThread(void *arg)
{
  // Wait for mujoco data
  while (true)
  {
    if (d)
    {
      std::cout << "Mujoco data is prepared" << std::endl;
      break;
    }
    usleep(500000);
  }

  unitree::robot::ChannelFactory::Instance()->Init(param::config.domain_id, param::config.interface);


  int body_id = mj_name2id(m, mjOBJ_BODY, "torso_link");
  if (body_id < 0) {
    body_id = mj_name2id(m, mjOBJ_BODY, "base_link");
  }
  param::config.band_attached_link = 6 * body_id;
  
  std::unique_ptr<UnitreeSDK2BridgeBase> interface = nullptr;
  if (m->nu > NUM_MOTOR_IDL_GO) {
    interface = std::make_unique<G1Bridge>(m, d);
  } else {
    interface = std::make_unique<Go2Bridge>(m, d);
  }
  interface->start();
  
  while (true)
  {
    sleep(1);
  }
}
//------------------------------------------ main --------------------------------------------------

// machinery for replacing command line error by a macOS dialog box when running under Rosetta
#if defined(__APPLE__) && defined(__AVX__)
extern void DisplayErrorDialogBox(const char *title, const char *msg);
static const char *rosetta_error_msg = nullptr;
__attribute__((used, visibility("default"))) extern "C" void _mj_rosettaError(const char *msg)
{
  rosetta_error_msg = msg;
}
#endif

// user keyboard callback
void user_key_cb(GLFWwindow* window, int key, int scancode, int act, int mods) {
  if (act==GLFW_PRESS)
  {
    if(param::config.enable_elastic_band == 1) {
      if (key==GLFW_KEY_9) {
        elastic_band.enable_ = !elastic_band.enable_;
      } else if (key==GLFW_KEY_7 || key==GLFW_KEY_UP) {
        elastic_band.length_ -= 0.1;
      } else if (key==GLFW_KEY_8 || key==GLFW_KEY_DOWN) {
        elastic_band.length_ += 0.1;
      }
    }
    if(key==GLFW_KEY_BACKSPACE) {
      mj_resetData(m, d);
      ApplyG1StandPoseIfRequested();
      mj_forward(m, d);
      PublishUnitreeSnapshot();
    } else if (key==GLFW_KEY_SPACE) {
      (void)window;
      auto *sim = active_sim;
      if (sim) {
        if (!sim->run) {
          ApplyG1StandPoseIfRequested();
        }
        sim->run = 1 - sim->run;
        std::cout << "[unitree_mujoco] sim.run=" << sim->run << std::endl;
      }
    }
  }
}

// run event loop
int main(int argc, char **argv)
{

  // display an error if running on macOS under Rosetta 2
#if defined(__APPLE__) && defined(__AVX__)
  if (rosetta_error_msg)
  {
    DisplayErrorDialogBox("Rosetta 2 is not supported", rosetta_error_msg);
    std::exit(1);
  }
#endif

  // print version, check compatibility
  std::printf("MuJoCo version %s\n", mj_versionString());
  if (mjVERSION_HEADER != mj_version())
  {
    mju_error("Headers and library have different versions");
  }

  // scan for libraries in the plugin directory to load additional plugins
  scanPluginLibraries();

  mjvCamera cam;
  mjv_defaultCamera(&cam);

  mjvOption opt;
  mjv_defaultOption(&opt);

  mjvPerturb pert;
  mjv_defaultPerturb(&pert);

  // Load simulation configuration
  std::filesystem::path proj_dir = std::filesystem::path(getExecutableDir()).parent_path();
  param::config.load_from_yaml(proj_dir / "config.yaml");
  param::helper(argc, argv);
  if(param::config.robot_scene.is_relative()) {
    param::config.robot_scene = proj_dir.parent_path() / "unitree_robots" / param::config.robot / param::config.robot_scene;
  }

  if (param::config.headless)
  {
    return RunHeadless(param::config.robot_scene.c_str());
  }

  // simulate object encapsulates the UI
  auto sim = std::make_unique<mj::Simulate>(
    std::make_unique<mj::GlfwAdapter>(),
    &cam, &opt, &pert, /* is_passive = */ false);
  active_sim = sim.get();

  std::thread unitree_thread(UnitreeSdk2BridgeThread, nullptr);

  // start physics thread
  std::thread physicsthreadhandle(&PhysicsThread, sim.get(), param::config.robot_scene.c_str());
  // start simulation UI loop (blocking call)
  glfwSetKeyCallback(static_cast<mj::GlfwAdapter*>(sim->platform_ui.get())->window_,user_key_cb);
  sim->RenderLoop();
  physicsthreadhandle.join();

  pthread_exit(NULL);
  return 0;
}
