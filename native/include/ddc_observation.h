#pragma once
#include "isaaclab/assets/articulation/articulation.h"
#include "wbo_observation_model.h"
#include <yaml-cpp/yaml.h>
#include <vector>
class WbcMotionLoader;
namespace wbc_deploy {
// Encoder/IMU FK, with the exact training body-origin/mass convention.
// Absolute root translation and linear velocity cancel in the actor's CoM4.
class DdcObservation {
public:
  explicit DdcObservation(const YAML::Node& metadata);
  std::vector<float> compute(const isaaclab::ArticulationData&,const WbcMotionLoader&,
    const WboObservation&,const std::vector<float>& q0,const std::vector<float>& previous_action) const;
  // Quasi-static support OBSERVER, not a pressure sensor. Only consumed after
  // low measured joint/IMU rates and nominal posture have already been checked.
  bool bilateralSupportEstimate(const isaaclab::ArticulationData&) const;
private:
  std::vector<int> parents_,joints_;
  std::vector<Eigen::Vector3f> offset_,anchor_,axis_;
  std::vector<Eigen::Quaternionf> rotation_;
  std::vector<float> qpos0_,masses_;
  std::vector<Eigen::Vector3f> inertial_offset_;
  int torso_,left_,right_;
  float total_mass_;
};
}
