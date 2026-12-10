#include "ddc_observation.h"
#include <yaml-cpp/yaml.h>
#include <cassert>
#include <iostream>
int main(int argc,char**argv) {
  assert(argc==2);const std::string root=argv[1];
  auto config=YAML::LoadFile(root+"/params/config.json");
  auto metadata=YAML::LoadFile(root+"/params/fk.json");
  wbc_deploy::DdcObservation observer(metadata);
  isaaclab::ArticulationData d;auto q=config["default_joint_pos"].as<std::vector<float>>();
  d.joint_pos=Eigen::Map<Eigen::VectorXf>(q.data(),29);d.joint_vel=Eigen::VectorXf::Zero(29);
  d.root_quat_w=Eigen::Quaternionf::Identity();d.root_ang_vel_b=Eigen::Vector3f::Zero();
  assert(observer.bilateralSupportEstimate(d));
  // Same two flat soles but CoM outside the support region must also fail.
  auto shifted=YAML::Clone(metadata);
  if(!shifted["body_ipos"])
    for(size_t i=0;i<shifted["parents"].size();++i)shifted["body_ipos"].push_back(std::vector<float>{0,0,0});
  shifted["body_ipos"][shifted["torso"].as<int>()]=std::vector<float>{.8f,0,0};
  wbc_deploy::DdcObservation outside(shifted);
  assert(!outside.bilateralSupportEstimate(d));
  // A lifted, rotated or nonfinite foot configuration cannot be relabeled
  // as supported merely because the reference says double support.
  d.joint_pos[3]+=.8f;assert(!observer.bilateralSupportEstimate(d));
  d.joint_pos=Eigen::Map<Eigen::VectorXf>(q.data(),29);
  d.root_quat_w=Eigen::Quaternionf(Eigen::AngleAxisf(.4f,Eigen::Vector3f::UnitX()));
  assert(!observer.bilateralSupportEstimate(d));
  d.root_quat_w=Eigen::Quaternionf::Identity();d.joint_pos[0]=std::numeric_limits<float>::quiet_NaN();
  assert(!observer.bilateralSupportEstimate(d));
  std::cout<<"DDC quasi-static support observer: nominal accepted, single-foot lift/tilt/NaN rejected\n";
}
