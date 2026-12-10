#include "supermimic_policy.h"
#include "WbcMotionLoader.h"
#include "cnpy.h"
#include <iostream>
#include <stdexcept>
#include <cmath>

void close(const std::vector<float>& actual,const float* expected,const char* label,float atol=3.e-5f) {
  for(size_t i=0;i<actual.size();++i)
    if(!std::isfinite(actual[i]) || std::abs(actual[i]-expected[i])>atol+2.e-5f*std::abs(expected[i]))
      throw std::runtime_error(std::string(label)+" column "+std::to_string(i)+" actual="+
        std::to_string(actual[i])+" expected="+std::to_string(expected[i]));
}
int main(int argc,char** argv) {
  try {
    if(argc!=2) throw std::runtime_error("usage: ddc_policy_test BUNDLE");
    std::string root=argv[1];
    const auto f=cnpy::npz_load(root+"/params/feature_parity.npz");
    wbc_deploy::SuperMimicPolicy policy(root,"ddc");
    policy.validateMotionFile(root+"/motions/reference.npz");
    const auto manifest=YAML::LoadFile(root+"/motions/manifest.yaml");
    for(const auto& clip:manifest["clips"]) policy.validateMotionFile(root+"/motions/"+clip["file"].as<std::string>());
    bool rejected=false;
    try { policy.validateMotionFile(root+"/params/feature_parity.npz"); } catch(const std::exception&) { rejected=true; }
    if(!rejected) throw std::runtime_error("mismatched goal/reference export was accepted");
    WbcMotionLoader motion(root+"/motions/reference.npz","torso_link",.02f);
    size_t n=f.at("snapshot_q").shape[0];
    for(size_t i=0;i<n;++i) {
      isaaclab::ArticulationData data;
      data.joint_pos=Eigen::Map<const Eigen::VectorXf>(f.at("snapshot_q").data<float>()+i*29,29);
      data.joint_vel=Eigen::Map<const Eigen::VectorXf>(f.at("snapshot_dq").data<float>()+i*29,29);
      const float* q=f.at("snapshot_quat").data<float>()+i*4;
      data.root_quat_w=Eigen::Quaternionf(q[0],q[1],q[2],q[3]);
      data.root_ang_vel_b=Eigen::Map<const Eigen::Vector3f>(f.at("snapshot_gyro").data<float>()+i*3);
      motion.update(f.at("snapshot_frame").data<int>()[i]*.02f+1.e-6f);
      policy.reset();
      auto obs=policy.observation(data,motion),goal=policy.goal(motion);
      if(obs.size()!=123 || goal.size()!=363) throw std::runtime_error("DDC dimensions");
      close(obs,f.at("expected_obs").data<float>()+i*123,"observation");
      close(goal,f.at("expected_goal").data<float>()+i*363,"goal");
      auto targets=policy.step(data,motion);
      close(targets,f.at("expected_targets").data<float>()+i*29,"target",2.e-4f);
      close(policy.observation(data,motion),f.at("expected_obs_after").data<float>()+i*123,"last action");
      if(policy.nominalLifecycle() && i==0) {
        policy.reset();
        const auto raw=data.root_quat_w;
        data.root_quat_w=Eigen::Quaternionf(Eigen::AngleAxisf(1.3f,Eigen::Vector3f::UnitZ()))*raw;
        const auto physical=data.root_quat_w;
        policy.alignHeading(data,motion);
        close(policy.observation(data,motion),f.at("expected_obs").data<float>(),"initial heading alignment");
        if((data.root_quat_w.coeffs()-physical.coeffs()).norm()>1.e-7f)throw std::runtime_error("heading alignment changed physical IMU");
      }
    }
    motion.update(motion.duration+10.f);
    if(policy.goal(motion).back()!=1.f) throw std::runtime_error("final goal must remain in stand stage");
    std::cout<<"DDC C++/training parity OK: "<<n<<" snapshots, WBO20 + torso6 + CoM4, recovery and standing hold\n";
    return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
