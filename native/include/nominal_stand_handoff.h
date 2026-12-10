#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace wbc_deploy {
// No elapsed-reference-time shortcut: measured posture, rates and support
// must remain valid throughout dwell and blend. Genuine safety faults remain
// under SafetySupervisor, independently of this normal-completion controller.
class NominalStandHandoff {
public:
  float joint_error=.08f, joint_speed=.25f, gyro_speed=.15f, tilt=.15f;
  double dwell_s=.5;
  void reset() { stable_=0.; ready_=false; nominal_=false; }
  bool update(const std::vector<float>& q,const std::vector<float>& dq,
      const std::vector<float>& gyro,const std::vector<float>& quat,
      const std::vector<float>& nominal,bool support,bool finished,double dt) {
    bool valid=q.size()==29 && dq.size()==29 && nominal.size()==29
      && gyro.size()==3 && quat.size()==4 && support && finished && std::isfinite(dt) && dt>0;
    float qnorm=0.f,gnorm=0.f;
    if(valid) {
      for(size_t i=0;i<29;++i)valid=valid && std::isfinite(q[i]) && std::isfinite(dq[i])
        && std::isfinite(nominal[i]) && std::abs(q[i]-nominal[i])<=joint_error && std::abs(dq[i])<=joint_speed;
      for(float g:gyro){valid=valid && std::isfinite(g);gnorm+=g*g;}
      for(float x:quat){valid=valid && std::isfinite(x);qnorm+=x*x;}
      valid=valid && qnorm>1.e-10f && gnorm<=gyro_speed*gyro_speed
        && 1.f-2.f*(quat[1]*quat[1]+quat[2]*quat[2])/qnorm>=std::cos(tilt);
    }
    if(!valid){reset();return false;}
    stable_+=dt;ready_=stable_+1.e-9>=dwell_s;return ready_;
  }
  std::vector<float> target(const std::vector<float>& policy,const std::vector<float>& nominal,double dt) {
    if(policy.size()!=29 || nominal.size()!=29)throw std::runtime_error("Nominal handoff requires all29 joints");
    // q0 is the desired physical pose, not an actuator command. The active
    // actor retains the support/gravity PD error while observing all feedback.
    // Reference is already the same nominal standing goal, so mode handoff
    // needs no command discontinuity or motor-residual interpolation.
    nominal_=ready_;return policy;
  }
  bool ready()const{return ready_;} bool nominalControl()const{return nominal_;}
private:
  double stable_=0.;bool ready_=false,nominal_=false;
};
}
