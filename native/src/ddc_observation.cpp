#include "ddc_observation.h"
#include "WbcMotionLoader.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
namespace wbc_deploy {
namespace {
void check(bool ok,const char* reason) { if(!ok) throw std::runtime_error(std::string("DDC: ")+reason); }
Eigen::Vector3f vec(const YAML::Node& n) {
  auto a=n.as<std::vector<float>>();
  check(a.size()==3,"invalid FK vector");
  Eigen::Vector3f v(a[0],a[1],a[2]); check(v.allFinite(),"nonfinite FK vector"); return v;
}
void put(std::vector<float>& o,const Eigen::Vector3f& v) { for(int i=0;i<3;++i)o.push_back(v[i]); }
}
DdcObservation::DdcObservation(const YAML::Node& m) {
  check(m["schema"].as<std::string>()=="ddc_fk_v1","unknown FK schema");
  parents_=m["parents"].as<std::vector<int>>(); joints_=m["joints"].as<std::vector<int>>();
  qpos0_=m["qpos0"].as<std::vector<float>>(); masses_=m["masses"].as<std::vector<float>>();
  const size_t n=parents_.size();
  check(n>1 && n<=64 && joints_.size()==n && qpos0_.size()==n && masses_.size()==n,"FK size mismatch");
  for(const char* key:{"body_pos","body_quat","joint_pos","joint_axis"}) check(m[key].size()==n,"FK metadata mismatch");
  torso_=m["torso"].as<int>(); auto feet=m["feet"].as<std::vector<int>>();
  check(feet.size()==2,"FK feet mismatch");left_=feet[0];right_=feet[1];
  for(int id:{torso_,left_,right_})check(id>=0 && id<static_cast<int>(n),"invalid FK body index");
  total_mass_=0;std::set<int> seen;
  for(size_t i=0;i<n;++i) {
    check((i==0 && parents_[i]==-1) || (i>0 && parents_[i]>=0 && parents_[i]<static_cast<int>(i)),"FK parent order");
    check(joints_[i]>=-1 && joints_[i]<29,"invalid FK joint");
    if(joints_[i]>=0)check(seen.insert(joints_[i]).second,"duplicate FK joint");
    check(std::isfinite(masses_[i]) && masses_[i]>=0 && std::isfinite(qpos0_[i]),"invalid FK mass/qpos0");
    total_mass_+=masses_[i];offset_.push_back(vec(m["body_pos"][i]));
    inertial_offset_.push_back(m["body_ipos"] ? vec(m["body_ipos"][i]) : Eigen::Vector3f::Zero());
    anchor_.push_back(vec(m["joint_pos"][i]));axis_.push_back(vec(m["joint_axis"][i]));
    auto q=m["body_quat"][i].as<std::vector<float>>();check(q.size()==4,"FK quaternion size");
    Eigen::Quaternionf quat(q[0],q[1],q[2],q[3]);
    check(quat.coeffs().allFinite() && std::abs(quat.norm()-1.f)<1.e-4f,"invalid FK quaternion");rotation_.push_back(quat.normalized());
    if(joints_[i]>=0)check(std::abs(axis_.back().norm()-1.f)<1.e-4f,"FK hinge axis must be unit");
  }
  check(seen.size()==29 && total_mass_>0,"FK must cover all G1 joints and body masses");
}

bool DdcObservation::bilateralSupportEstimate(const isaaclab::ArticulationData& d) const {
  if(d.joint_pos.size()!=29 || !d.joint_pos.allFinite()
      || !d.root_quat_w.coeffs().allFinite() || d.root_quat_w.norm()<1.e-6f) return false;
  const size_t n=parents_.size();
  std::vector<Eigen::Vector3f> p(n);std::vector<Eigen::Quaternionf> q(n);
  p[0].setZero();q[0]=d.root_quat_w.normalized();
  for(size_t i=1;i<n;++i) {
    const int parent=parents_[i];p[i]=p[parent]+q[parent]*offset_[i];q[i]=q[parent]*rotation_[i];
    if(joints_[i]>=0) {
      const Eigen::Vector3f anchor=p[i]+q[i]*anchor_[i];
      q[i]=q[i]*Eigen::Quaternionf(Eigen::AngleAxisf(d.joint_pos[joints_[i]]-qpos0_[i],axis_[i]));
      p[i]=anchor-q[i]*anchor_[i];
    }
  }
  // Both soles must be near horizontal and at the same height. Their actual
  // height above the floor is not sensed by HG LowState; this observer assumes
  // the declared flat-floor setup and is never called at high body/joint rates.
  if(std::abs(p[left_].z()-p[right_].z())>.015f
      || (q[left_]*Eigen::Vector3f::UnitZ()).z()<.95f
      || (q[right_]*Eigen::Vector3f::UnitZ()).z()<.95f) return false;
  Eigen::Vector3f com=Eigen::Vector3f::Zero();
  for(size_t i=0;i<n;++i)com+=masses_[i]*(p[i]+q[i]*inertial_offset_[i]);
  com/=total_mass_;
  const Eigen::Vector2f baseline=(p[left_]-p[right_]).head<2>();
  if(baseline.squaredNorm()<.0025f) return false;
  const float left_fraction=(com-p[right_]).head<2>().dot(baseline)/baseline.squaredNorm();
  if(left_fraction<.15f || left_fraction>.85f) return false;
  const Eigen::Vector2f center=(p[left_]+p[right_]).head<2>()*.5f;
  const Eigen::Vector2f foreaft(-baseline.y(),baseline.x());
  const float forward=(com.head<2>()-center).dot(foreaft.normalized());
  return std::abs(forward)<.07f;
}

std::vector<float> DdcObservation::compute(const isaaclab::ArticulationData& d,const WbcMotionLoader& m,
    const WboObservation& wbo,const std::vector<float>& q0,const std::vector<float>& previous) const {
  check(d.joint_pos.size()==29 && d.joint_vel.size()==29 && q0.size()==29 && previous.size()==29,"input dimension");
  check(d.root_quat_w.coeffs().allFinite() && d.root_quat_w.norm()>1.e-6f,"invalid pelvis quaternion");
  const auto base=d.root_quat_w.normalized();const Eigen::Matrix3f R=base.toRotationMatrix();
  const size_t n=parents_.size();
  std::vector<Eigen::Vector3f> p(n),v(n),w(n);std::vector<Eigen::Quaternionf> q(n);
  p[0].setZero();v[0].setZero();q[0]=base;w[0]=R*d.root_ang_vel_b;
  for(size_t i=1;i<n;++i) {
    const int parent=parents_[i];p[i]=p[parent]+q[parent]*offset_[i];q[i]=q[parent]*rotation_[i];
    if(joints_[i]>=0) {
      const auto anchor=(p[i]+q[i]*anchor_[i]).eval();const auto axis=(q[i]*axis_[i]).eval();
      q[i]=q[i]*Eigen::Quaternionf(Eigen::AngleAxisf(d.joint_pos[joints_[i]]-qpos0_[i],axis_[i]));
      p[i]=anchor-q[i]*anchor_[i];const auto dw=(axis*d.joint_vel[joints_[i]]).eval();
      w[i]=w[parent]+dw;v[i]=v[parent]+w[parent].cross(p[i]-p[parent])+dw.cross(p[i]-anchor);
    } else { w[i]=w[parent];v[i]=v[parent]+w[parent].cross(p[i]-p[parent]); }
  }
  Eigen::Vector3f com=Eigen::Vector3f::Zero(),comv=Eigen::Vector3f::Zero();
  for(size_t i=0;i<n;++i){ com+=masses_[i]*p[i];comv+=masses_[i]*v[i]; }
  com/=total_mass_;comv/=total_mass_;
  const bool both=std::abs(p[left_].z()-p[right_].z())<.03f;
  const int lower=p[left_].z()<p[right_].z()?left_:right_;
  Eigen::Vector3f center=both?((p[left_]+p[right_])*.5f).eval():p[lower];
  Eigen::Vector3f cv=both?((v[left_]+v[right_])*.5f).eval():v[lower];
  Eigen::Vector3f delta=com-center,vd=comv-cv;delta.z()=0;vd.z()=0;
  const Eigen::Vector3f bp=R.transpose()*delta,bv=R.transpose()*vd;
  const Eigen::Matrix3f torso_ref=m.anchor_quat_w().normalized().toRotationMatrix();
  const Eigen::Matrix3f relative=q[torso_].toRotationMatrix().transpose()*torso_ref;
  std::vector<float> out=previous;out.reserve(123);
  put(out,d.root_ang_vel_b);
  for(int i=0;i<29;++i)out.push_back(d.joint_pos[i]-q0[i]);
  for(int i=0;i<29;++i)out.push_back(d.joint_vel[i]);
  for(int r=0;r<3;++r)for(int c=0;c<2;++c)out.push_back(relative(r,c));
  put(out,-R.row(2).transpose());
  // WBO20: same frame and reference semantics as DDCSourceObservations.
  const float yaw=std::atan2(torso_ref(1,0),torso_ref(0,0));
  const Eigen::Matrix3f target=Eigen::AngleAxisf(yaw,Eigen::Vector3f::UnitZ()).toRotationMatrix();
  const auto refomega=m.anchor_ang_vel_w();
  put(out,wbo.projected_gravity);put(out,wbo.angular_velocity_b);put(out,-target.row(2).transpose());
  put(out,m.base_quat_w().normalized().conjugate()*refomega);
  Eigen::Quaternionf error(wbo.rotation_w.transpose()*target);error.normalize();
  if(error.w()<0)error.coeffs()*=-1;
  const float sine=error.vec().norm();
  put(out,error.vec()*(sine>1.e-8f?2.f*std::atan2(sine,error.w())/sine:2.f));
  const auto a=wbo.rotation_w.col(0).head<2>().eval(),b=target.col(0).head<2>().eval();
  const float heading=std::atan2(a.x()*b.y()-a.y()*b.x(),a.dot(b));
  out.push_back(std::sin(heading));out.push_back(std::cos(heading));
  put(out,wbo.rotation_w.transpose()*(refomega-R*wbo.angular_velocity_b));
  out.insert(out.end(),{bp.x(),bp.y(),bv.x(),bv.y()});
  check(out.size()==123,"observation dimension");
  for(float& value:out){check(std::isfinite(value),"nonfinite observation");value=std::clamp(value,-100.f,100.f);}
  return out;
}
}
