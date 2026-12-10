#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace wbc_deploy
{

struct WboObservation
{
  Eigen::Matrix3f rotation_w = Eigen::Matrix3f::Identity();
  Eigen::Vector3f angular_velocity_b = Eigen::Vector3f::Zero();
  Eigen::Vector3f projected_gravity = Eigen::Vector3f::Zero();
};

enum class NeuralWboContract { CanonicalV4, SuperMimicTracking };

class WboObservationModel
{
public:
  // Neural maps consume absolute radians and perform their own normalization.
  WboObservationModel(
    const std::filesystem::path& onnx_path,
    const std::vector<std::string>& policy_joint_names,
    const std::vector<std::string>& model_joint_names,
    NeuralWboContract contract = NeuralWboContract::CanonicalV4);

  WboObservationModel(
    const std::filesystem::path& model_path,
    const std::vector<std::string>& policy_joint_names,
    const std::vector<std::string>& model_joint_names,
    int polynomial_degree,
    const std::string& so3_jacobian,
    const std::string& coefficient_key = "Theta");

  WboObservation evaluate(
    const Eigen::VectorXf& joint_position,
    const Eigen::VectorXf& joint_velocity,
    const Eigen::Quaternionf& base_quaternion_world,
    const Eigen::Vector3f& base_angular_velocity_body,
    const Eigen::Vector3f& gravity_world = Eigen::Vector3f(0.0f, 0.0f, -1.0f)) const;

private:
  struct NeuralSession;
  Eigen::VectorXf features(const Eigen::VectorXf& z) const;
  Eigen::VectorXf featureRates(
    const Eigen::VectorXf& z, const Eigen::VectorXf& zdot) const;

  std::vector<int> joint_indices_;
  std::shared_ptr<NeuralSession> neural_;
  std::size_t policy_joint_count_ = 0;
  int degree_ = 0;
  float jacobian_sign_ = 1.0f;
  Eigen::MatrixXf theta_;
  Eigen::VectorXf q_mean_;
  Eigen::VectorXf q_scale_;
  std::vector<std::vector<int>> monomials_;
};

}  // namespace wbc_deploy
