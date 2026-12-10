#include "wbo_observation_runtime.h"
#include "bundle_integrity.h"

#include <spdlog/spdlog.h>

#include <memory>
#include <stdexcept>

namespace wbc_deploy
{
namespace
{

std::unique_ptr<WboObservationModel> g_model;

std::vector<std::string> requiredStrings(
  const YAML::Node& config, const char* key)
{
  if (!config[key] || !config[key].IsSequence()) {
    throw std::runtime_error(std::string("WBO config requires sequence '") + key + "'");
  }
  return config[key].as<std::vector<std::string>>();
}

}  // namespace

std::unique_ptr<WboObservationModel> loadNeuralWboObservationModel(
  const YAML::Node& config, const std::filesystem::path& params_dir)
{
  const auto require = [](bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("NWBO-v4: " + message);
  };
  require(config["wbo_model_family"].as<std::string>() == "nwbo_v4", "invalid model family");
  require(config["wbo_source_sha256"].as<std::string>()
    == "41eb30bc8e29807ca4f37b3a889038a868d367c3101a5e1951a9cf9d6eab3f02", "source SHA256 is not canonical v4");
  require(config["training_wbo_sha256"].as<std::string>() == config["wbo_source_sha256"].as<std::string>(),
    "training WBO SHA256 differs from source model");
  require(config["wbo_so3_jacobian"].as<std::string>() == "left", "requires left SO(3) Jacobian");
  require(config["wbo_omega_frame"].as<std::string>() == "pelvis", "requires pelvis angular velocity frame");
  for (const auto* field : {"imu_body", "gyro_frame"}) {
    require(!config[field] || config[field].as<std::string>() == "pelvis", std::string(field) + " must be pelvis");
  }
  require(!config["quaternion_order"] || config["quaternion_order"].as<std::string>() == "wxyz", "requires wxyz quaternion order");
  for (const auto* field : {"wbo_model_file", "wbo_source_file"}) {
    const std::string filename = config[field].as<std::string>();
    const std::filesystem::path path(filename);
    const auto expected = std::string(field) == "wbo_model_file" ? "wbo_v4.onnx" : "wbo_model.pt";
    require(filename == expected && path == path.filename(), std::string(field) + " must be local " + expected);
    const auto actual = params_dir / path;
    require(!std::filesystem::is_symlink(actual) && std::filesystem::is_regular_file(actual), "missing or nonlocal " + filename);
    const auto hash_field = std::string(field) == "wbo_model_file" ? "wbo_model_sha256" : "wbo_source_sha256";
    require(sha256File(actual) == config[hash_field].as<std::string>(), "SHA256 mismatch: " + filename);
  }
  return std::make_unique<WboObservationModel>(params_dir / "wbo_v4.onnx",
    requiredStrings(config, "joint_names"), requiredStrings(config, "wbo_joint_names"));
}

void configureWboObservationRuntime(
  const YAML::Node& tracking_config,
  const std::filesystem::path& policy_params_dir)
{
  g_model.reset();
  const std::string mode = tracking_config
    ? tracking_config["orientation_observation_mode"].as<std::string>("base")
    : "base";
  if (mode == "base") {
    g_model.reset();
    spdlog::info("Policy orientation observations: base frame");
    return;
  }
  if (mode != "wbo") {
    throw std::runtime_error("Unsupported orientation observation mode: " + mode);
  }
  const auto family = tracking_config["wbo_model_family"].as<std::string>("polynomial");
  if (family != "polynomial" && family != "legacy_polynomial" && family != "nwbo_v4") {
    throw std::runtime_error("Unsupported WBO model family: " + family);
  }
  if (family == "nwbo_v4") {
    g_model = loadNeuralWboObservationModel(tracking_config, policy_params_dir);
    spdlog::info("Policy orientation observations: NWBO-v4 ({})", policy_params_dir.string());
    return;
  }

  if (!tracking_config["wbo_model_file"]) {
    throw std::runtime_error("WBO policy config is missing wbo_model_file");
  }
  std::filesystem::path model_path =
    tracking_config["wbo_model_file"].as<std::string>();
  if (model_path.is_relative()) model_path = policy_params_dir / model_path;
  if (!std::filesystem::is_regular_file(model_path)) {
    throw std::runtime_error("WBO observation model not found: " + model_path.string());
  }

  g_model = std::make_unique<WboObservationModel>(
    model_path,
    requiredStrings(tracking_config, "joint_names"),
    requiredStrings(tracking_config, "wbo_joint_names"),
    tracking_config["wbo_polynomial_degree"].as<int>(),
    tracking_config["wbo_so3_jacobian"].as<std::string>());
  spdlog::info("Policy orientation observations: WBO ({})", model_path.string());
}

bool wboObservationRuntimeEnabled()
{
  return static_cast<bool>(g_model);
}

WboObservation evaluateWboObservation(
  const Eigen::VectorXf& joint_position,
  const Eigen::VectorXf& joint_velocity,
  const Eigen::Quaternionf& base_quaternion_world,
  const Eigen::Vector3f& base_angular_velocity_body)
{
  if (!g_model) {
    throw std::runtime_error("WBO observation requested for a base-observation policy");
  }
  return g_model->evaluate(
    joint_position,
    joint_velocity,
    base_quaternion_world,
    base_angular_velocity_body);
}

}  // namespace wbc_deploy
