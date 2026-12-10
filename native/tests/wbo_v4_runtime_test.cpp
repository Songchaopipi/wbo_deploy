#include "wbo_observation_runtime.h"
#include "bundle_integrity.h"
#include "onnxruntime_cxx_api.h"

#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unistd.h>

namespace {
void require(bool condition, const std::string& message)
{
  if (!condition) throw std::runtime_error(message);
}

void rejected(const std::function<void()>& operation, const std::string& expected)
{
  try { operation(); }
  catch (const std::exception& error) {
    require(std::string(error.what()).find(expected) != std::string::npos,
            "wrong rejection: " + std::string(error.what()));
    return;
  }
  throw std::runtime_error("expected rejection: " + expected);
}

Eigen::VectorXf vector(const YAML::Node& node)
{
  const auto values = node.as<std::vector<float>>();
  return Eigen::Map<const Eigen::VectorXf>(values.data(), values.size());
}

void close(const Eigen::MatrixXf& actual, const Eigen::MatrixXf& expected, const char* label)
{
  const float error = (actual - expected).cwiseAbs().maxCoeff();
  require(actual.allFinite() && error < 2.e-5f,
          std::string(label) + " parity error=" + std::to_string(error));
}
}  // namespace

int main()
{
  const auto temporary = std::filesystem::temp_directory_path()
    / ("wbo_v4_runtime_" + std::to_string(getpid()));
  try {
    require(std::string(OrtGetApiBase()->GetVersionString()).rfind("1.22.", 0) == 0,
            "test must use bundled ONNX Runtime 1.22");
    const std::filesystem::path assets(WBO_V4_ASSETS);
    const auto fixture = YAML::LoadFile((assets / "wbo_v4_parity.json").string());
    auto config = YAML::LoadFile((assets / "wbo_v4_export_report.json").string());
    config["orientation_observation_mode"] = "wbo";
    config["joint_names"] = YAML::Clone(fixture["joint_names"]);
    config["training_wbo_sha256"] = fixture["source_sha256"].as<std::string>();
    wbc_deploy::configureWboObservationRuntime(config, assets);
    require(wbc_deploy::wboObservationRuntimeEnabled(), "v4 dispatch not enabled");
    const auto cases = fixture["cases"];
    require(cases.IsSequence() && cases.size() >= 40, "missing real v4 parity cases");
    for (size_t i = 0; i < cases.size(); ++i) {
      const auto sample = cases[i];
      const Eigen::VectorXf q = vector(sample["q"]), dq = vector(sample["qdot"]);
      const Eigen::Quaternionf pelvis(Eigen::AngleAxisf(.7f, Eigen::Vector3f(1, 2, -1).normalized()));
      const Eigen::Vector3f gyro(.3f, -.2f, .8f);
      Eigen::Matrix3f rotation;
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
          rotation(row, column) = sample["rotation_bf"][row][column].as<float>();
        }
      }
      const auto actual = wbc_deploy::evaluateWboObservation(q, dq, pelvis, gyro);
      close(actual.rotation_w, pelvis.toRotationMatrix() * rotation, "world rotation");
      close(actual.angular_velocity_b, gyro + vector(sample["omega_relative_b"]), "pelvis omega");
      close(actual.projected_gravity, (pelvis.toRotationMatrix() * rotation).transpose()
            * Eigen::Vector3f(0, 0, -1), "projected gravity");
    }
    // Policy vectors may use another explicit order; the ONNX model stays canonical.
    auto permuted = YAML::Clone(config);
    auto names = config["joint_names"].as<std::vector<std::string>>();
    std::reverse(names.begin(), names.end());
    permuted["joint_names"] = names;
    wbc_deploy::configureWboObservationRuntime(permuted, assets);
    auto q = vector(cases[3]["q"]), dq = vector(cases[3]["qdot"]);
    const auto expected_omega = vector(cases[3]["omega_relative_b"]);
    q.reverseInPlace(); dq.reverseInPlace();
    close(wbc_deploy::evaluateWboObservation(q, dq, Eigen::Quaternionf::Identity(),
          Eigen::Vector3f::Zero()).angular_velocity_b, expected_omega, "joint remapping");

    auto bad = YAML::Clone(config);
    bad["wbo_model_sha256"] = std::string(64, '0');
    rejected([&] { wbc_deploy::configureWboObservationRuntime(bad, assets); }, "SHA256");
    bad = YAML::Clone(config); bad["training_wbo_sha256"] = std::string(64, '0');
    rejected([&] { wbc_deploy::configureWboObservationRuntime(bad, assets); }, "training WBO");
    bad = YAML::Clone(config); bad["wbo_source_sha256"] = std::string(64, '0');
    rejected([&] { wbc_deploy::configureWboObservationRuntime(bad, assets); }, "source SHA256");
    bad = YAML::Clone(config); bad["wbo_omega_frame"] = "world";
    rejected([&] { wbc_deploy::configureWboObservationRuntime(bad, assets); }, "pelvis");
    bad = YAML::Clone(config); bad["wbo_so3_jacobian"] = "right";
    rejected([&] { wbc_deploy::configureWboObservationRuntime(bad, assets); }, "left");
    bad = YAML::Clone(config); bad["wbo_source_file"] = "../wbo_model.pt";
    rejected([&] { wbc_deploy::configureWboObservationRuntime(bad, assets); }, "local");
    bad = YAML::Clone(config);
    const auto first = bad["wbo_joint_names"][0].as<std::string>();
    bad["wbo_joint_names"][0] = bad["wbo_joint_names"][1].as<std::string>();
    bad["wbo_joint_names"][1] = first;
    rejected([&] { wbc_deploy::configureWboObservationRuntime(bad, assets); }, "joint order");
    bad = YAML::Clone(config); bad["joint_names"][1] = bad["joint_names"][0].as<std::string>();
    rejected([&] { wbc_deploy::configureWboObservationRuntime(bad, assets); }, "duplicate");

    std::filesystem::create_directories(temporary);
    for (const auto* name : {"wbo_v4.onnx", "wbo_model.pt"}) {
      std::filesystem::copy_file(assets / name, temporary / name);
    }
    { std::ofstream changed(temporary / "wbo_model.pt", std::ios::app | std::ios::binary); changed << 'x'; }
    rejected([&] { wbc_deploy::configureWboObservationRuntime(config, temporary); }, "SHA256 mismatch: wbo_model.pt");
    std::filesystem::copy_file(assets / "wbo_model.pt", temporary / "wbo_model.pt",
                               std::filesystem::copy_options::overwrite_existing);
    { std::ofstream changed(temporary / "wbo_v4.onnx", std::ios::app | std::ios::binary); changed << 'x'; }
    rejected([&] { wbc_deploy::configureWboObservationRuntime(config, temporary); }, "SHA256 mismatch: wbo_v4.onnx");

    // Rehashed but incompatible embedded metadata must still be refused.
    std::ifstream original(assets / "wbo_v4.onnx", std::ios::binary);
    const std::string graph((std::istreambuf_iterator<char>(original)), {});
    for (const auto& change : std::vector<std::array<std::string, 3>>{
        {"nwbo_v4", "nwbo_v3", "model_family"},
        {"absolute_radians", "relative_radians", "input_coordinates"},
        {"pelvis_from_wbo", "world__from_wbo", "rotation_frame"}}) {
      auto mutated = graph;
      const auto offset = mutated.find(change[0]);
      require(offset != std::string::npos && change[0].size() == change[1].size(), "bad metadata mutation fixture");
      mutated.replace(offset, change[0].size(), change[1]);
      { std::ofstream changed(temporary / "wbo_v4.onnx", std::ios::binary); changed.write(mutated.data(), mutated.size()); }
      bad = YAML::Clone(config);
      bad["wbo_model_sha256"] = wbc_deploy::sha256File(temporary / "wbo_v4.onnx");
      rejected([&] { wbc_deploy::configureWboObservationRuntime(bad, temporary); }, change[2]);
    }
    std::filesystem::remove_all(temporary);

    wbc_deploy::configureWboObservationRuntime(config, assets);
    auto short_q = Eigen::VectorXf::Zero(28).eval();
    rejected([&] { wbc_deploy::evaluateWboObservation(short_q, short_q,
      Eigen::Quaternionf::Identity(), Eigen::Vector3f::Zero()); }, "joint vector");
    q = vector(cases[3]["q"]); dq = vector(cases[3]["qdot"]);
    q[0] = std::numeric_limits<float>::quiet_NaN();
    rejected([&] { wbc_deploy::evaluateWboObservation(q, dq,
      Eigen::Quaternionf::Identity(), Eigen::Vector3f::Zero()); }, "sensor data");
    // Otherwise an attacker can change external weights without changing the
    // single ONNX hash validated in the bundle manifest.
    names = config["joint_names"].as<std::vector<std::string>>();
    const auto working_directory = std::filesystem::current_path();
    std::filesystem::current_path(std::filesystem::path(WBO_V4_EXTERNAL_MODEL).parent_path());
    rejected([&] {
      wbc_deploy::WboObservationModel external(WBO_V4_EXTERNAL_MODEL, names, names);
    }, "self-contained");
    rejected([&] {
      wbc_deploy::WboObservationModel oversized(
        std::filesystem::path(WBO_V4_EXTERNAL_MODEL).parent_path() / "oversized_graph_tag.onnx", names, names);
    }, "malformed ONNX protobuf");
    std::filesystem::current_path(working_directory);
    std::cout << "NWBO-v4 ORT1.22 parity OK: " << cases.size()
              << " cases, frames, canonical/remapped joints and identity checks\n";
    return 0;
  } catch (const std::exception& error) {
    std::filesystem::remove_all(temporary);
    std::cerr << error.what() << '\n';
    return 1;
  }
}
