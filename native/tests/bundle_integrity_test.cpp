#include "bundle_integrity.h"

#include <openssl/evp.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

void writeFile(const std::filesystem::path& path, const std::string& contents)
{
    std::ofstream stream(path, std::ios::binary);
    stream << contents;
    require(static_cast<bool>(stream), "Test fixture write failed");
}

std::string digest(const std::string& contents)
{
    unsigned char value[EVP_MAX_MD_SIZE];
    unsigned int size = 0;
    require(EVP_Digest(contents.data(), contents.size(), value, &size, EVP_sha256(), nullptr) == 1,
        "Test fixture hash failed");
    std::ostringstream encoded;
    encoded << std::hex << std::setfill('0');
    for (unsigned int index = 0; index < size; ++index) {
        encoded << std::setw(2) << static_cast<unsigned int>(value[index]);
    }
    return encoded.str();
}

void expectRejected(const std::function<void()>& operation, const std::string& message)
{
    try {
        operation();
    } catch (const std::exception& error) {
        require(std::string(error.what()).find(message) != std::string::npos,
            "Wrong rejection message: " + std::string(error.what()));
        return;
    }
    throw std::runtime_error("Expected rejection: " + message);
}

struct Fixture {
    std::filesystem::path policy;
    YAML::Node deploy;
    YAML::Node manifest;

    void saveManifest()
    {
        YAML::Emitter emitter;
        emitter << YAML::Flow << manifest;
        writeFile(policy / "params/bundle_manifest.json", emitter.c_str());
    }
};

Fixture makeFixture(const std::filesystem::path& policy, const std::string& family)
{
    Fixture result;
    result.policy = policy;
    std::filesystem::create_directories(policy / "params");
    const bool wbo = family != "base";
    auto tracking = result.deploy["wbc_tracking"];
    tracking["orientation_observation_mode"] = wbo ? "wbo" : "base";
    tracking["actor_history_length"] = 1;
    tracking["wbc_command_dim"] = 68;
    if (wbo) tracking["wbo_model_file"] = "wbo_model.npz";
    std::vector<std::pair<std::string, int>> layout = {
        {"ref_base_height", 1}, {"ref_base_lin_vel_b", 3}, {"ref_base_ang_vel_b", 3},
        {"ref_gravity_b", 3}, {"ref_joint_pos", 29}, {"ref_joint_vel", 29},
        {"base_ang_vel", 3}, {"projected_gravity", 3}, {"joint_pos", 29},
        {"joint_vel", 29}, {"actions", 29}};
    if (family == "wbo_tracking") {
        layout.insert(layout.end(), {{"wbo_orientation_error", 3},
            {"wbo_yaw_error_sincos", 2}, {"wbo_angular_velocity_error_w", 3}});
    }
    for (const auto& term : layout) {
        tracking["training_observation_names"].push_back(term.first);
        for (int index = 0; index < term.second; ++index) {
            result.deploy["observations"][term.first]["scale"].push_back(1.0f);
        }
    }
    result.manifest["schema_version"] = "wbc_deploy_bundle_v1";
    result.manifest["family"] = family;
    result.manifest["orientation_observation_mode"] = wbo ? "wbo" : "base";
    result.manifest["observation_dim"] = family == "wbo_tracking" ? 169 : 161;
    result.manifest["action_dim"] = 29;
    result.manifest["reference_dim"] = 68;
    result.manifest["actor_history_length"] = 1;
    result.manifest["source_params"] = "/does/not/exist/on/robot";
    const auto addFile = [&](const std::string& name, const std::string& content) {
        writeFile(policy / "params" / name, content);
        result.manifest["files"][name]["size"] = content.size();
        result.manifest["files"][name]["sha256"] = digest(content);
    };
    addFile("config.yaml", "configuration");
    addFile("policy.onnx", wbo ? "WD-model" : "BF-model");
    if (wbo) addFile("wbo_model.npz", "WBO-artifact");
    result.saveManifest();
    return result;
}

}

int main()
{
    const auto root = std::filesystem::temp_directory_path()
        / ("wbc_bundle_integrity_" + std::to_string(getpid()));
    std::filesystem::remove_all(root);
    try {
        auto base = makeFixture(root / "base", "base");
        auto dynamics = makeFixture(root / "dynamics", "wbo_dynamics");
        auto tracking = makeFixture(root / "tracking", "wbo_tracking");
        for (const auto* fixture : {&base, &dynamics, &tracking}) {
            wbc_deploy::validateBundleIntegrity(fixture->policy, fixture->deploy, true);
        }
        std::filesystem::copy_file(dynamics.policy / "params/policy.onnx",
            base.policy / "params/policy.onnx", std::filesystem::copy_options::overwrite_existing);
        expectRejected([&] { wbc_deploy::validateBundleIntegrity(base.policy, base.deploy, true); },
            "SHA256 mismatch: policy.onnx");

        auto family = makeFixture(root / "family", "wbo_dynamics");
        family.manifest["family"] = "base";
        family.saveManifest();
        expectRejected([&] { wbc_deploy::validateBundleIntegrity(family.policy, family.deploy, true); },
            "manifest family conflicts");

        auto nan = makeFixture(root / "nan", "base");
        nan.manifest["observation_dim"] = ".nan";
        nan.saveManifest();
        expectRejected([&] { wbc_deploy::validateBundleIntegrity(nan.policy, nan.deploy, true); },
            "must be an unsigned integer");

        auto bad = makeFixture(root / "bad", "base");
        writeFile(bad.policy / "params/bundle_manifest.json", "{invalid-json: [");
        expectRejected([&] { wbc_deploy::validateBundleIntegrity(bad.policy, bad.deploy, true); },
            "invalid manifest");

        auto unsafe = makeFixture(root / "unsafe", "base");
        unsafe.manifest["files"]["../policy.onnx"] = unsafe.manifest["files"]["policy.onnx"];
        unsafe.manifest["files"].remove("policy.onnx");
        unsafe.saveManifest();
        expectRejected([&] { wbc_deploy::validateBundleIntegrity(unsafe.policy, unsafe.deploy, true); },
            "unsafe path");

        auto missing = makeFixture(root / "missing", "wbo_dynamics");
        std::filesystem::remove(missing.policy / "params/wbo_model.npz");
        expectRejected([&] { wbc_deploy::validateBundleIntegrity(missing.policy, missing.deploy, true); },
            "missing or nonlocal bundle file");

        auto legacy = makeFixture(root / "legacy", "base");
        std::filesystem::remove(legacy.policy / "params/bundle_manifest.json");
        wbc_deploy::validateBundleIntegrity(legacy.policy, legacy.deploy, false);
        expectRejected([&] { wbc_deploy::validateBundleIntegrity(legacy.policy, legacy.deploy, true); },
            "requires params/bundle_manifest.json");

        auto symlink = makeFixture(root / "symlink", "base");
        std::filesystem::rename(symlink.policy / "params/policy.onnx", root / "outside.onnx");
        std::filesystem::create_symlink(root / "outside.onnx", symlink.policy / "params/policy.onnx");
        expectRejected([&] { wbc_deploy::validateBundleIntegrity(symlink.policy, symlink.deploy, true); },
            "missing or nonlocal bundle file");

        auto moved = makeFixture(root / "original", "wbo_tracking");
        std::filesystem::rename(moved.policy, root / "relocated");
        wbc_deploy::validateBundleIntegrity(root / "relocated", moved.deploy, true);
        const auto motions = root / "motions";
        std::filesystem::create_directories(motions);
        const std::string playlist = "clips: [{name: idle, file: idle.npz}]\ndefault: idle\n";
        const std::string motion_data = "unchanged-reference-data";
        writeFile(motions / "manifest.yaml", playlist);
        writeFile(motions / "idle.npz", motion_data);
        YAML::Node motion_manifest;
        motion_manifest["schema_version"] = "wbc_motion_library_v1";
        motion_manifest["files"]["manifest.yaml"]["size"] = playlist.size();
        motion_manifest["files"]["manifest.yaml"]["sha256"] = digest(playlist);
        motion_manifest["files"]["idle.npz"]["size"] = motion_data.size();
        motion_manifest["files"]["idle.npz"]["sha256"] = digest(motion_data);
        writeFile(motions / "motion_manifest.json", YAML::Dump(motion_manifest));
        wbc_deploy::validateMotionLibraryIntegrity(motions, motions / "manifest.yaml", true);
        writeFile(motions / "idle.npz", "changed--reference-data");
        expectRejected([&] {
            wbc_deploy::validateMotionLibraryIntegrity(motions, motions / "manifest.yaml", true);
        }, "motion");
        std::filesystem::remove_all(root);
        std::cout << "Bundle integrity tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        std::filesystem::remove_all(root);
        return 1;
    }
}
