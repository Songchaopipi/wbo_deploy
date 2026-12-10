#include "bundle_integrity.h"

#include <openssl/evp.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace wbc_deploy {
namespace {

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error("Policy bundle integrity: " + message);
}

void uniqueKeys(const YAML::Node& node, const std::string& label)
{
    require(node.IsMap(), label + " must be a mapping");
    std::set<std::string> keys;
    for (const auto& entry : node) {
        require(entry.first.IsScalar(), label + " has a nonscalar key");
        const auto key = entry.first.as<std::string>();
        require(keys.insert(key).second, label + " has duplicate key " + key);
    }
}

std::uintmax_t unsignedValue(const YAML::Node& node, const std::string& label)
{
    require(node.IsScalar(), label + " must be an unsigned integer");
    const auto value = node.as<std::string>();
    require(!value.empty() && std::all_of(value.begin(), value.end(),
        [](char character) { return character >= '0' && character <= '9'; }),
        label + " must be an unsigned integer");
    std::size_t consumed = 0;
    const auto result = std::stoull(value, &consumed);
    require(consumed == value.size(), label + " is invalid");
    return result;
}

std::string fileSha256(const std::filesystem::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    require(static_cast<bool>(stream), "cannot read " + path.string());
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(
        EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(context && EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) == 1,
        "cannot initialize SHA256");
    std::array<char, 65536> buffer{};
    while (stream) {
        stream.read(buffer.data(), buffer.size());
        if (stream.gcount() > 0) {
            require(EVP_DigestUpdate(context.get(), buffer.data(), stream.gcount()) == 1,
                "SHA256 update failed");
        }
    }
    require(stream.eof(), "failed reading " + path.string());
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int digest_size = 0;
    require(EVP_DigestFinal_ex(context.get(), digest.data(), &digest_size) == 1
        && digest_size == 32, "SHA256 finalization failed");
    std::ostringstream encoded;
    encoded << std::hex << std::setfill('0');
    for (unsigned int index = 0; index < digest_size; ++index) {
        encoded << std::setw(2) << static_cast<unsigned int>(digest[index]);
    }
    return encoded.str();
}

void validatePresentBundle(const std::filesystem::path& params,
    const std::filesystem::path& manifest_path, const YAML::Node& deploy)
{
    require(!std::filesystem::is_symlink(manifest_path), "manifest must not be a symlink");
    const auto manifest = YAML::LoadFile(manifest_path.string());
    uniqueKeys(manifest, "manifest");
    require(manifest["schema_version"].as<std::string>() == "wbc_deploy_bundle_v1",
        "unsupported manifest schema");
    const auto tracking = deploy["wbc_tracking"];
    const auto mode = tracking["orientation_observation_mode"].as<std::string>("base");
    require(mode == "base" || mode == "wbo", "unsupported orientation mode");
    require(unsignedValue(tracking["actor_history_length"], "actor history") == 1,
        "only single-frame actor history is supported");
    const std::vector<std::string> core_names = {
        "ref_base_height", "ref_base_lin_vel_b", "ref_base_ang_vel_b", "ref_gravity_b",
        "ref_joint_pos", "ref_joint_vel", "base_ang_vel", "projected_gravity",
        "joint_pos", "joint_vel", "actions"};
    auto expected_names = core_names;
    const auto names = tracking["training_observation_names"].as<std::vector<std::string>>();
    std::string family = "base";
    std::size_t observation_dim = 161;
    if (mode == "wbo") {
        family = "wbo_dynamics";
        if (names.size() == core_names.size() + 3) {
            family = "wbo_tracking";
            observation_dim = 169;
            expected_names.insert(expected_names.end(), {"wbo_orientation_error",
                "wbo_yaw_error_sincos", "wbo_angular_velocity_error_w"});
        }
        require(tracking["wbo_model_file"].as<std::string>() == "wbo_model.npz",
            "prepared WBO model must be the local wbo_model.npz");
    }
    require(names == expected_names, "actor observation order conflicts with bundle family");
    require(manifest["family"].as<std::string>() == family,
        "manifest family conflicts with policy orientation/feedback configuration");
    require(manifest["orientation_observation_mode"].as<std::string>() == mode,
        "manifest orientation mode conflicts with policy configuration");
    require(unsignedValue(manifest["observation_dim"], "observation_dim") == observation_dim,
        "manifest observation dimension conflicts with policy family");
    require(unsignedValue(manifest["action_dim"], "action_dim") == 29,
        "manifest action dimension must be 29");
    require(unsignedValue(manifest["reference_dim"], "reference_dim") == 68,
        "manifest reference dimension must be 68");
    require(unsignedValue(manifest["actor_history_length"], "manifest actor history") == 1,
        "manifest actor history must be 1");
    require(unsignedValue(tracking["wbc_command_dim"], "policy reference dimension") == 68,
        "policy reference dimension must be 68");

    std::size_t actual_dim = 0;
    const auto observations = deploy["observations"];
    require(observations.IsMap() && observations.size() == expected_names.size(),
        "runtime observation count conflicts with bundle family");
    for (const auto& observation : observations) {
        const auto scale = observation.second["scale"];
        require(scale.IsSequence(), "runtime observation scale must be a vector");
        actual_dim += scale.size();
    }
    require(actual_dim == observation_dim, "runtime observation size conflicts with manifest");

    const auto files = manifest["files"];
    uniqueKeys(files, "manifest files");
    std::set<std::string> expected_files = {"config.yaml", "policy.onnx"};
    if (mode == "wbo") expected_files.insert("wbo_model.npz");
    require(files.size() == expected_files.size(), "manifest files set is incomplete or unexpected");
    for (const auto& entry : files) {
        const auto name = entry.first.as<std::string>();
        require(expected_files.count(name) == 1,
            "manifest contains an unexpected file or unsafe path: " + name);
        uniqueKeys(entry.second, "file " + name);
        require(entry.second.size() == 2 && entry.second["sha256"] && entry.second["size"],
            "file " + name + " must declare only sha256 and size");
        const auto digest = entry.second["sha256"].as<std::string>();
        require(digest.size() == 64 && std::all_of(digest.begin(), digest.end(),
            [](char character) { return (character >= '0' && character <= '9')
                || (character >= 'a' && character <= 'f'); }), "invalid SHA256 for " + name);
        const auto size = unsignedValue(entry.second["size"], name + " size");
        const auto path = params / name;
        require(!std::filesystem::is_symlink(path) && std::filesystem::is_regular_file(path),
            "missing or nonlocal bundle file: " + name);
        require(std::filesystem::file_size(path) == size, "file size changed: " + name);
        require(fileSha256(path) == digest, "SHA256 mismatch: " + name);
    }
}

}

void validateBundleIntegrity(const std::filesystem::path& policy_dir,
    const YAML::Node& deploy, bool require_manifest)
{
    const auto params = policy_dir / "params";
    const auto manifest_path = params / "bundle_manifest.json";
    if (!std::filesystem::exists(manifest_path)) {
        require(!require_manifest, "real deployment requires params/bundle_manifest.json; "
            "prepare a verified policy bundle first");
        spdlog::warn("Legacy policy has no bundle manifest: {}. Offline inference cannot detect "
            "a same-size BF/WBO-Dynamics ONNX mix-up.", policy_dir.string());
        return;
    }
    try {
        validatePresentBundle(params, manifest_path, deploy);
    } catch (const YAML::Exception& error) {
        throw std::runtime_error("Policy bundle integrity: invalid manifest/config: " + std::string(error.what()));
    }
}

std::string sha256File(const std::filesystem::path& path)
{
    return fileSha256(path);
}

void validateMotionLibraryIntegrity(const std::filesystem::path& clips_dir,
    const std::filesystem::path& manifest_path, bool require_manifest)
{
    const auto integrity_path = clips_dir / "motion_manifest.json";
    if (!std::filesystem::exists(integrity_path)) {
        require(!require_manifest, "real-robot motion library needs motion_manifest.json; run prepare_motion_library.py");
        spdlog::warn("Legacy motion library has no integrity manifest: {}", clips_dir.string());
        return;
    }
    require(!std::filesystem::is_symlink(integrity_path), "motion manifest must not be a symlink");
    const auto manifest = YAML::LoadFile(integrity_path.string());
    uniqueKeys(manifest, "motion manifest");
    require(manifest["schema_version"].as<std::string>() == "wbc_motion_library_v1", "unknown motion manifest version");
    const auto files = manifest["files"];
    uniqueKeys(files, "motion files");
    require(manifest_path.parent_path() == clips_dir && files[manifest_path.filename().string()],
        "motion library manifest path is outside the verified library");
    for (const auto& entry : files) {
        const auto name = entry.first.as<std::string>();
        const std::filesystem::path relative(name);
        require(!name.empty() && relative.filename() == relative && name != "." && name != "..",
            "unsafe motion file path");
        const auto path = clips_dir / relative;
        require(std::filesystem::is_regular_file(path) && !std::filesystem::is_symlink(path), "missing or linked motion file " + name);
        require(std::filesystem::file_size(path) == unsignedValue(entry.second["size"], "motion file size"),
            "motion file size changed: " + name);
        require(fileSha256(path) == entry.second["sha256"].as<std::string>(), "motion SHA256 changed: " + name);
    }
    const auto playlist = YAML::LoadFile(manifest_path.string());
    for (const auto& clip : playlist["clips"]) {
        require(static_cast<bool>(files[clip["file"].as<std::string>()]), "playlist contains unverified motion");
    }
}

}
