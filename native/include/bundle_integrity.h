#pragma once

#include <filesystem>
#include <string>
#include <yaml-cpp/yaml.h>

namespace wbc_deploy {

std::string sha256File(const std::filesystem::path& path);

void validateBundleIntegrity(
    const std::filesystem::path& policy_dir,
    const YAML::Node& deploy,
    bool require_manifest);

void validateMotionLibraryIntegrity(
    const std::filesystem::path& clips_dir,
    const std::filesystem::path& manifest_path,
    bool require_manifest);

}
