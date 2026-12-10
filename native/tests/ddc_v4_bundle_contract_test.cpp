#include "supermimic_policy.h"
#include "bundle_integrity.h"

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace {
void require(bool condition, const std::string& message)
{
  if (!condition) throw std::runtime_error(message);
}

void write(const std::filesystem::path& path, const YAML::Node& node)
{
  std::ofstream stream(path);
  stream << YAML::Dump(node);
  require(static_cast<bool>(stream), "cannot write test metadata");
}
}  // namespace

int main()
{
  const auto root = std::filesystem::temp_directory_path()
    / ("ddc_v4_contract_" + std::to_string(getpid()));
  try {
    const std::filesystem::path source(DDC_LEGACY_BASELINE);
    std::filesystem::create_directories(root / "params");
    // Reuse the retained runnable legacy actor; all metadata mutations stay local.
    for (const auto& file : std::filesystem::directory_iterator(source / "params")) {
      if (file.path().filename() != "config.json") {
        std::filesystem::copy_file(file.path(), root / "params" / file.path().filename());
      }
    }
    auto config = YAML::LoadFile((source / "params/config.json").string());
    auto manifest = YAML::LoadFile((source / "bundle_manifest.json").string());
    const auto save = [&] {
      write(root / "params/config.json", config);
      manifest["files"]["params/config.json"]["size"] = std::filesystem::file_size(root / "params/config.json");
      manifest["files"]["params/config.json"]["sha256"] = wbc_deploy::sha256File(root / "params/config.json");
      write(root / "bundle_manifest.json", manifest);
    };
    const auto rejected = [&](const std::string& expected) {
      save();
      try { wbc_deploy::SuperMimicPolicy model(root, "ddc"); }
      catch (const std::exception& error) {
        require(std::string(error.what()).find(expected) != std::string::npos,
                "wrong contract rejection: " + std::string(error.what()));
        return;
      }
      throw std::runtime_error("formal DDC export accepted " + expected);
    };
    config["wbo_model_family"] = "legacy_polynomial";
    save();
    { wbc_deploy::SuperMimicPolicy explicit_legacy(root, "ddc"); }
    config["wbo_model_family"] = "nwbo_v4";
    config["wbo_training_status"] = "initialized_only";
    config["initialized_only"] = true;
    config["nwbo_v4_policy_updates"] = 0;
    rejected("training status");
    config["wbo_training_status"] = "trained";
    config["initialized_only"] = false;
    rejected("policy updates");
    config["nwbo_v4_policy_updates"] = -1;
    rejected("policy updates");
    config["nwbo_v4_policy_updates"] = 1;
    config["initialized_only"] = true;
    rejected("initialized_only");
    config["initialized_only"] = false;
    config.remove("wbo_training_status");
    rejected("training status");
    config["wbo_model_family"] = "nwbo_unknown";
    rejected("model family");
    std::filesystem::remove_all(root);
    std::cout << "DDC formal v4 bundle rejects initialization, missing training provenance and unknown family\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    std::filesystem::remove_all(root);
    return 1;
  }
}
