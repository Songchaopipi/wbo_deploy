#pragma once

#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace isaaclab { struct ArticulationData; }
class WbcMotionLoader;

namespace wbc_deploy
{

class SuperMimicPolicy
{
public:
  // InstantTrack shares this history/goal feature contract, not the old WBT actor.
  explicit SuperMimicPolicy(const std::filesystem::path& policy_dir,
                           const std::string& family = "supermimic");
  ~SuperMimicPolicy();

  YAML::Node deploymentConfig() const;
  void reset();
  std::vector<float> step(
    const isaaclab::ArticulationData& data, const WbcMotionLoader& motion);
  std::vector<float> observation(
    const isaaclab::ArticulationData& data, const WbcMotionLoader& motion) const;
  std::vector<float> goal(const WbcMotionLoader& motion) const;
  const std::vector<float>& lastHistory() const;
  const std::vector<float>& lastAction() const;
  const std::vector<float>& lastGoal() const;
  void validateMotionFile(const std::filesystem::path& path) const;
  bool nominalLifecycle() const;
  const std::vector<float>& nominalPosition() const;
  bool bilateralSupportEstimate(const isaaclab::ArticulationData& data) const;
  void recordExecutedTargets(const std::vector<float>& target);
  void alignHeading(const isaaclab::ArticulationData& data,const WbcMotionLoader& motion);
  bool cppLifecycleValidated() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace wbc_deploy
