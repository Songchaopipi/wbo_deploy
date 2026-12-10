#pragma once
#include <stdexcept>
#include <string>

class SimulationStartSequence
{
public:
  bool active() const { return stage_ == 1 || stage_ == 2; }
  void arm(bool loopback_reference_mode)
  {
    if (!loopback_reference_mode || stage_ != 0) {
      throw std::runtime_error("Automatic FSM entry is one-shot and simulation-only");
    }
    stage_ = 1;
  }

  std::string next(const std::string& state, bool healthy, bool fault,
                   double now, double stand_duration, bool stand_ready=true)
  {
    if (stage_ == 0 || stage_ == 3) return {};
    if (fault) { stage_ = 3; return {}; }
    if (!healthy) return {};
    if (stage_ == 1) {
      if (state != "Passive") { stage_ = 3; return {}; }
      stage_ = 2;
      stand_started_ = now;
      return "FixStand";
    } else if (state != "FixStand") {
      stage_ = 3;
    } else if (now - stand_started_ >= stand_duration + .1 && stand_ready) {
      stage_ = 3;
      return "Wbc_Tracking";
    }
    return {};
  }

private:
  int stage_ = 0;
  double stand_started_ = 0.;
};
