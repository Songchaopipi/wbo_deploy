#pragma once
#include "State_HolosomaLoco.h"

// Reuse the native Holosoma zero-command balance controller while waiting.
// The finite-reference DDC actor is created/reset only in WbcTracking.
class State_DdcNominalReady : public State_HolosomaLoco {
public:
  State_DdcNominalReady(int mode,std::string name);
  bool canEnterFrom(const std::string& source) override;
  bool canExitTo(const std::string& target) override;
  void enter() override;
  void run() override;
  void exit() override;
  bool policyCommandActive() override;
  bool nominalStandConfirmed() const override;
  int referenceFrame() const override { return 0; }
private:
  const bool prepare_from_current_pose_;
  const bool prepare_reference_;
  const bool prepare_return_;
  const bool hold_nominal_;
  std::vector<float> preparation_pose_;
  const std::vector<float> preparation_kp_, preparation_kd_;
  std::function<bool(const unitree::common::UnitreeJoystick&)> preparation_deadman_;
  std::function<bool(const unitree::common::UnitreeJoystick&)> select_next_;
  bool reference_ready_=false;
  bool nominal_hold_ready_=false;
  bool prepare_on_entry_=false, preparing_=false;
  bool forced_tracking_entry_=false;
  double preparation_start_=0., preparation_duration_=2., settled_since_=0.;
  std::vector<float> initial_q_, initial_target_, initial_kp_, initial_kd_;
};
REGISTER_FSM(State_DdcNominalReady)
