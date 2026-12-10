#include "unitree_joystick_dsl.hpp"
#include "joystick_expr.h"
#include <yaml-cpp/yaml.h>
#include <cstring>
#include <iostream>
#include <stdexcept>

bool acceptsHeldCombo(const std::string& expression, bool stand) {
  unitree::common::dsl::Parser parser(expression);
  auto condition = unitree::common::dsl::Compile(*parser.Parse());
  unitree::common::UnitreeJoystick joystick;
  unitree::common::REMOTE_DATA_RX input{};
  input.RF_RX.btn.components.L2 = stand;
  input.RF_RX.btn.components.up = stand;
  input.RF_RX.btn.components.R2 = !stand;
  input.RF_RX.btn.components.A = !stand;
  for (int sample = 0; sample < 100; ++sample) {
    joystick.extract(input);
    if (condition(joystick)) return true;
  }
  return false;
}

int main() {
  try {
    if (acceptsHeldCombo("LT + up.on_pressed", true) ||
        acceptsHeldCombo("RT + A.on_pressed", false))
      throw std::runtime_error("Fixture no longer reproduces the SDK trigger/edge mismatch");
    const auto cfg = YAML::LoadFile(STANDING_CONTROLLER);
    if (!acceptsHeldCombo(cfg["FSM"]["Passive"]["transitions"]["FixStand"].as<std::string>(), true))
      throw std::runtime_error("Simultaneous held L2+Up is lost by the standing config");
    if (!acceptsHeldCombo(cfg["FSM"]["FixStand"]["transitions"]["Wbc_Tracking"].as<std::string>(), false))
      throw std::runtime_error("Simultaneous held R2+A is lost by the standing config");
    if (!cfg["FSM"]["Wbc_Tracking"]["auto_play_on_entry"].as<bool>(false))
      throw std::runtime_error("Single standing reference still requires an extra A press");
    if (cfg["safety"]["require_held_deadman"].as<bool>(true) ||
        !cfg["FSM"]["Wbc_Tracking"]["deadman"].as<std::string>().empty())
      throw std::runtime_error("Standing test still requires a continuously held R1");
    if (cfg["FSM"]["Wbc_Tracking"]["end_state"].as<std::string>() != "Hold")
      throw std::runtime_error("Standing reference does not hold its final frame");
    auto transition = compileJoystickTransition("LT + up");
    unitree::common::UnitreeJoystick joystick;
    unitree::common::REMOTE_DATA_RX input{};
    input.RF_RX.btn.components.L2 = input.RF_RX.btn.components.up = 1;
    int activations = 0;
    for (int i = 0; i < 100; ++i) { joystick.extract(input); activations += transition(joystick); }
    if (activations != 1) throw std::runtime_error("A complete simultaneous combo must activate exactly once");
    // Model a fault followed by recovery while the physical start combo stays held.
    for (int i = 0; i < 100; ++i) {
      joystick.extract(input);
      if (transition(joystick)) throw std::runtime_error("Held start input can automatically re-arm after a fault");
    }
    input.RF_RX.btn.components.L2 = input.RF_RX.btn.components.up = 0;
    for (int i = 0; i < 100; ++i) { joystick.extract(input); transition(joystick); }
    input.RF_RX.btn.components.L2 = input.RF_RX.btn.components.up = 1;
    activations = 0;
    for (int i = 0; i < 100; ++i) { joystick.extract(input); activations += transition(joystick); }
    if (activations != 1) throw std::runtime_error("Release and re-press must permit one fresh activation");
    std::cout << "standing controls: fresh combos, single-press play, latched enable and final hold\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
