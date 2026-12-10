#pragma once

#include "unitree_joystick_dsl.hpp"

#include <functional>
#include <string>

inline std::function<bool(const unitree::common::UnitreeJoystick&)> compileJoystickExpr(
  const std::string& expr)
{
  if (expr.empty()) {
    return {};
  }
  unitree::common::dsl::Parser parser(expr);
  const auto node = parser.Parse();
  return unitree::common::dsl::Compile(*node);
}

// Edge the complete combo after axis filtering, not an individual button.
inline std::function<bool(const unitree::common::UnitreeJoystick&)> compileJoystickTransition(
  const std::string& expr)
{
  auto condition = compileJoystickExpr(expr);
  return [condition, previous = false](const unitree::common::UnitreeJoystick& joystick) mutable {
    const bool active = condition && condition(joystick);
    const bool activate = active && !previous;
    previous = active;
    return activate;
  };
}
