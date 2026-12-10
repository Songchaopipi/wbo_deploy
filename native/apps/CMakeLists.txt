add_executable(wbc_g1_ctrl wbc_g1_ctrl/main.cpp)
add_executable(g1_motor_temperatures g1_motor_temperatures.cpp)
set_target_properties(g1_motor_temperatures PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)
set_target_properties(wbc_g1_ctrl PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

# The single-support return logic has its own executable and qualification hash.
add_executable(ddc_g1_ctrl wbc_g1_ctrl/main.cpp ${REPO_ROOT}/../single_support/ddc_terminal_stand.cpp)
set_target_properties(ddc_g1_ctrl PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
