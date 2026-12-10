cmake_minimum_required(VERSION 3.12)
project(wbc_g1_deploy)

set(CMAKE_CXX_STANDARD 17)

include(CTest)

set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
get_filename_component(NWBO_ROOT "${REPO_ROOT}/../../../../.." ABSOLUTE)
set(DDC_LOG_ROOT "${REPO_ROOT}/../../logs")
if(EXISTS "${NWBO_ROOT}/nwbo_program/paths.py")
  set(DDC_LOG_ROOT "${NWBO_ROOT}/checkpoints/single_support/ddc/runs")
endif()

find_package(Boost REQUIRED COMPONENTS program_options)
find_package(yaml-cpp REQUIRED)
find_package(ZLIB REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(fmt CONFIG REQUIRED)

list(APPEND CMAKE_PREFIX_PATH
  "$ENV{UNITREE_SDK_PREFIX}/lib/cmake"
  "/opt/unitree_robotics/lib/cmake"
  "$ENV{HOME}/.local/unitree_robotics/lib/cmake"
)
find_package(unitree_sdk2 REQUIRED)

if(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
  set(DEFAULT_ONNXRUNTIME_DIR "${REPO_ROOT}/thirdparty/onnxruntime-linux-x64-1.22.0")
elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
  set(DEFAULT_ONNXRUNTIME_DIR "${REPO_ROOT}/thirdparty/onnxruntime-linux-aarch64-1.22.0")
else()
  message(FATAL_ERROR "Unsupported architecture: ${CMAKE_SYSTEM_PROCESSOR}")
endif()

set(ONNXRUNTIME_DIR "${DEFAULT_ONNXRUNTIME_DIR}" CACHE PATH "Local ONNX Runtime C++ distribution")
set(CNPY_DIR "${REPO_ROOT}/thirdparty/cnpy" CACHE PATH "Local cnpy source directory")
set(DEPLOY_SUPPORT_INCLUDE "${REPO_ROOT}/include" CACHE PATH "Support headers from the upstream deployment source")
if(NOT EXISTS "${CNPY_DIR}/cnpy.cpp")
  message(FATAL_ERROR "cnpy.cpp is missing from ${CNPY_DIR}; specify a local CNPY_DIR")
endif()

if(NOT EXISTS "${ONNXRUNTIME_DIR}/include/onnxruntime_c_api.h")
  message(FATAL_ERROR
    "ONNX Runtime not found at ${ONNXRUNTIME_DIR}. "
    "Run: scripts/bootstrap_thirdparty.sh")
endif()

set(CMAKE_BUILD_RPATH "${ONNXRUNTIME_DIR}/lib")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--disable-new-dtags")

include_directories(
  /usr/include/eigen3
  ${REPO_ROOT}/include
  ${DEPLOY_SUPPORT_INCLUDE}
  ${ONNXRUNTIME_DIR}/include
  ${CNPY_DIR}
)

add_library(cnpy_lib STATIC ${CNPY_DIR}/cnpy.cpp)

link_libraries(
  unitree_sdk2
  rt
  pthread
  Boost::program_options
  yaml-cpp
  fmt::fmt
  ${ONNXRUNTIME_DIR}/lib/libonnxruntime.so.1.22.0
  cnpy_lib
  ZLIB::ZLIB
  OpenSSL::Crypto
)

set(WBC_LIB_SRC
  ${REPO_ROOT}/src/MotionClipLibrary.cpp
  ${REPO_ROOT}/src/State_WbcTracking.cpp
  ${REPO_ROOT}/src/State_DdcNominalReady.cpp
  ${REPO_ROOT}/src/WbcMotionLoader.cpp
  ${REPO_ROOT}/src/wbc_mdp_registrations.cpp
  ${REPO_ROOT}/src/motion_npz.cpp
  ${REPO_ROOT}/src/motion_reference_obs.cpp
  ${REPO_ROOT}/src/wbc_tracking_params.cpp
  ${REPO_ROOT}/src/pd_torque_clip.cpp
  ${REPO_ROOT}/src/wbo_observation_model.cpp
  ${REPO_ROOT}/src/wbo_observation_runtime.cpp
  ${REPO_ROOT}/src/deploy_safety.cpp
  ${REPO_ROOT}/src/deploy_preflight.cpp
  ${REPO_ROOT}/src/bundle_integrity.cpp
  ${REPO_ROOT}/src/supermimic_policy.cpp
  ${REPO_ROOT}/src/ddc_observation.cpp
  ${REPO_ROOT}/src/holosoma_policy.cpp
  ${REPO_ROOT}/src/State_HolosomaLoco.cpp
)

add_library(${PROJECT_NAME}_lib ${WBC_LIB_SRC})
link_libraries(${PROJECT_NAME}_lib)

add_subdirectory(apps)

if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(ddc_policy_test tests/ddc_policy_test.cpp)
  add_executable(ddc_v4_bundle_contract_test tests/ddc_v4_bundle_contract_test.cpp)
  target_compile_definitions(ddc_v4_bundle_contract_test PRIVATE
    DDC_LEGACY_BASELINE="${REPO_ROOT}/config/policy/ddc_latest_cpp")
  add_test(NAME ddc_v4_bundle_contract_test COMMAND ddc_v4_bundle_contract_test)
  add_executable(ddc_v4_diagnostic_parity_test tests/ddc_v4_diagnostic_parity_test.cpp)
  target_compile_definitions(ddc_v4_diagnostic_parity_test PRIVATE
    DDC_V4_DIAGNOSTIC="${DDC_LOG_ROOT}/wbo_v4_integration_diagnostic")
  add_test(NAME ddc_v4_diagnostic_parity_test COMMAND ddc_v4_diagnostic_parity_test)
  add_test(NAME ddc_policy_test COMMAND ddc_policy_test "${REPO_ROOT}/config/policy/ddc_latest_cpp")
  foreach(MODE sim real)
    add_test(NAME preflight_legacy_ddc_${MODE}_rejected
      COMMAND ${Python3_EXECUTABLE} "${REPO_ROOT}/tests/run_legacy_ddc_preflight.py"
        --binary "$<TARGET_FILE:wbc_g1_ctrl>"
        --baseline "${REPO_ROOT}/config/policy/ddc_latest_cpp"
        --controller "${REPO_ROOT}/config/ddc_wbo_recovery/controller.yaml"
        --mode ${MODE})
  endforeach()
  add_test(NAME preflight_ddc_retained_baseline
    COMMAND wbc_g1_ctrl --preflight --sim-reference-start --network lo
      --config "${REPO_ROOT}/config/ddc_wbo_recovery/controller.yaml"
      --policy-dir "${REPO_ROOT}/config/policy/ddc_latest_cpp")
  set_tests_properties(preflight_ddc_retained_baseline PROPERTIES
    PASS_REGULAR_EXPRESSION "Preflight OK.*backend=ddc")
  add_executable(nominal_stand_handoff_test tests/nominal_stand_handoff_test.cpp)
  target_compile_options(nominal_stand_handoff_test PRIVATE -UNDEBUG)
  add_test(NAME nominal_stand_handoff_test COMMAND nominal_stand_handoff_test)
  add_executable(ddc_support_observer_test tests/ddc_support_observer_test.cpp)
  target_compile_options(ddc_support_observer_test PRIVATE -UNDEBUG)
  add_test(NAME ddc_support_observer_test COMMAND ddc_support_observer_test "${REPO_ROOT}/config/policy/ddc_latest_cpp")
  if(EXISTS "${REPO_ROOT}/config/policy/holosoma_g1_ppo/policy.yaml")
    add_executable(holosoma_policy_test tests/holosoma_policy_test.cpp)
    target_compile_definitions(holosoma_policy_test PRIVATE
      HOLOSOMA_TEST_BUNDLE="${REPO_ROOT}/config/policy/holosoma_g1_ppo")
    add_test(NAME holosoma_policy_test COMMAND holosoma_policy_test)
  endif()
  add_test(NAME motor_temperatures_help COMMAND g1_motor_temperatures --help)
  set_tests_properties(motor_temperatures_help PROPERTIES
    PASS_REGULAR_EXPRESSION "no LowCmd publisher")
  add_test(NAME motor_temperatures_invalid_duration COMMAND g1_motor_temperatures --seconds 0)
  set_tests_properties(motor_temperatures_invalid_duration PROPERTIES WILL_FAIL TRUE)
  file(GLOB INSTANTTRACK_TEST_MOTIONS "${REPO_ROOT}/config/policy/instanttrack_wbo/motions/*.npz")
  if(EXISTS "${REPO_ROOT}/config/policy/instanttrack_wbo/bundle_manifest.json" AND INSTANTTRACK_TEST_MOTIONS)
    list(SORT INSTANTTRACK_TEST_MOTIONS)
    list(GET INSTANTTRACK_TEST_MOTIONS 0 INSTANTTRACK_TEST_MOTION)
    add_executable(instanttrack_policy_test tests/supermimic_policy_test.cpp)
    target_compile_definitions(instanttrack_policy_test PRIVATE
      HISTORY_GOAL_POLICY_FAMILY="instanttrack"
      SUPERMIMIC_TEST_BUNDLE_PATH="${REPO_ROOT}/config/policy/instanttrack_wbo"
      SUPERMIMIC_TEST_MOTION_PATH="${INSTANTTRACK_TEST_MOTION}"
      SUPERMIMIC_TEST_FIXTURE_PATH="${REPO_ROOT}/config/policy/instanttrack_wbo/params/feature_parity.npz")
    add_test(NAME instanttrack_policy_test COMMAND instanttrack_policy_test)
    add_test(NAME preflight_instanttrack_cpp
      COMMAND wbc_g1_ctrl --preflight --sim-reference-start --network lo
        --config "${REPO_ROOT}/config/policy/instanttrack_wbo/controller.yaml")
    set_tests_properties(preflight_instanttrack_cpp PROPERTIES
      PASS_REGULAR_EXPRESSION "Preflight OK.*backend=instanttrack history=10 goal=730")
  endif()
  add_executable(supermimic_tracking_parity tests/supermimic_tracking_parity.cpp)
  add_executable(supermimic_policy_test tests/supermimic_policy_test.cpp)
  target_compile_definitions(supermimic_policy_test PRIVATE
    SUPERMIMIC_TEST_BUNDLE_PATH="${REPO_ROOT}/config/policy/supermimic_wbo_recovery_12000"
    SUPERMIMIC_TEST_MOTION_PATH="${REPO_ROOT}/config/clips/supermimic_wbo_recovery_12000/motions/idle_vigilance_start_R_001__A502_M.npz"
    SUPERMIMIC_TEST_FIXTURE_PATH="${REPO_ROOT}/tests/fixtures/supermimic_feature_parity.npz")
  add_test(NAME supermimic_policy_test COMMAND supermimic_policy_test)
  add_test(NAME preflight_supermimic_cpp
    COMMAND wbc_g1_ctrl --preflight --sim-reference-start --network lo
      --config "${REPO_ROOT}/config/supermimic_wbo_recovery_12000/controller.yaml")
  set_tests_properties(preflight_supermimic_cpp PROPERTIES
    PASS_REGULAR_EXPRESSION "Preflight OK.*backend=supermimic history=10 goal=730")
  add_executable(simulation_start_sequence_test tests/simulation_start_sequence_test.cpp)
  add_test(NAME simulation_start_sequence_test COMMAND simulation_start_sequence_test)
  if(EXISTS "${REPO_ROOT}/config/wbo_tracking_stand/controller.yaml")
    add_executable(standing_controls_test tests/standing_controls_test.cpp)
    target_compile_definitions(standing_controls_test PRIVATE
      STANDING_CONTROLLER="${REPO_ROOT}/config/wbo_tracking_stand/controller.yaml")
    add_test(NAME standing_controls_test COMMAND standing_controls_test)
  endif()
  foreach(POLICY_NAME advanced_bf advanced_wbo_dynamics advanced_wbo_tracking)
    if(EXISTS "${REPO_ROOT}/config/policy/${POLICY_NAME}/params/policy.onnx"
       AND EXISTS "${REPO_ROOT}/config/clips/advanced_checked/motion_manifest.json")
      add_test(NAME preflight_${POLICY_NAME}
        COMMAND wbc_g1_ctrl --preflight --real-robot
          --config "${REPO_ROOT}/config/standing_only.yaml"
          --policy-dir "${REPO_ROOT}/config/policy/${POLICY_NAME}")
      set_tests_properties(preflight_${POLICY_NAME} PROPERTIES
        PASS_REGULAR_EXPRESSION "Preflight OK.*offline, no DDS initialized")
    endif()
  endforeach()
  add_executable(bundle_integrity_test tests/bundle_integrity_test.cpp src/bundle_integrity.cpp)
  add_test(NAME bundle_integrity_test COMMAND bundle_integrity_test)
  add_executable(lowstate_integrity_test tests/lowstate_integrity_test.cpp)
  add_test(NAME lowstate_integrity_test COMMAND lowstate_integrity_test)
  add_executable(deploy_safety_test tests/deploy_safety_test.cpp src/deploy_safety.cpp)
  add_test(NAME deploy_safety_test COMMAND deploy_safety_test)
  add_executable(wbo_observation_model_test
    tests/wbo_observation_model_test.cpp
    src/wbo_observation_model.cpp)
  target_compile_definitions(wbo_observation_model_test PRIVATE
    WBO_TEST_MODEL_PATH="${REPO_ROOT}/config/policy/advanced_wbo_tracking/params/wbo_model.npz")
  add_test(NAME wbo_observation_model_test COMMAND wbo_observation_model_test)

  add_executable(wbc_tracking_params_wbo_test
    tests/wbc_tracking_params_wbo_test.cpp)
  target_link_libraries(wbc_tracking_params_wbo_test PRIVATE ${PROJECT_NAME}_lib)
  add_test(NAME wbc_tracking_params_wbo_test COMMAND wbc_tracking_params_wbo_test)
  set_tests_properties(wbc_tracking_params_wbo_test PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${ONNXRUNTIME_DIR}/lib:$ENV{LD_LIBRARY_PATH}")

  add_executable(wbo_observation_runtime_test
    tests/wbo_observation_runtime_test.cpp
    src/wbo_observation_runtime.cpp
    src/wbo_observation_model.cpp)
  target_compile_definitions(wbo_observation_runtime_test PRIVATE
    WBO_TEST_MODEL_PATH="${REPO_ROOT}/config/policy/advanced_wbo_tracking/params/wbo_model.npz")
  add_test(NAME wbo_observation_runtime_test COMMAND wbo_observation_runtime_test)

  add_executable(wbo_v4_runtime_test tests/wbo_v4_runtime_test.cpp)
  target_compile_definitions(wbo_v4_runtime_test PRIVATE
    WBO_V4_ASSETS="${REPO_ROOT}/../../assets/wbo_v4"
    WBO_V4_EXTERNAL_MODEL="${REPO_ROOT}/tests/fixtures/wbo_v4_external/wbo_v4.onnx")
  add_test(NAME wbo_v4_runtime_test COMMAND wbo_v4_runtime_test)

  add_executable(wbc_motion_loader_base_test
    tests/wbc_motion_loader_base_test.cpp)
  target_link_libraries(wbc_motion_loader_base_test PRIVATE ${PROJECT_NAME}_lib)
  add_test(NAME wbc_motion_loader_base_test COMMAND wbc_motion_loader_base_test)
endif()
