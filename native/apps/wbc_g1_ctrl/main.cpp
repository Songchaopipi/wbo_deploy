#include "FSM/CtrlFSM.h"
#include "FSM/State_Passive.h"
#include "FSM/State_FixStand.h"
#include "FSM/State_FloorReady.h"
#include "State_WbcTracking.h"
#include "State_DdcNominalReady.h"
#include "State_HolosomaLoco.h"
#include "deploy_preflight.h"
#include "firmware_ownership.h"
#include <csignal>

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = nullptr;

namespace {
volatile std::sig_atomic_t shutdown_requested = 0;
void handleSignal(int) { shutdown_requested = 1; }
}

void init_fsm_state(const std::shared_ptr<wbc_deploy::FirmwareOwnership>& ownership)
{
    if (!ownership) {
        auto lowcmd_sub = std::make_shared<unitree::robot::g1::subscription::LowCmd>();
        usleep(0.2 * 1e6);
        if (!lowcmd_sub->isTimeout())
            throw std::runtime_error("LowCmd already has an active publisher; controller did not take control");
    }
    FSMState::lowstate = std::make_shared<LowState_t>();
    spdlog::info("Waiting for connection to robot...");
    const double started = wbc_deploy::monotonicSeconds();
    while (FSMState::lowstate->lastValidTime() == 0.0) {
        if (shutdown_requested || wbc_deploy::monotonicSeconds() - started > 10.0) {
            throw std::runtime_error("Timed out waiting for CRC-valid G1 LowState");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    spdlog::info("Connected to robot.");
    if (ownership) {
        ownership->authorize();
        {
            std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
            const auto& msg = FSMState::lowstate->msg_;
            const auto& keys = msg.wireless_remote();
            if (msg.mode_machine() != 5 || msg.mode_pr() != 0 || keys[2] || keys[3]
                || FSMState::lowstate->crcErrors() || wbc_deploy::monotonicSeconds() - FSMState::lowstate->lastProgressTime() > .05)
                throw std::runtime_error("Invalid G1 state or pressed buttons at native handoff");
        }
    }
    FSMState::lowcmd = std::make_unique<LowCmd_t>();
    if (ownership) {
        ownership->startMonitor();
        FSMState::lowcmd->setOwnershipCheck([ownership] { return ownership->permitted(); });
    }
}

int main(int argc, char** argv)
{
    std::signal(SIGINT, handleSignal);
    std::signal(SIGTERM, handleSignal);
    try {
    auto vm = param::helper(argc, argv);

    std::cout << " --- wbc_g1_deploy (WBC tracking) --- \n";

    wbc_deploy::runDeployPreflight(vm.count("real-robot") != 0);
    if (vm.count("preflight")) return 0;
    const auto network = vm["network"].as<std::string>();
    if (network != "lo" && !vm.count("real-robot")) {
        throw std::runtime_error("Robot NIC requires explicit --real-robot; use --preflight for offline validation");
    }
    if (network != "lo" && !param::config["safety"]["require_tick_progress"].as<bool>(true)) {
        throw std::runtime_error("LowState tick progress protection is required on real hardware");
    }
    const bool held_deadman_required = param::config["safety"]["require_held_deadman"].as<bool>(true);
    const bool held_deadman_configured = !param::config["FSM"]["Wbc_Tracking"]["deadman"].as<std::string>("").empty();
    if (network != "lo" && held_deadman_required && !held_deadman_configured) {
        throw std::runtime_error("Real-robot WBC requires a configured held deadman button");
    }
    unitree::robot::ChannelFactory::Instance()->Init(vm["domain-id"].as<int>(), network);

    std::shared_ptr<wbc_deploy::FirmwareOwnership> ownership;
    if (network != "lo") ownership = std::make_shared<wbc_deploy::FirmwareOwnership>(vm["domain-id"].as<int>());
    init_fsm_state(ownership);

    // All control buttons arrive in LowState; the plant owns simulated keyboard input.
    // Do not start the unused stdin reader, whose joinable thread breaks shutdown.
    while (!FSMState::lowcmd->trylock()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    FSMState::lowcmd->msg_.mode_machine() = 5;
    FSMState::lowcmd->unlock();
    std::uint8_t machine_mode;
    std::uint8_t ankle_mode;
    {
        std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
        machine_mode = FSMState::lowstate->msg_.mode_machine();
        ankle_mode = FSMState::lowstate->msg_.mode_pr();
    }
    if (ankle_mode != 0 || (machine_mode != 5 && !(network == "lo" && machine_mode == 0))) {
        spdlog::critical("Unmatched robot type (expected 29-DoF G1).");
        return 1;
    }

    auto fsm = std::make_unique<CtrlFSM>(param::config["FSM"]);
    fsm->start();
    const auto backend = param::config["FSM"]["Wbc_Tracking"]["policy_backend"].as<std::string>("wbt");
    if (param::simulation_reference_start && (backend == "supermimic" || backend == "instanttrack" || backend == "ddc" || backend == "supermimic_tracking")) {
        fsm->requestSimulationStart();
        if (backend == "ddc" && param::config["FSM"]["Wbc_Tracking"]["nominal_lifecycle"].as<bool>(false)) {
            spdlog::info("ddc simulation: active Holosoma preparation -> guarded DDC entry -> Holosoma standing");
        } else {
            spdlog::info("{} simulation: one-shot Passive -> FixStand -> {} auto-entry", backend,
                param::config["simulation_initial_state"].as<std::string>("Wbc_Tracking"));
        }
    }

    const bool ddc_lifecycle = param::config["FSM"]["Wbc_Tracking"]["policy_backend"].as<std::string>("wbt") == "ddc"
        && param::config["FSM"]["Wbc_Tracking"]["nominal_lifecycle"].as<bool>(false);
    const bool tracker_lifecycle = backend == "supermimic_tracking"
        && static_cast<bool>(param::config["FSM"]["_"]["TrackingPrepare"]);
    if (tracker_lifecycle) {
        std::cout << "Tracker: [L2 + D-pad Up] moves smoothly to the nominal pose under position control.\n"
                     "Wait for 'nominal position hold ready', then press [L2 + D-pad Left] to start Holosoma.\n"
                     "Wait for 'zero-speed stand settled' and verify physical support.\n"
                     "Press [R2 + A] for supported reference preparation and automatic tracking.\n"
                     "Release both buttons after triggering tracking; normal completion returns to standing.\n";
    } else if (ddc_lifecycle) {
        std::cout << "DDC: [L2 + D-pad Up] starts Holosoma zero-speed standing.\n"
                     "Wait for settled standing and verify physical support with the operator.\n"
                     "Release buttons, then [R2 + A] starts one guarded DDC reference.\n"
                     "On reference completion: automatic handoff to zero-speed Holosoma standing.\n";
    } else if (held_deadman_configured) {
        std::cout << "Standing start: hold R1 and press [L2 + D-pad Up]; after settling press [R2 + A] while holding R1.\n";
    } else {
        std::cout << "Standing start: [L2 + D-pad Up] FixStand, then [R2 + A] Tracking. R1 is not required.\n";
    }
    if (tracker_lifecycle && param::config["FSM"]["Wbc_Tracking"]["standing_playlist"]) {
        std::cout << "After settled standing: R2+A plays the selected clip from frame zero; "
                     "R2+D-pad Right selects the next clip (wraps to the first).\n";
    } else if (param::config["FSM"]["Wbc_Tracking"]["auto_play_on_entry"].as<bool>(false)) {
        std::cout << "Single standing reference starts on WBC entry; no extra A press.\n";
    } else {
        std::cout << "In WBC: [RT + D-pad L/R] select clip, [A] play.\n";
    }
    if (param::config["FSM"]["_"]["FloorReady"]) {
        std::cout << "Floor start: [L2 + D-pad Down] floor pose, then [R2 + Y] getup + WBC.\n";
    }
    if (tracker_lifecycle) {
        std::cout << "Tracker standing: walking disabled; normal completion returns to Holosoma.\n";
    } else if (ddc_lifecycle) {
        std::cout << "DDC standing: walking disabled. [R2 + Left] requests a guarded return to standing.\n";
    } else if (param::config["FSM"]["_"]["HolosomaLoco"]) {
        std::cout << "Holosoma: [R2 + Left] zero-speed stand; [R2 + Right] toggle limited walking.\n"
                     "After stopping near nominal pose, [R2 + A] returns to Tracking. Faults still enter Passive.\n";
    }
    if (held_deadman_configured) {
        const auto held_button = param::config["FSM"]["Wbc_Tracking"]["deadman"].as<std::string>();
        std::cout << "Keep " << held_button << " held in WBC. Release it or press [L2 + B] for Passive.\n";
    } else {
        std::cout << "Latched tracking enable. Press [L2 + B] for Passive.\n";
    }

    while (!shutdown_requested && (!ownership || ownership->permitted())) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (ownership && !ownership->permitted()) {
        FSMState::lowcmd->stop();
        fsm.reset();
        FSMState::lowcmd.reset();
        throw std::runtime_error("DDS ownership revoked; native publication stopped, keep hoist supporting G1");
    }
    fsm->requestShutdown();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const double shutdown_deadline = wbc_deploy::monotonicSeconds() + 2.0;
    while (!fsm->readyForShutdown()) {
        if (wbc_deploy::monotonicSeconds() >= shutdown_deadline) {
            spdlog::critical("Policy worker did not exit; damping was maintained during shutdown grace period");
            std::_Exit(2);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    fsm.reset();
    FSMState::lowcmd.reset();
    return 0;
    } catch (const std::exception& error) {
        spdlog::critical("Controller stopped: {}", error.what());
        return 1;
    }
}
