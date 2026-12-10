#include "g1_motor_names.h"
#include "lowstate_integrity.h"
#include "deploy_safety.h"

#include <unitree/robot/channel/channel_subscriber.hpp>
#include <boost/program_options.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <thread>

namespace {
volatile std::sig_atomic_t stopped = 0;
void stop(int) { stopped = 1; }
using Clock = std::chrono::steady_clock;
}

int main(int argc, char** argv)
{
  try {
    std::string network;
    std::string config;
    int seconds;
    boost::program_options::options_description options("Read-only G1 motor temperatures (no LowCmd publisher)");
    options.add_options()
      ("help,h", "Show usage without initializing DDS")
      ("network", boost::program_options::value<std::string>(&network)->default_value("eno1"), "Robot network interface")
      ("config", boost::program_options::value<std::string>(&config)->default_value("config/instanttrack_temperature.yaml"), "YAML with the controller safety temperature limits")
      ("seconds", boost::program_options::value<int>(&seconds)->default_value(15), "Monitoring duration after first valid sample");
    boost::program_options::variables_map args;
    boost::program_options::store(boost::program_options::parse_command_line(argc, argv, options), args);
    boost::program_options::notify(args);
    if (args.count("help")) {
      std::cout << options << '\n';
      return 0;
    }
    if (seconds <= 0 || network.empty()) throw std::runtime_error("Invalid duration or network interface");
    const auto limits = wbc_deploy::loadSafetyConfig(YAML::LoadFile(config)["safety"]);
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);

    std::mutex mutex;
    wbc_deploy::LowStateIntegrity state;
    Clock::time_point received{};
    std::cout << "READ ONLY: subscribing rt/lowstate; no control commands. Showing 5 of 29 motors closest to temperature limits.\n"
              << "T0=casing limit=" << limits.max_casing_temperature << " C; T1=winding limit="
              << limits.max_winding_temperature << " C; config=" << config << '\n' << std::flush;
    unitree::robot::ChannelFactory::Instance()->Init(0, network);
    unitree::robot::ChannelSubscriber<wbc_deploy::LowStateIntegrity::Msg> subscriber("rt/lowstate");
    subscriber.InitChannel([&](const void* data) {
      std::lock_guard<std::mutex> lock(mutex);
      if (state.accept(*static_cast<const wbc_deploy::LowStateIntegrity::Msg*>(data))) {
        received = Clock::now();
      }
    }, 1);

    const auto waiting_since = Clock::now();
    Clock::time_point started{};
    auto next_print = waiting_since;
    bool ever_received = false;
    while (!stopped) {
      const auto now = Clock::now();
      if (started != Clock::time_point{} && now - started >= std::chrono::seconds(seconds)) break;
      if (now >= next_print) {
        wbc_deploy::LowStateIntegrity::Msg message;
        double age = -1.0;
        {
          std::lock_guard<std::mutex> lock(mutex);
          if (state.seen()) {
            message = state.last();
            age = std::chrono::duration<double>(Clock::now() - received).count();
          }
        }
        if (age < 0.0 || age > 0.5) {
          std::cerr << "Waiting for fresh CRC-valid LowState; do not use stale temperatures.\n";
          if (now - (ever_received ? started : waiting_since) > std::chrono::seconds(10)) {
            throw std::runtime_error("No fresh LowState. Check robot power/network and eno1 address");
          }
        } else {
          if (!ever_received) { started = now; ever_received = true; }
          std::array<size_t, 29> order;
          std::iota(order.begin(), order.end(), 0);
          auto thermal_load = [&](size_t motor) {
            const auto& t = message.motor_state()[motor].temperature();
            return std::max(t[0] / limits.max_casing_temperature, t[1] / limits.max_winding_temperature);
          };
          std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return thermal_load(a) > thermal_load(b); });
          std::cout << "\ntick=" << message.tick() << " age=" << std::fixed << std::setprecision(3) << age << "s\n";
          for (size_t row = 0; row < 5; ++row) {
            const size_t motor = order[row];
            const auto& joint = message.motor_state()[motor];
            const auto& t = joint.temperature();
            std::cout << "motor=" << std::setw(2) << motor << ' ' << wbc_deploy::kG1MotorNames[motor]
                      << " T0=" << t[0] << " T1=" << t[1] << " C"
                      << " dq=" << joint.dq() << " rad/s tau_est=" << joint.tau_est() << " Nm"
                      << (t[0] > limits.max_casing_temperature ? "  CASING_LIMIT_EXCEEDED" : "")
                      << (t[1] > limits.max_winding_temperature ? "  WINDING_LIMIT_EXCEEDED" : "") << '\n';
          }
          std::cout << std::flush;
        }
        next_print = now + std::chrono::seconds(1);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    subscriber.CloseChannel();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Temperature monitor: " << error.what() << '\n';
    return 1;
  }
}
