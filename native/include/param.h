// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include <stdint.h>
#include <chrono>
#include <iostream>
#include <boost/program_options.hpp>
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <memory>
#include <iomanip>

/* ---------- logger ---------- */
namespace spdlog
{
inline void create_logger(std::string log_path)
{
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    auto rotating_sink = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(log_path, 5 * 1024 * 1024, 5);

    std::vector<spdlog::sink_ptr> sinks {console_sink, rotating_sink};
    auto logger = std::make_shared<spdlog::logger>("unitree", sinks.begin(), sinks.end());

    logger->set_pattern("[%Y-%m-%d %H:%M:%S] [%^%l%$] %v");
    logger->flush_on(spdlog::level::info);

    spdlog::set_default_logger(logger);
}

} // namespace spdlog


namespace param
{
inline std::string VERSION = "1.0.0.1";
inline std::filesystem::path bin_path;
inline std::filesystem::path proj_dir;
inline std::filesystem::path config_dir;
inline YAML::Node config;
inline bool simulation_reference_start = false;
inline bool joystick_debug = false;

inline std::filesystem::path get_bin_path() {
    std::vector<char> path(1024);
    ssize_t len = readlink("/proc/self/exe", &path[0], path.size());
    if (len != -1) {
        path[len] = '\0';  // Null-terminate the result
        return std::filesystem::path(&path[0]);
    } else {
        spdlog::error("Failed to get executable path.");
        exit(1);
    }
}

/* ---------- config.yaml ---------- */
inline void load_config_file()
{
    assert(std::filesystem::exists(bin_path)); // run param::helper before this function
    proj_dir = bin_path.parent_path();
    while (!std::filesystem::exists(proj_dir / "config" / "config.yaml")
           && proj_dir != proj_dir.root_path()) proj_dir = proj_dir.parent_path();
    config_dir = proj_dir / "config";

    try {
        std::string config_file = (config_dir / "config.yaml").string();
        if(std::filesystem::exists(config_file))
        {
            config = YAML::LoadFile(config_file);
        }
    } catch (const YAML::BadFile& e) {
        spdlog::error("Failed to load config.yaml: {}", e.what());
        exit(1);
    }
}

inline std::filesystem::path resolve_path_under_proj(std::filesystem::path path)
{
    if (path.is_relative()) {
        path = proj_dir / path;
    }
    return path;
}

inline std::filesystem::path resolve_policy_dir(std::filesystem::path policy_dir)
{
    policy_dir = resolve_path_under_proj(std::move(policy_dir));
    spdlog::info("Policy directory: {}", policy_dir.string());
    return policy_dir;
}

inline std::string config_string(
    const YAML::Node& node,
    const char* key,
    const std::string& default_value = "")
{
    if (node && node[key]) {
        return node[key].as<std::string>();
    }
    return default_value;
}

/* ---------- Command Line Parameters ---------- */
namespace po = boost::program_options;

//※ This function must be called at the beginning of main() function
inline po::variables_map helper(int argc, char** argv) 
{
    bin_path = get_bin_path();
    load_config_file();

    po::options_description desc("WBC G1 tracking controller");
    desc.add_options()
        ("help,h", "produce help message")
        ("version,v", "show version")
        ("log", "record log file")
        ("joystick-debug", "print received remote buttons and blocked state transitions")
        ("network,n", po::value<std::string>()->default_value("lo"), "dds network interface")
        ("domain-id", po::value<int>()->default_value(0), "DDS domain ID (hardware: 0; isolated loopback simulation: 1..200)")
        ("config", po::value<std::string>(), "controller YAML (relative to current directory)")
        ("policy-dir", po::value<std::string>(), "exported policy bundle directory")
        ("clips-dir", po::value<std::string>(), "motion clip library directory")
        ("preflight", "validate and infer offline; do not initialize DDS")
        ("real-robot", "enable transmission on an explicitly selected robot NIC")
        ("sim-reference-start", "loopback simulation only: guarded nominal dynamics start (legacy reference initialization remains evaluation-only)")
        ;

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    simulation_reference_start = vm.count("sim-reference-start") != 0;
    joystick_debug = vm.count("joystick-debug") != 0;
    const int domain_id = vm["domain-id"].as<int>();
    if (domain_id < 0 || domain_id > 200 ||
        (domain_id != 0 && (vm.count("real-robot") || vm["network"].as<std::string>() != "lo"))) {
        throw std::runtime_error("Nonzero DDS domains are allowed only for loopback simulation; hardware uses domain 0");
    }
    if (simulation_reference_start &&
        (vm["network"].as<std::string>() != "lo" || vm.count("real-robot"))) {
        throw std::runtime_error("--sim-reference-start is forbidden on hardware endpoints");
    }

    if (vm.count("config")) {
        const auto path = std::filesystem::absolute(vm["config"].as<std::string>());
        config = YAML::LoadFile(path.string());
        config_dir = path.parent_path();
    }
    if (vm.count("policy-dir")) {
        const auto path = std::filesystem::absolute(vm["policy-dir"].as<std::string>()).string();
        config["policy_dir"] = path;
        config["FSM"]["Wbc_Tracking"]["policy_dir"] = path;
    }
    if (vm.count("clips-dir")) {
        const auto path = std::filesystem::absolute(vm["clips-dir"].as<std::string>()).string();
        config["clips_dir"] = path;
        config["FSM"]["Wbc_Tracking"]["clips_dir"] = path;
    }

    if (vm.count("help"))
    {
        std::cout << desc << std::endl;
        exit(0);
    }
    if (vm.count("version"))
    {
        std::cout << "Version: " << VERSION << std::endl;
        exit(0);
    }

#ifndef NDEBUG
    spdlog::set_level(spdlog::level::debug);
#else
    spdlog::set_level(spdlog::level::info);
#endif
    if(vm.count("log"))
    {
        std::filesystem::create_directories(proj_dir / "log");
        spdlog::create_logger(proj_dir.string() + "/log/log.txt");
    }

    return vm;
}

}
