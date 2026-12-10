#pragma once

#include <iostream>
#include <boost/program_options.hpp>
#include <yaml-cpp/yaml.h>
#include <filesystem>

namespace param
{

inline struct SimulationConfig
{
    std::string robot;
    std::filesystem::path robot_scene;

    int domain_id;
    std::string interface;

    int use_joystick;
    std::string joystick_type;
    std::string joystick_device;
    int joystick_bits;

    int print_scene_information;
    bool headless = false;
    int start_paused = 0;
    int init_stand_pose = 0;
    double init_root_z = 0.78;
    double auto_start_delay_s = -1.0;
    std::string camera_track_body;
    double camera_azimuth = 180.0;
    double camera_elevation = -10.0;
    double camera_distance = 3.0;

    int enable_elastic_band;
    int band_attached_link = 0;

    void load_from_yaml(const std::string &filename)
    {
        auto cfg = YAML::LoadFile(filename);
        try
        {
            robot = cfg["robot"].as<std::string>();
            robot_scene = cfg["robot_scene"].as<std::string>();
            domain_id = cfg["domain_id"].as<int>();
            interface = cfg["interface"].as<std::string>();
            use_joystick = cfg["use_joystick"].as<int>();
            joystick_type = cfg["joystick_type"].as<std::string>();
            joystick_device = cfg["joystick_device"].as<std::string>();
            joystick_bits = cfg["joystick_bits"].as<int>();
            print_scene_information = cfg["print_scene_information"].as<int>();
            enable_elastic_band = cfg["enable_elastic_band"].as<int>();
        }
        catch(const std::exception& e)
        {
            std::cerr << e.what() << '\n';
            exit(EXIT_FAILURE);
        }
    }
} config;

/* ---------- Command Line Parameters ---------- */
namespace po = boost::program_options;

//※ This function must be called at the beginning of main() function
inline po::variables_map helper(int argc, char** argv)
{
    po::options_description desc("Unitree Mujoco");
    desc.add_options()
        ("help,h", "Show help message")
        ("domain_id,i", po::value<int>(&config.domain_id), "DDS domain ID; -i 0")
        ("network,n", po::value<std::string>(&config.interface), "DDS network interface; -n eth0")
        ("robot,r", po::value<std::string>(&config.robot), "Robot type; -r go2")
        ("scene,s", po::value<std::filesystem::path>(&config.robot_scene), "Robot scene file; -s scene_terrain.xml")
        ("headless", po::value<bool>(&config.headless), "Run real-time simulation without creating a GLFW window")
        ("start_paused", po::value<int>(&config.start_paused), "Start simulation paused; --start_paused 1")
        ("init_stand_pose", po::value<int>(&config.init_stand_pose), "Initialize G1 at nominal stand pose; --init_stand_pose 1")
        ("init_root_z", po::value<double>(&config.init_root_z), "Root z used with --init_stand_pose for G1; --init_root_z 0.763")
        ("auto_start_delay_s", po::value<double>(&config.auto_start_delay_s), "If start_paused=1, start automatically after this wall-time delay; negative disables")
        ("camera_track_body", po::value<std::string>(&config.camera_track_body), "Body followed by the GUI camera; empty keeps the MuJoCo default")
        ("camera_azimuth", po::value<double>(&config.camera_azimuth), "GUI tracking camera azimuth in degrees")
        ("camera_elevation", po::value<double>(&config.camera_elevation), "GUI tracking camera elevation in degrees")
        ("camera_distance", po::value<double>(&config.camera_distance), "GUI tracking camera distance in metres")
    ;

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    
    if (vm.count("help"))
    {
        std::cout << desc << std::endl;
        exit(0);
    }

    return vm;
}

}
