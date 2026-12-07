/*
   Copyright DMLAB at Georgia State University

   This file is part of An Extended Noise-Aware PIL Dataset creation project.

   PIL dataset creation is free software: you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.

   PIL dataset creation is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with [PROJECT NAME]. If not, see <https://www.gnu.org/licenses/>.
*/

#include "config.hpp"
#include <yaml-cpp/yaml.h>

namespace ar_detection {
template <typename T>
static T yaml_value_or(const YAML::Node& node, const std::string& key, const T& fallback) {
    if (node[key]) {
        try {
            return node[key].as<T>();
        } catch (const YAML::Exception&) {
        }
    }
    return fallback;
}

Config load_config(const std::string& config_path) {
    Config config;
    YAML::Node root = YAML::LoadFile(config_path);
    YAML::Node p = root["parameters"];

    config.pos_gauss = p["pos_gauss"].as<double>();
    config.neg_gauss = p["neg_gauss"].as<double>();
    config.low_threshold = p["low_threshold"].as<double>();
    config.high_threshold = p["high_threshold"].as<double>();
    config.dilation_size = p["dilation_size"].as<int>();
    config.gap_size = p["gap_size"].as<int>();
    config.size_threshold = p["size_threshold"].as<int>();
    config.strength_threshold = p["strength_threshold"].as<double>();
    config.pil_threshold = p["pil_threshold"].as<double>();

    config.limb_mode = yaml_value_or<std::string>(p, "limb_mode", std::string("radius_frac"));
    config.limb_value = yaml_value_or<double>(p, "limb_value", 1.0);
    config.limb_rsun_px = yaml_value_or<double>(p, "limb_rsun_px", 1625.4);
    config.disk_threshold = yaml_value_or<double>(p, "disk_threshold", 1.0);
    config.measure_disk = yaml_value_or<bool>(p, "measure_disk", true);

    config.data_dir = root["directories"]["data_dir"].as<std::string>();
    config.output_dir = root["directories"]["output_dir"].as<std::string>();
    config.log_dir = root["directories"]["log_dir"].as<std::string>();
    return config;
}

std::unordered_map<std::string, std::string> parameter_map(const Config& config) {
    std::unordered_map<std::string, std::string> parameters;
    parameters["pos_gauss"] = std::to_string(config.pos_gauss);
    parameters["neg_gauss"] = std::to_string(config.neg_gauss);
    parameters["low_threshold"] = std::to_string(config.low_threshold);
    parameters["high_threshold"] = std::to_string(config.high_threshold);
    parameters["dilation_size"] = std::to_string(config.dilation_size);
    parameters["gap_size"] = std::to_string(config.gap_size);
    parameters["size_threshold"] = std::to_string(config.size_threshold);
    parameters["strength_threshold"] = std::to_string(config.strength_threshold);
    parameters["pil_threshold"] = std::to_string(config.pil_threshold);
    parameters["limb_mode"] = config.limb_mode;
    parameters["limb_value"] = std::to_string(config.limb_value);
    parameters["limb_rsun_px"] = std::to_string(config.limb_rsun_px);
    parameters["disk_threshold"] = std::to_string(config.disk_threshold);
    parameters["measure_disk"] = config.measure_disk ? "true" : "false";
    return parameters;
}

}
