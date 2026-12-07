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

#pragma once
#include <string>
#include <unordered_map>

namespace ar_detection {
struct Config {
    double pos_gauss;
    double neg_gauss;
    double low_threshold;
    double high_threshold;
    int dilation_size;
    int gap_size;
    int size_threshold;
    int pil_threshold;
    double strength_threshold;

    // --- limb cutting ---
    std::string limb_mode; // none | formula | radius_px | radius_frac | angle
    double limb_value;     // meaning depends on limb_mode
    double limb_rsun_px;   // fallback radius when the measurement fails
    double disk_threshold; // |B| above which a pixel counts as on-disk
    bool measure_disk;     // measure the disk per frame

    std::string data_dir;
    std::string output_dir;
    std::string log_dir;
};

Config load_config(const std::string& path);
std::unordered_map<std::string, std::string> parameter_map(const Config& config);
}
