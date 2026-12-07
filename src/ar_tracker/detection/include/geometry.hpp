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
#include "config.hpp"
#include <opencv2/core.hpp>

namespace ar_detection {
struct DiskGeometry {
    double cx = 0.0;
    double cy = 0.0;
    double r = 0.0;
    bool ok = false;
};

DiskGeometry measure_disk(const cv::Mat& image, double threshold, double tolerance = 5.0);
double limb_radius_px(const Config& config, double solar_radius, int rows, int columns);
cv::Mat mask_outside_disk(const cv::Mat& image, double radius, double cx, double cy,
                          double value = 0.0);
}
