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
struct PolarityMaps {
    cv::Mat positive;
    cv::Mat negative;
};

PolarityMaps identify_polarities(const cv::Mat& image, const Config& config);
cv::Mat dilate_mask(const cv::Mat& mask, const Config& config);
cv::Mat extract_pil(const cv::Mat& positive, const cv::Mat& negative);
cv::Mat overlap_union(const cv::Mat& positive, const cv::Mat& negative);
cv::Mat filter_components(const cv::Mat& mask, const std::string& kind, const Config& config);
}
