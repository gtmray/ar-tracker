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

#include "segmentation.hpp"
#include "debug.hpp"
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

namespace ar_detection {
PolarityMaps identify_polarities(const cv::Mat& fits_image, const Config& config) {
    cv::Mat pos_map, neg_map;
    fits_image.copyTo(pos_map);
    fits_image.copyTo(neg_map);

    cv::Mat pos_mask = (fits_image < config.pos_gauss);
    cv::Mat neg_mask = (fits_image > config.neg_gauss);

    pos_map.setTo(0, pos_mask);
    cv::Mat negatedMask_pos;
    cv::bitwise_not(pos_mask, negatedMask_pos);
    pos_map.setTo(1, negatedMask_pos);
    cv::Mat pos_8bit;
    pos_map.convertTo(pos_8bit, CV_8U);

    neg_map.setTo(0, neg_mask);
    cv::Mat negatedMask_neg;
    cv::bitwise_not(neg_mask, negatedMask_neg);
    neg_map.setTo(1, negatedMask_neg);
    cv::Mat neg_8bit;
    neg_map.convertTo(neg_8bit, CV_8U);

    return {pos_8bit, neg_8bit};
}

cv::Mat dilate_mask(const cv::Mat& edges, const Config& config) {
    cv::Mat dilated_edges;
    cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_RECT, cv::Size(config.dilation_size, config.dilation_size));
    cv::dilate(edges, dilated_edges, kernel);
    cv::dilate(dilated_edges, dilated_edges, kernel);
    return dilated_edges;
}

cv::Mat extract_pil(const cv::Mat& pos_dil_edge, const cv::Mat& neg_dil_edge) {
    cv::Mat a, b, intersection;
    if (pos_dil_edge.type() != CV_8UC1)
        pos_dil_edge.convertTo(a, CV_8U);
    else
        a = pos_dil_edge;
    if (neg_dil_edge.type() != CV_8UC1)
        neg_dil_edge.convertTo(b, CV_8U);
    else
        b = neg_dil_edge;
    cv::bitwise_and(a, b, intersection);
    return intersection;
}

cv::Mat overlap_union(const cv::Mat& pos_dil, const cv::Mat& neg_dil) {
    cv::Mat a, b;
    if (pos_dil.type() != CV_8UC1)
        pos_dil.convertTo(a, CV_8U);
    else
        a = pos_dil;
    if (neg_dil.type() != CV_8UC1)
        neg_dil.convertTo(b, CV_8U);
    else
        b = neg_dil;

    cv::Mat union_mask, overlap_mask;
    cv::bitwise_or(a, b, union_mask);
    cv::bitwise_and(a, b, overlap_mask);

    DBG("  union non-zero: " << cv::countNonZero(union_mask));
    DBG("  overlap non-zero: " << cv::countNonZero(overlap_mask));

    cv::Mat labels, stats, centroids;
    int ncomp = cv::connectedComponentsWithStats(union_mask, labels, stats, centroids, 8, CV_32S);
    DBG("  components: " << ncomp - 1);

    std::vector<unsigned char> keep(ncomp, 0);
    for (int y = 0; y < labels.rows; ++y) {
        const int* lrow = labels.ptr<int>(y);
        const unsigned char* orow = overlap_mask.ptr<unsigned char>(y);
        for (int x = 0; x < labels.cols; ++x) {
            int lb = lrow[x];
            if (orow[x] && lb > 0)
                keep[lb] = 1;
        }
    }

    cv::Mat out = cv::Mat::zeros(labels.size(), CV_8U);
    for (int y = 0; y < labels.rows; ++y) {
        const int* lrow = labels.ptr<int>(y);
        unsigned char* orow = out.ptr<unsigned char>(y);
        for (int x = 0; x < labels.cols; ++x) {
            int lb = lrow[x];
            if (lb > 0 && keep[lb])
                orow[x] = 1;
        }
    }
    return out;
}

cv::Mat filter_components(const cv::Mat& thinComponents, const std::string& type,
                          const Config& config) {
    int threshold_size;
    if (type == "pil")
        threshold_size = config.pil_threshold;
    else if (type == "ar")
        threshold_size = config.size_threshold;
    else
        throw std::invalid_argument("Invalid type provided. Expected 'pil' or 'ar'.");

    cv::Mat input8;
    if (thinComponents.type() != CV_8UC1)
        thinComponents.convertTo(input8, CV_8U);
    else
        input8 = thinComponents;

    cv::Mat labels, stats, centroids;
    int ncomp = cv::connectedComponentsWithStats(input8, labels, stats, centroids, 8, CV_32S);
    DBG("  sizeFilter(" << type << "): components=" << ncomp - 1);

    std::vector<unsigned char> keep(ncomp, 0);
    for (int idx = 1; idx < ncomp; ++idx) {
        if (stats.at<int>(idx, cv::CC_STAT_AREA) >= threshold_size)
            keep[idx] = 1;
    }

    cv::Mat out = cv::Mat::zeros(labels.size(), CV_8UC1);
    for (int y = 0; y < labels.rows; ++y) {
        const int* lrow = labels.ptr<int>(y);
        unsigned char* orow = out.ptr<unsigned char>(y);
        for (int x = 0; x < labels.cols; ++x) {
            int lb = lrow[x];
            if (lb > 0 && keep[lb])
                orow[x] = 1;
        }
    }
    return out;
}
}
