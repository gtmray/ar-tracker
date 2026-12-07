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

#include "geometry.hpp"
#include "debug.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace ar_detection {
DiskGeometry measure_disk(const cv::Mat& mag, double threshold, double tol) {
    DiskGeometry g;
    if (mag.empty())
        return g;

    const int rows = mag.rows;
    const int cols = mag.cols;
    const int midRow = rows / 2;
    const int midCol = cols / 2;

    // --- estimator 1: central row and column ---
    int x0 = -1, x1 = -1, y0 = -1, y1 = -1;
    for (int x = 0; x < cols; ++x) {
        if (std::abs(mag.at<double>(midRow, x)) > threshold) {
            if (x0 < 0)
                x0 = x;
            x1 = x;
        }
    }
    for (int y = 0; y < rows; ++y) {
        if (std::abs(mag.at<double>(y, midCol)) > threshold) {
            if (y0 < 0)
                y0 = y;
            y1 = y;
        }
    }

    if (x0 < 0 || y0 < 0) {
        DBG("  disk: no on-disk pixels along the central row/column");
        return g;
    }

    g.cx = (x0 + x1) / 2.0;
    g.cy = (y0 + y1) / 2.0;
    g.r = ((x1 - x0) + (y1 - y0)) / 4.0;
    g.ok = true;

    // --- estimator 2: bounding box of all valid pixels ---
    int bx0 = cols, bx1 = -1, by0 = rows, by1 = -1;
    for (int y = 0; y < rows; ++y) {
        const double* row = mag.ptr<double>(y);
        for (int x = 0; x < cols; ++x) {
            if (std::abs(row[x]) > threshold) {
                if (x < bx0)
                    bx0 = x;
                if (x > bx1)
                    bx1 = x;
                if (y < by0)
                    by0 = y;
                if (y > by1)
                    by1 = y;
            }
        }
    }

    if (bx1 >= 0 && by1 >= 0) {
        double bcx = (bx0 + bx1) / 2.0;
        double bcy = (by0 + by1) / 2.0;
        double br = ((bx1 - bx0) + (by1 - by0)) / 4.0;
        double diff = std::max({std::abs(g.cx - bcx), std::abs(g.cy - bcy), std::abs(g.r - br)});
        DBG("  disk: scan (" << g.cx << ", " << g.cy << ") R=" << g.r << " | bbox (" << bcx << ", "
                             << bcy << ") R=" << br);
        if (diff > tol)
            std::cerr << "WARNING: disk estimators disagree by " << diff << " px" << std::endl;
    }

    return g;
}

double limb_radius_px(const Config& config, double rsun_px, int imgRows, int imgCols) {
    const std::string& mode = config.limb_mode;

    if (mode == "none") {
        DBG("  limb: mode=none -> no cut");
        return -1.0;
    }

    double r = -1.0;

    if (mode == "formula") {
        // upstream (RSUN_OBS + 900) / CDELT1, with the measured radius
        r = rsun_px + 900.0 / 0.6;
    } else if (mode == "radius_px") {
        r = config.limb_value;
    } else if (mode == "radius_frac") {
        r = config.limb_value * rsun_px;
    } else if (mode == "angle") {
        double theta_deg = config.limb_value;
        if (theta_deg <= 0.0 || theta_deg >= 90.0) {
            DBG("  limb: angle " << theta_deg << " outside (0,90) -> no cut");
            return -1.0;
        }
        r = rsun_px * std::sin(theta_deg * M_PI / 180.0);
    } else {
        DBG("  limb: unknown mode '" << mode << "' -> no cut");
        return -1.0;
    }

    double halfDiag = 0.5 * std::sqrt((double)imgRows * imgRows + (double)imgCols * imgCols);
    if (r >= halfDiag)
        DBG("  limb: radius " << r << " px >= half-diagonal " << halfDiag
                              << " px -> the circle covers the frame, nothing is removed");

    return r;
}

cv::Mat mask_outside_disk(const cv::Mat& X, double radius_px, double cx, double cy,
                          double set_value) {
    if (radius_px < 0.0)
        return X.clone();

    cv::Mat mask = cv::Mat::zeros(X.rows, X.cols, CV_8U);
    cv::circle(mask,
               cv::Point(static_cast<int>(std::lround(cx)), static_cast<int>(std::lround(cy))),
               static_cast<int>(std::lround(radius_px)), cv::Scalar(1), -1);

    cv::Mat out = X.clone();
    out.setTo(set_value, mask == 0);
    return out;
}
}
