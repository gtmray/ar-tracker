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

#include "detector.hpp"
#include "debug.hpp"
#include "geometry.hpp"
#include "io.hpp"
#include "segmentation.hpp"
#include <filesystem>

namespace fs = std::filesystem;
namespace ar_detection {
void write_log(std::ofstream& log, const std::string& message) { log << message << std::endl; }

void process_frame(const std::string& filename, const std::string& out_dir, std::ofstream& logfile,
                   const Config& config) {
    std::string output_fn_path =
        (fs::path(out_dir) / (fs::path(filename).stem().string() + ".h5")).string();
    // Write to a temporary file so a failed rerun leaves the previous result intact.
    std::string tmp_output_fn_path = output_fn_path + ".tmp";

    DBG("process_frame: start");

    cv::Mat fits_image = io::read_image(filename);
    const int nRows = fits_image.rows;
    const int nColumns = fits_image.cols;

    // --- measure the disk before anything else ---
    double cx = nColumns / 2.0;
    double cy = nRows / 2.0;
    double rsun_px = config.limb_rsun_px;

    if (config.measure_disk) {
        DiskGeometry disk = measure_disk(fits_image, config.disk_threshold);
        if (disk.ok) {
            cx = disk.cx;
            cy = disk.cy;
            rsun_px = disk.r;
            DBG("  disk: using measured centre (" << cx << ", " << cy << ")  R = " << rsun_px
                                                  << " px");
        } else {
            DBG("  disk: measurement failed -> centre (" << cx << ", " << cy << ")  R = " << rsun_px
                                                         << " px from config");
        }
    } else {
        DBG("  disk: measurement disabled -> centre (" << cx << ", " << cy << ")  R = " << rsun_px
                                                       << " px from config");
    }

    try {
        H5::H5File h5_fid = io::create_h5_file(tmp_output_fn_path);
        DBG("  h5 created");

        std::unordered_map<std::string, std::string> metadata = io::read_header(filename);
        DBG("  header entries: " << metadata.size());

        std::unordered_map<std::string, std::string> params = parameter_map(config);
        // record the geometry actually used for this frame
        params["disk_cx"] = std::to_string(cx);
        params["disk_cy"] = std::to_string(cy);
        params["disk_r_px"] = std::to_string(rsun_px);

        io::write_table(metadata, h5_fid, "lineage_metadata");
        io::write_table(params, h5_fid, "parameters");
        DBG("  metadata tables written");

        // 1. DETECT POLARITY REGIONS
        const auto polarities = identify_polarities(fits_image, config);
        const cv::Mat& neg_map = polarities.negative;
        const cv::Mat& pos_map = polarities.positive;
        DBG("  polarity regions done");

        // 1.1 SIZE THRESHOLD ON CONNECTED COMPONENTS
        cv::Mat pos_v1 = filter_components(pos_map, "ar", config);
        cv::Mat neg_v1 = filter_components(neg_map, "ar", config);
        DBG("  size filter done");

        // 2. DILATION
        cv::Mat neg_dil = dilate_mask(neg_v1, config);
        cv::Mat pos_dil = dilate_mask(pos_v1, config);
        DBG("  dilation done");

        // 3. LIMB CUT
        double limb_r = limb_radius_px(config, rsun_px, nRows, nColumns);
        DBG("  limb: mode=" << config.limb_mode << " value=" << config.limb_value
                            << " -> cut radius = " << limb_r << " px  at centre (" << cx << ", "
                            << cy << ")");

        cv::Mat pos_nolim = mask_outside_disk(pos_dil, limb_r, cx, cy, 0.0);
        cv::Mat neg_nolim = mask_outside_disk(neg_dil, limb_r, cx, cy, 0.0);
        DBG("  mask_outside_disk done");

        cv::Mat union_with_intersect = overlap_union(pos_nolim, neg_nolim);
        DBG("  overlap_union done");

        cv::Mat intersection = extract_pil(pos_nolim, neg_nolim);
        DBG("  extract_pil done");

        // Components can straddle the cut circle; cut the final rasters again.
        if (limb_r > 0.0) {
            union_with_intersect = mask_outside_disk(union_with_intersect, limb_r, cx, cy, 0.0);
            intersection = mask_outside_disk(intersection, limb_r, cx, cy, 0.0);
        }

        io::write_hdf5(h5_fid, intersection, "intersection", "intersection of pos and neg regions",
                       "intersection of pos and neg.");
        io::write_hdf5(h5_fid, union_with_intersect, "union_with_intersect",
                       "Union of pos and neg regions with overlapping",
                       "Union of pos and neg regions with overlapping.");
        DBG("  rasters written");

        h5_fid.close();
        // Replace the old result only after the new HDF5 file is complete.
        fs::rename(tmp_output_fn_path, output_fn_path);
    } catch (...) {
        // HDF5 handles are closed before removing this frame's partial output.
        std::error_code ec;
        fs::remove(tmp_output_fn_path, ec);
        if (ec) {
            const std::string message =
                "Failed to remove partial output " + tmp_output_fn_path + ": " + ec.message();
            std::cerr << message << std::endl;
            write_log(logfile, message);
        }
        throw;
    }
    DBG("process_frame: done");
}
}
