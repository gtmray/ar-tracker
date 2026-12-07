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
#include "detector.hpp"
#include <H5Cpp.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;
namespace {
using namespace ar_detection;
std::vector<std::string> list_magnetograms(const std::string& directory_path) {
    std::vector<std::string> file_list;
    std::error_code error;
    fs::directory_iterator entries(directory_path, error);
    if (error) {
        std::cerr << "Error: Failed to open directory '" << directory_path << "'." << std::endl;
        return file_list;
    }
    for (const auto& entry : entries) {
        std::string filename = entry.path().filename().string();
        if (filename.find("magnetogram.fits") != std::string::npos)
            file_list.push_back(filename);
    }
    std::sort(file_list.begin(), file_list.end());
    return file_list;
}

int create_directory(const std::string& out_dir) {
    fs::path p = fs::path(out_dir).lexically_normal();
    if (!p.has_filename())
        p = p.parent_path();

    std::error_code ec;
    fs::create_directories(p, ec);
    std::error_code status_ec;
    if (!fs::is_directory(p, status_ec)) {
        const std::error_code reason =
            ec ? ec : (status_ec ? status_ec : std::make_error_code(std::errc::not_a_directory));
        std::cerr << "Failed to create directory " << p << ": " << reason.message() << std::endl;
        return 1;
    }
    return 0;
}

int run(int argc, char* argv[]) {
    std::cout << "Running in CPU mode." << std::endl;

    Config config = load_config("config.yaml");
    std::cout << "Size Threshold: " << config.size_threshold << std::endl;
    std::cout << "Positive Gauss Threshold: " << config.pos_gauss << std::endl;
    std::cout << "Negative Gauss Threshold: " << config.neg_gauss << std::endl;
    std::cout << "Limb mode: " << config.limb_mode << "  value: " << config.limb_value
              << "  measure_disk: " << (config.measure_disk ? "true" : "false")
              << "  fallback R: " << config.limb_rsun_px << " px" << std::endl;

    if (argc < 2) {
        std::cerr << "Please provide year/month/day as a command-line argument." << std::endl;
        return 1;
    }

    std::string day = argv[1];
    std::cout << "Processing full-disk(year/month/day): " << day << std::endl;

    std::string data_dir = (fs::path(config.data_dir) / day).string() + "/";
    std::string out_dir = (fs::path(config.output_dir) / day).string() + "/";
    std::string log_fn = (fs::path(config.log_dir) / day).string() + "/";

    if (create_directory(out_dir) != 0 || create_directory(log_fn) != 0)
        return 1;

    std::vector<std::string> file_names = list_magnetograms(data_dir);
    std::cout << "Found " << file_names.size() << " magnetogram file(s) in " << data_dir
              << std::endl;
    if (file_names.empty()) {
        std::cerr << "No magnetogram files found in " << data_dir << std::endl;
        return 1;
    }

    std::ofstream logfile(log_fn + "run.log");
    if (!logfile.is_open()) {
        std::cerr << "Failed to open log file at: " << log_fn << std::endl;
        return 1;
    }

    auto startTime = std::chrono::high_resolution_clock::now();

    int i = 0;
    int n_failed = 0;
    for (const auto& file : file_names) {
        std::string in_file_path = data_dir + file;
        std::cout << "\n=== [" << (i + 1) << "/" << file_names.size() << "] " << in_file_path
                  << " ===" << std::endl;
        try {
            process_frame(in_file_path, out_dir, logfile, config);
        } catch (const H5::Exception& e) {
            std::cerr << "HDF5 EXCEPTION on " << in_file_path << ": " << e.getDetailMsg()
                      << std::endl;
            write_log(logfile, "HDF5 exception: " + e.getDetailMsg() + " on " + in_file_path);
            n_failed++;
        } catch (const std::exception& e) {
            std::cerr << "EXCEPTION on " << in_file_path << ": " << e.what() << std::endl;
            write_log(logfile, std::string("Exception: ") + e.what() + " on " + in_file_path);
            n_failed++;
        }
        i++;
    }

    logfile.close();

    auto endTime = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
    std::cout << "\nFull-disk: " << day << " Execution time: " << duration.count() << " ms"
              << std::endl;

    if (n_failed > 0) {
        std::cerr << n_failed << " of " << file_names.size() << " file(s) failed" << std::endl;
        return 1;
    }
    return 0;
}
}

int main(int argc, char* argv[]) {
    try {
        return run(argc, argv);
    } catch (const H5::Exception& error) {
        std::cerr << "HDF5 error: " << error.getDetailMsg() << std::endl;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
    }
    return 1;
}
