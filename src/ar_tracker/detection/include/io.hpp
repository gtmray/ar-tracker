#pragma once

#include <H5Cpp.h>
#include <opencv2/core.hpp>
#include <string>
#include <unordered_map>

namespace ar_detection::io {

using Metadata = std::unordered_map<std::string, std::string>;

cv::Mat read_image(const std::string& filename);
Metadata read_header(const std::string& filename);
H5::H5File create_h5_file(const std::string& filename);
void write_hdf5(H5::H5File& file, const cv::Mat& image, const std::string& name,
                const std::string& long_name, const std::string& description);
void write_table(const Metadata& properties, H5::H5File& file, const std::string& name);

}
