/*
   Copyright [2023] [Ziba Khani]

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

   Modified (see comments on read_header and write_table).
*/

#include "io.hpp"
#include <fitsio.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void check_fits(int status, const std::string& filename) {
    if (status) {
        char message[FLEN_STATUS];
        fits_get_errstatus(status, message);
        throw std::runtime_error(filename + ": " + message);
    }
}

class FitsFile {
  public:
    explicit FitsFile(const std::string& filename) {
        int status = 0;
        fits_open_file(&file_, filename.c_str(), READONLY, &status);
        if (status) {
            int close_status = 0;
            if (file_)
                fits_close_file(file_, &close_status);
            check_fits(status, filename);
        }
    }
    ~FitsFile() {
        int status = 0;
        if (file_)
            fits_close_file(file_, &status);
    }
    FitsFile(const FitsFile&) = delete;
    FitsFile& operator=(const FitsFile&) = delete;
    fitsfile* get() const { return file_; }

  private:
    fitsfile* file_ = nullptr;
};

H5::DataType image_type(const cv::Mat& image) {
    switch (image.type()) {
    case CV_8UC1:
        return H5::PredType::NATIVE_UINT8;
    case CV_8SC1:
        return H5::PredType::NATIVE_INT8;
    case CV_16UC1:
        return H5::PredType::NATIVE_UINT16;
    case CV_16SC1:
        return H5::PredType::NATIVE_INT16;
    case CV_32SC1:
        return H5::PredType::NATIVE_INT32;
    case CV_32FC1:
        return H5::PredType::NATIVE_FLOAT;
    case CV_64FC1:
        return H5::PredType::NATIVE_DOUBLE;
    default:
        throw std::invalid_argument("Unsupported cv::Mat data type for HDF5.");
    }
}

void write_attribute(H5::DataSet& dataset, const std::string& name, const std::string& value) {
    H5::DataSpace space(H5S_SCALAR);
    H5::StrType type(H5::PredType::C_S1, value.size());
    auto attribute = dataset.createAttribute(name, type, space);
    attribute.write(type, value);
}

}

namespace ar_detection::io {

cv::Mat read_image(const std::string& filename) {
    FitsFile source(filename + "[1]");
    int status = 0;
    int dimensions = 0;
    long shape[2] = {0, 0};
    check_fits(fits_get_img_dim(source.get(), &dimensions, &status), filename);
    if (dimensions != 2)
        throw std::invalid_argument(filename + ": expected a 2-D image");
    check_fits(fits_get_img_size(source.get(), 2, shape, &status), filename);
    for (long extent : shape) {
        if (extent <= 0 || extent > std::numeric_limits<int>::max())
            throw std::invalid_argument(filename + ": invalid image dimensions");
    }
    cv::Mat image(static_cast<int>(shape[1]), static_cast<int>(shape[0]), CV_64FC1);
    long first[2] = {1, 1};
    check_fits(fits_read_pix(source.get(), TDOUBLE, first,
                             static_cast<LONGLONG>(shape[0]) * shape[1], nullptr, image.data,
                             nullptr, &status),
               filename);
    return image;
}

H5::H5File create_h5_file(const std::string& filename) {
    return H5::H5File(filename, H5F_ACC_TRUNC);
}

void write_hdf5(H5::H5File& file, const cv::Mat& image, const std::string& name,
                const std::string& long_name, const std::string& description) {
    const cv::Mat continuous = image.isContinuous() ? image : image.clone();
    hsize_t shape[2] = {static_cast<hsize_t>(image.rows), static_cast<hsize_t>(image.cols)};
    H5::DataSpace space(2, shape);
    H5::DSetCreatPropList properties;
    properties.setChunk(2, shape);
    properties.setDeflate(6);
    auto type = image_type(image);
    auto dataset = file.createDataSet(name, type, space, properties);
    write_attribute(dataset, "Description", description);
    write_attribute(dataset, "LongName", long_name);
    dataset.write(continuous.data, type);
}

Metadata read_header(const std::string& filename) {
    std::unordered_map<std::string, std::string> key_value_pairs;

    FitsFile source(filename + "[1]");
    fitsfile* fitsFilePtr = source.get();
    int status = 0;
    int nkeys = 0;
    check_fits(fits_get_hdrspace(fitsFilePtr, &nkeys, nullptr, &status), filename);

    const std::vector<std::string> keys_to_extract = {
        "QUALITY",  "ORIGIN",   "CONTENT", "BUNIT",   "HARPNUM",  "TELESCOP",
        "WCSNAME",  "LAT_MIN",  "LAT_MAX", "LON_MIN", "LON_MAX",  "T_REC",
        "SIZE_ACR", "AREA_ACR", "CRPIX1",  "CRPIX2",  "RSUN_OBS", "CDELT1"};

    auto trim = [](const std::string& s) {
        const char* ws = " \t\r\n";
        size_t b = s.find_first_not_of(ws);
        if (b == std::string::npos)
            return std::string();
        size_t e = s.find_last_not_of(ws);
        return s.substr(b, e - b + 1);
    };

    char card[FLEN_CARD];
    for (int i = 1; i <= nkeys; ++i) {
        if (fits_read_record(fitsFilePtr, i, card, &status)) {
            fits_report_error(stderr, status);
            status = 0;
            continue;
        }

        std::string line(card);

        // Split on the FIRST '='. In a FITS card the keyword occupies
        // columns 1-8 and the value indicator "= " columns 9-10.
        size_t eq_pos = line.find('=');
        if (eq_pos == std::string::npos)
            continue; // COMMENT / HISTORY / END cards carry no '='

        std::string key = trim(line.substr(0, eq_pos));
        std::string value = line.substr(eq_pos + 1);

        // Drop the trailing "/ comment", but keep a '/' inside a quoted
        // string (dates and paths contain slashes).
        bool in_quotes = false;
        for (size_t p = 0; p < value.size(); ++p) {
            if (value[p] == '\'')
                in_quotes = !in_quotes;
            else if (value[p] == '/' && !in_quotes) {
                value = value.substr(0, p);
                break;
            }
        }

        value = trim(value);

        // Strip surrounding single quotes from string-valued cards
        if (value.size() >= 2 && value.front() == '\'' && value.back() == '\'')
            value = trim(value.substr(1, value.size() - 2));

        if (key.empty() || value.empty())
            continue;

        // Exact keyword match (substring matching would confuse e.g.
        // CRPIX1 with CRPIX10)
        for (const std::string& wanted : keys_to_extract) {
            if (key == wanted) {
                key_value_pairs[key] = value;
                break;
            }
        }
    }

    return key_value_pairs;
}

void write_table(const Metadata& properties, H5::H5File& file, const std::string& datasetName) {
    if (properties.empty())
        return;

    struct TableRow {
        const char* key;
        const char* value;
    };

    // Keep the actual strings alive while HDF5 reads through the pointers
    std::vector<std::string> keys, values;
    keys.reserve(properties.size());
    values.reserve(properties.size());
    for (const auto& kv : properties) {
        keys.push_back(kv.first);
        values.push_back(kv.second);
    }

    std::vector<TableRow> rows(properties.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        rows[i].key = keys[i].c_str();
        rows[i].value = values[i].c_str();
    }

    try {
        H5::StrType varStr(H5::PredType::C_S1, H5T_VARIABLE);
        H5::CompType rowType(sizeof(TableRow));
        rowType.insertMember("key", HOFFSET(TableRow, key), varStr);
        rowType.insertMember("value", HOFFSET(TableRow, value), varStr);

        hsize_t dims[1] = {static_cast<hsize_t>(rows.size())};
        H5::DataSpace dataSpace(1, dims);
        H5::DataSet dataSet = file.createDataSet(datasetName, rowType, dataSpace);
        dataSet.write(rows.data(), rowType);
        dataSet.close();
    } catch (const H5::Exception& e) {
        std::cerr << "Error writing table '" << datasetName << "': " << e.getCDetailMsg()
                  << std::endl;
        throw;
    }
}
}
