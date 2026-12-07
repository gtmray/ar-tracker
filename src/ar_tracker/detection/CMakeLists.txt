cmake_minimum_required(VERSION 3.12)
project(ar_detection CXX)

option(AR_DETECTOR_DEBUG "Print per-step debug output" OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(HDF5 REQUIRED COMPONENTS CXX)
find_package(yaml-cpp REQUIRED)

# CFITSIO ships no CMake config; search the usual prefixes (Homebrew, /usr/local, /usr).
find_path(CFITSIO_INCLUDE_DIR fitsio.h
  HINTS /opt/homebrew/include /usr/local/include /usr/include
  PATH_SUFFIXES cfitsio)
find_library(CFITSIO_LIBRARY NAMES cfitsio
  HINTS /opt/homebrew/lib /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu)
if(NOT CFITSIO_INCLUDE_DIR OR NOT CFITSIO_LIBRARY)
  message(FATAL_ERROR "CFITSIO not found. Install it (brew install cfitsio / apt install libcfitsio-dev).")
endif()

add_library(ar_detector_core STATIC
  src/config.cpp
  src/geometry.cpp
  src/segmentation.cpp
  src/detector.cpp
  src/io.cpp)
target_compile_features(ar_detector_core PUBLIC cxx_std_17)
set_target_properties(ar_detector_core PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(ar_detector_core PRIVATE $<$<BOOL:${AR_DETECTOR_DEBUG}>:AR_DETECTOR_DEBUG>)

target_include_directories(ar_detector_core PUBLIC
  include ${OpenCV_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS} ${CFITSIO_INCLUDE_DIR})

target_link_libraries(ar_detector_core PUBLIC
  ${OpenCV_LIBS} ${HDF5_LIBRARIES} ${CFITSIO_LIBRARY}
  yaml-cpp::yaml-cpp)

add_executable(ar_detect main.cpp)
target_link_libraries(ar_detect PRIVATE ar_detector_core)
set_target_properties(ar_detect PROPERTIES CXX_EXTENSIONS OFF)
