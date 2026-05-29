cmake_minimum_required(VERSION 3.16)
project(occlusion_detector LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(HAS_TENSORRT "Build with NVIDIA TensorRT support" OFF)
option(BUILD_EXAMPLE "Build example application" ON)

# ---------------------------------------------------------------------------
# OpenCV (always required)
# ---------------------------------------------------------------------------
find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn imgcodecs ml objdetect)

# ---------------------------------------------------------------------------
# TensorRT (optional, only on NVIDIA platforms)
# ---------------------------------------------------------------------------
if(HAS_TENSORRT)
    enable_language(CUDA)
    find_package(CUDA REQUIRED)

    # TensorRT install path — adjust for your system
    set(TENSORRT_DIR "" CACHE PATH "TensorRT installation directory")
    if(NOT TENSORRT_DIR)
        # Common Orin paths
        if(EXISTS "/usr/src/tensorrt")
            set(TENSORRT_DIR "/usr/src/tensorrt")
        elseif(EXISTS "/usr/local/tensorrt")
            set(TENSORRT_DIR "/usr/local/tensorrt")
        endif()
    endif()

    find_path(TENSORRT_INCLUDE_DIR NvInfer.h
        HINTS ${TENSORRT_DIR}/include /usr/include/aarch64-linux-gnu)
    find_library(TENSORRT_NVINFER nvinfer
        HINTS ${TENSORRT_DIR}/lib /usr/lib/aarch64-linux-gnu)
    find_library(TENSORRT_NVPARSER nvonnxparser
        HINTS ${TENSORRT_DIR}/lib /usr/lib/aarch64-linux-gnu)

    if(TENSORRT_INCLUDE_DIR AND TENSORRT_NVINFER)
        message(STATUS "TensorRT found: ${TENSORRT_INCLUDE_DIR}")
        add_definitions(-DHAS_TENSORRT)
    else()
        message(WARNING "TensorRT not found. Building without TensorRT support.")
        set(HAS_TENSORRT OFF)
    endif()
endif()

# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------
add_library(occlusion_detector SHARED
    occlusion_detector.cpp
)

target_include_directories(occlusion_detector PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(occlusion_detector PUBLIC
    ${OpenCV_LIBS}
)

if(HAS_TENSORRT)
    target_include_directories(occlusion_detector PRIVATE
        ${TENSORRT_INCLUDE_DIR}
        ${CUDA_INCLUDE_DIRS}
    )
    target_link_libraries(occlusion_detector PUBLIC
        ${TENSORRT_NVINFER}
        ${TENSORRT_NVPARSER}
        ${CUDA_LIBRARIES}
    )
endif()

# ---------------------------------------------------------------------------
# Example application
# ---------------------------------------------------------------------------
if(BUILD_EXAMPLE)
    add_executable(occlusion_example example.cpp)
    target_link_libraries(occlusion_example occlusion_detector)
endif()
