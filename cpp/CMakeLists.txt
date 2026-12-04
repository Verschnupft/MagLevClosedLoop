cmake_minimum_required(VERSION 3.24)
project(maglevcontrol LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
# CUDA and TensorRT stages (Gauss-Newton on the GPU, networks as TensorRT engines). Needs the CUDA toolkit,
# TensorRT (TensorRT_ROOT or the TENSORRT_ROOT environment variable) and, on Windows, MSVC as host compiler.
option(MAGLEVCONTROL_CUDA "Build the CUDA and TensorRT stages" OFF)

if(MSVC)
  set(MAGLEVCONTROL_WARNINGS /W4 /permissive-)
  # Exception handling per target (below) instead of the global /EHsc.
  string(REPLACE "/EHsc" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
  set(MAGLEVCONTROL_NO_EXCEPTIONS /EHs-c- /D_HAS_EXCEPTIONS=0)
  set(MAGLEVCONTROL_EXCEPTIONS /EHsc)
else()
  set(MAGLEVCONTROL_WARNINGS -Wall -Wextra -Wpedantic)
  set(MAGLEVCONTROL_NO_EXCEPTIONS -fno-exceptions)
  set(MAGLEVCONTROL_EXCEPTIONS)
endif()

# Stage classes. Link this into a hardware host. Built without exceptions, as in a TwinCAT kernel module: errors are
# `Status` values.
add_library(maglevcontrol STATIC
  src/plant.cpp
  src/rotation.cpp
  src/control_loop.cpp
  src/parameters.cpp
  src/configured_loop.cpp
  src/reference/piecewise_constant.cpp
  src/reference/scheduled_motion.cpp
  src/reference/trapezoidal_motion.cpp
  src/compensation/passthrough.cpp
  src/estimation/hall_field_model.cpp
  src/estimation/gauss_newton.cpp
  src/estimation/neural.cpp
  src/estimation/initial_pose.cpp
  src/filtering/kalman.cpp
  src/filtering/bandwidth.cpp
  src/filtering/low_pass_difference.cpp
  src/control/cascaded_pid.cpp
  src/control/imc.cpp
  src/actuation/halbach_dq.cpp
)
target_include_directories(maglevcontrol PUBLIC include)
set_target_properties(maglevcontrol PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(maglevcontrol PRIVATE ${MAGLEVCONTROL_WARNINGS} ${MAGLEVCONTROL_NO_EXCEPTIONS})

if(MAGLEVCONTROL_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  # CMake < 3.26 does not know the nvcc C++20 flag with an MSVC host compiler.
  if(NOT CMAKE_CUDA20_STANDARD_COMPILE_OPTION)
    set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
    set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
  endif()
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
  set(TensorRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT installation (include/, lib/)")
  find_path(TensorRT_INCLUDE_DIR NvInfer.h HINTS "${TensorRT_ROOT}/include" REQUIRED)
  find_library(TensorRT_LIBRARY NAMES nvinfer_11 nvinfer_10 nvinfer HINTS "${TensorRT_ROOT}/lib" REQUIRED)

  # GPU stages. They implement the same interfaces as the CPU stages; the headers expose no CUDA or TensorRT type.
  # They use exceptions internally (CUDA and TensorRT set-up) and report errors as `Status`.
  add_library(maglevcontrol_cuda STATIC
    src/estimation/cuda_gauss_newton.cu
    src/estimation/tensorrt_network.cpp
  )
  target_include_directories(maglevcontrol_cuda PRIVATE "${TensorRT_INCLUDE_DIR}")
  target_link_libraries(maglevcontrol_cuda PUBLIC maglevcontrol PRIVATE CUDA::cudart_static "${TensorRT_LIBRARY}")
  set_target_properties(maglevcontrol_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
  # No fast math: the field model keeps IEEE double precision.
  target_compile_options(maglevcontrol_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${MAGLEVCONTROL_WARNINGS}>
    $<$<COMPILE_LANGUAGE:CXX>:${MAGLEVCONTROL_EXCEPTIONS}>
    $<$<COMPILE_LANGUAGE:CUDA>:--Werror=all-warnings>
  )
endif()

# C interface as a shared library, loaded by the Python adapter (maglevclosedloop/native.py). It turns a failed
# `Status` into an error code with exceptions internally.
add_library(maglevcontrol_c SHARED src/c_api.cpp)
target_link_libraries(maglevcontrol_c PRIVATE maglevcontrol)
target_compile_options(maglevcontrol_c PRIVATE ${MAGLEVCONTROL_WARNINGS} ${MAGLEVCONTROL_EXCEPTIONS})
# Import library of the DLL under another name than the static stage library (both are .lib with MSVC).
set_target_properties(maglevcontrol_c PROPERTIES PREFIX "" OUTPUT_NAME maglevcontrol ARCHIVE_OUTPUT_NAME maglevcontrol_c)
if(MAGLEVCONTROL_CUDA)
  target_link_libraries(maglevcontrol_c PRIVATE maglevcontrol_cuda)
  target_compile_definitions(maglevcontrol_c PRIVATE MAGLEVCONTROL_HAS_CUDA)
endif()
if(MINGW)
  target_link_options(maglevcontrol_c PRIVATE -static)  # no MinGW runtime DLLs needed at load time
endif()
