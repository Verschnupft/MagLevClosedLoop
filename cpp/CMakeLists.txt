cmake_minimum_required(VERSION 3.20)
project(maglevcontrol LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Stage classes. Link this into a hardware host.
add_library(maglevcontrol STATIC
  src/plant.cpp
  src/rotation.cpp
  src/control_loop.cpp
  src/reference/piecewise_constant.cpp
  src/compensation/passthrough.cpp
  src/estimation/hall_field_model.cpp
  src/estimation/gauss_newton.cpp
  src/estimation/neural.cpp
  src/filtering/kalman.cpp
  src/filtering/difference.cpp
  src/filtering/bandwidth.cpp
  src/control/cascaded_pid.cpp
  src/control/imc.cpp
  src/actuation/halbach_dq.cpp
)
target_include_directories(maglevcontrol PUBLIC include)
set_target_properties(maglevcontrol PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(maglevcontrol PRIVATE /W4)
else()
  target_compile_options(maglevcontrol PRIVATE -Wall -Wextra -Wpedantic)
endif()

# C interface as a shared library, loaded by the Python adapter (maglevclosedloop/native.py).
add_library(maglevcontrol_c SHARED src/c_api.cpp)
target_link_libraries(maglevcontrol_c PRIVATE maglevcontrol)
set_target_properties(maglevcontrol_c PROPERTIES PREFIX "" OUTPUT_NAME maglevcontrol)
if(MINGW)
  target_link_options(maglevcontrol_c PRIVATE -static)  # no MinGW runtime DLLs needed at load time
endif()
