cmake_minimum_required(VERSION 3.28)
project(riverflash_hip LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_ARCHITECTURES "gfx1151" CACHE STRING "AMD GPU targets")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(hip REQUIRED)
find_package(hipblaslt QUIET)
find_package(rocblas QUIET)

# The distro may ship a partial /usr/include/rocwmma; always prefer the ROCm tree.
set(ROCWMMA_INCLUDE "/opt/rocm/core-10.0/include/rocwmma" CACHE PATH "rocWMMA include directory")

add_executable(rf_smoke
  tests/smoke.hip
  src/gemm_bf16.hip
  src/gemm_i8_groupwise.hip
)
target_include_directories(rf_smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${ROCWMMA_INCLUDE}
)
target_link_libraries(rf_smoke PRIVATE hip::device)
target_compile_options(rf_smoke PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument>)

if(TARGET rocblas)
  target_link_libraries(rf_smoke PRIVATE rocblas)
endif()
