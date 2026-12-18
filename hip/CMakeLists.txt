cmake_minimum_required(VERSION 3.28)
project(riverflash_hip LANGUAGES CXX HIP)

set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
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


file(GLOB RF_CORE_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/core/*.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/core/os/*.cpp)
add_library(rf_core STATIC ${RF_CORE_SOURCES})
set_source_files_properties(${RF_CORE_SOURCES} PROPERTIES LANGUAGE HIP)
target_include_directories(rf_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/engine/src
  ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../native/third_party
)
target_link_libraries(rf_core PUBLIC hip::device ${CMAKE_DL_LIBS})
target_compile_options(rf_core PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/core/hip_compat.h>)

add_executable(rf_core_smoke tests/core_smoke.hip)
target_link_libraries(rf_core_smoke PRIVATE rf_core hip::device)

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

add_executable(rf_ops_smoke
  tests/ops_smoke.hip
  src/norm_rope.hip
  src/attn_bf16.hip
)
target_include_directories(rf_ops_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(rf_ops_smoke PRIVATE hip::device)
target_compile_options(rf_ops_smoke PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument>)

add_executable(rf_convrot_smoke
  tests/convrot_smoke.hip
  src/convrot.hip
  src/gemm_i8_rowwise.hip
)
target_include_directories(rf_convrot_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${ROCWMMA_INCLUDE})
target_link_libraries(rf_convrot_smoke PRIVATE hip::device)
target_compile_options(rf_convrot_smoke PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument>)

add_library(rf_backend STATIC
  src/gemm_bf16.hip
  src/gemm_i8_groupwise.hip
  src/gemm_i8_rowwise.hip
  src/convrot.hip
  src/norm_rope.hip
  src/attn_bf16.hip
)
target_include_directories(rf_backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${ROCWMMA_INCLUDE})
target_link_libraries(rf_backend PUBLIC hip::device)
target_compile_options(rf_backend PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument>)

add_subdirectory(engine)
