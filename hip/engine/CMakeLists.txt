# RiverFlash HIP engine targets.
set(RF_ENGINE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(RF_ENGINE_INC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(RF_THIRD_PARTY ${CMAKE_CURRENT_SOURCE_DIR}/../../native/third_party)
set(RF_COMPAT ${RF_ENGINE_SRC}/core/hip_compat.h)

# Portable hipified kernels (excluding the paths replaced by rf_linear / rf_attn).
file(GLOB_RECURSE RF_KERNEL_SOURCES CONFIGURE_DEPENDS
  ${RF_ENGINE_SRC}/kernels/conv/conv1d.cu
  ${RF_ENGINE_SRC}/kernels/conv/conv1d.cpp
  ${RF_ENGINE_SRC}/kernels/conv/prepare.cu
  ${RF_ENGINE_SRC}/kernels/norm/norm.cu
  ${RF_ENGINE_SRC}/kernels/norm/gn_bf16.cu
  ${RF_ENGINE_SRC}/kernels/rope/rope.cu
  ${RF_ENGINE_SRC}/models/h3/kernels/*.cu
  ${RF_ENGINE_SRC}/models/qwen3vl/kernels/ops.cu
  ${RF_ENGINE_SRC}/models/common/sampler.cu
  ${RF_ENGINE_SRC}/models/common/guidance.cu
  ${RF_ENGINE_SRC}/models/common/liteca.cu
  ${RF_ENGINE_SRC}/models/common/horizon_basis.cu
  ${RF_ENGINE_SRC}/models/common/spectral_kernels.cu
)
# Not ported yet (P1/P2 or pending VAE/TAE/DWD kernel work): keep out of the default build.
list(FILTER RF_KERNEL_SOURCES EXCLUDE REGEX "models/h3/kernels/(tae|dwd_kernels|video_vae_quant|video_vae_w4a4|video_vae_patch|video_vae_attn)\\.cu$")
set_source_files_properties(${RF_KERNEL_SOURCES} PROPERTIES LANGUAGE HIP)
add_library(rf_kernels STATIC ${RF_KERNEL_SOURCES})
target_include_directories(rf_kernels PUBLIC ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY} /opt/rocm/core-10.0/include/hipblaslt)
target_compile_options(rf_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>
)
target_compile_definitions(rf_kernels PUBLIC TELA_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../native/assets")
target_link_libraries(rf_kernels PUBLIC rf_core hip::device)

# ---- Norm / RoPE base kernels ----
set(RF_NORM_SOURCES
  ${RF_ENGINE_SRC}/kernels/norm/norm.cu
  ${RF_ENGINE_SRC}/kernels/rope/rope.cu
)
set_source_files_properties(${RF_NORM_SOURCES} PROPERTIES LANGUAGE HIP)
add_library(rf_norm STATIC ${RF_NORM_SOURCES})
target_include_directories(rf_norm PUBLIC ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY})
target_compile_options(rf_norm PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_norm PUBLIC rf_core rf_backend hip::device)

# ---- HIP linear layer (INT8 ConvRot + BF16) ----
find_library(RF_HIPBLAS_LIB hipblas PATHS /opt/rocm/core-10.0/lib REQUIRED)
set(RF_LINEAR_SOURCES
  ${RF_ENGINE_SRC}/kernels/linear/linear_hip.cpp
  ${RF_ENGINE_SRC}/kernels/linear/linear_stubs.cpp
  ${RF_ENGINE_SRC}/kernels/linear/blas_hip.cpp
)
set_source_files_properties(${RF_LINEAR_SOURCES} PROPERTIES LANGUAGE HIP)
add_library(rf_linear STATIC ${RF_LINEAR_SOURCES})
target_include_directories(rf_linear PUBLIC
  ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY}
  /opt/rocm/core-10.0/include /opt/rocm/core-10.0/include/hipblaslt)
target_compile_options(rf_linear PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_linear PUBLIC rf_core rf_backend rf_norm hip::device ${RF_HIPBLAS_LIB})

add_executable(rf_linear_smoke tests/linear_smoke.hip)
target_include_directories(rf_linear_smoke PRIVATE ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY})
target_compile_options(rf_linear_smoke PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_linear_smoke PRIVATE rf_linear rf_core rf_backend rf_norm hip::device)

# ---- H3 dense attention (full non-causal MHA + QK norm/RoPE) ----
set(RF_ATTN_SOURCES ${RF_ENGINE_SRC}/kernels/attn/attn_hip.cpp)
set_source_files_properties(${RF_ATTN_SOURCES} PROPERTIES LANGUAGE HIP)
add_library(rf_attn STATIC ${RF_ATTN_SOURCES})
target_include_directories(rf_attn PUBLIC ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY})
target_compile_options(rf_attn PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_attn PUBLIC rf_core hip::device)

add_executable(rf_attn_smoke tests/attn_smoke.hip)
target_include_directories(rf_attn_smoke PRIVATE ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY})
target_compile_options(rf_attn_smoke PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_attn_smoke PRIVATE rf_attn rf_core hip::device)
