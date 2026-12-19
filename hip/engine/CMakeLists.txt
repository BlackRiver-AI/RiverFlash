# RiverFlash HIP engine targets.
set(RF_ENGINE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(RF_ENGINE_INC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(RF_THIRD_PARTY ${CMAKE_CURRENT_SOURCE_DIR}/../../native/third_party)
set(RF_COMPAT ${RF_ENGINE_SRC}/core/hip_compat.h)
find_library(RF_HIPBLAS_LIB hipblas PATHS /opt/rocm/core-10.0/lib REQUIRED)
find_library(RF_HIPBLASLT_LIB hipblaslt PATHS /opt/rocm/core-10.0/lib REQUIRED)
find_package(OpenBLAS CONFIG REQUIRED HINTS /opt/rocm/core-10.0/lib/host-math)

# Portable hipified kernels (excluding the paths replaced by rf_linear / rf_attn).
file(GLOB_RECURSE RF_KERNEL_SOURCES CONFIGURE_DEPENDS
  ${RF_ENGINE_SRC}/kernels/conv/conv1d.cu
  ${RF_ENGINE_SRC}/kernels/conv/conv1d.cpp
  ${RF_ENGINE_SRC}/kernels/conv/prepare.cu
  ${RF_ENGINE_SRC}/kernels/conv/convolve_hip.cpp
  ${RF_ENGINE_SRC}/kernels/conv/conv3d_bf16_hip.cpp
  ${RF_ENGINE_SRC}/kernels/norm/norm.cu
  ${RF_ENGINE_SRC}/kernels/norm/gn_bf16.cu
  ${RF_ENGINE_SRC}/kernels/rope/rope.cu
  ${RF_ENGINE_SRC}/kernels/flash/flash_hip.cpp
  ${RF_ENGINE_SRC}/models/h3/kernels/*.cu
  ${RF_ENGINE_SRC}/models/h3/kernels/video_vae_attn_hip.cpp
  ${RF_ENGINE_SRC}/models/h3/kernels/video_vae_stubs.cpp
  ${RF_ENGINE_SRC}/models/qwen3vl/kernels/ops.cu
  ${RF_ENGINE_SRC}/models/qwen35/kernels/ops.cu
  ${RF_ENGINE_SRC}/models/qwen35/kernels/prefill.cu
  ${RF_ENGINE_SRC}/models/common/sampler.cu
  ${RF_ENGINE_SRC}/models/common/guidance.cu
  ${RF_ENGINE_SRC}/models/common/liteca.cu
  ${RF_ENGINE_SRC}/models/common/horizon_basis.cu
  ${RF_ENGINE_SRC}/models/common/spectral_kernels.cu
  ${RF_ENGINE_SRC}/models/common/hessian.cu
  ${RF_ENGINE_SRC}/kernels/attn/online_softmax.cu
  ${RF_ENGINE_SRC}/kernels/attn/attn_helpers_hip.cpp
  ${RF_ENGINE_SRC}/kernels/attn/spark/reblock_project.cu
  ${RF_ENGINE_SRC}/kernels/attn/spark/reblock.cu
  ${RF_ENGINE_SRC}/kernels/attn/spark/quantize.cu
  ${RF_ENGINE_SRC}/kernels/attn/spark/summarize.cu
  ${RF_ENGINE_SRC}/kernels/attn/spark/route.cu
  ${RF_ENGINE_SRC}/kernels/attn/spark/exact.cu
  ${RF_ENGINE_SRC}/kernels/attn/spark/spark.cu
  ${RF_ENGINE_SRC}/kernels/attn/window2d.cu
  ${RF_ENGINE_SRC}/models/relayvsr/kernels/ops.cu
  ${RF_ENGINE_SRC}/kernels/common/l2_hip.cpp
)
# Not ported yet (P1/P2 or pending VAE/TAE kernel work): keep out of the default build.
list(FILTER RF_KERNEL_SOURCES EXCLUDE REGEX "models/h3/kernels/(tae|video_vae_w4a4|video_vae_attn)\\.cu$")
set(RF_COMFY_KERNELS ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/comfy-kitchen)
set(RF_COMFY_ATTENTION
  ${RF_COMFY_KERNELS}/sage_attention/int8_attn.hip
  ${RF_COMFY_KERNELS}/sage_attention/quant_qk_int8.hip
  ${RF_COMFY_KERNELS}/sage_attention/quant_v_int8.hip)
set_source_files_properties(${RF_KERNEL_SOURCES} PROPERTIES LANGUAGE HIP)
add_library(rf_comfy_attention STATIC ${RF_COMFY_ATTENTION})
target_include_directories(rf_comfy_attention PRIVATE ${RF_COMFY_KERNELS})
target_link_libraries(rf_comfy_attention PUBLIC hip::device)
add_library(rf_kernels STATIC ${RF_KERNEL_SOURCES})
target_include_directories(rf_kernels PUBLIC ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY} ${ROCWMMA_INCLUDE} /opt/rocm/core-10.0/include /opt/rocm/core-10.0/include/hipblaslt)
target_compile_options(rf_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>
)
target_compile_definitions(rf_kernels PUBLIC TELA_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../native/assets")
target_link_libraries(rf_kernels PUBLIC rf_comfy_attention rf_core hip::device ${RF_HIPBLAS_LIB} ${RF_HIPBLASLT_LIB})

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
set(RF_LINEAR_SOURCES
  ${RF_ENGINE_SRC}/kernels/linear/linear_hip.cpp
  ${RF_ENGINE_SRC}/kernels/linear/linear_stubs.cpp
  ${RF_ENGINE_SRC}/kernels/linear/blas_hip.cpp
  ${RF_ENGINE_SRC}/kernels/linear/quant_stubs.cpp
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
target_include_directories(rf_attn PUBLIC ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY} ${ROCWMMA_INCLUDE})
target_compile_options(rf_attn PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_attn PUBLIC rf_kernels rf_core hip::device)

add_executable(rf_attn_smoke tests/attn_smoke.hip)
target_include_directories(rf_attn_smoke PRIVATE ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY} ${ROCWMMA_INCLUDE})
target_compile_options(rf_attn_smoke PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_attn_smoke PRIVATE rf_attn rf_core hip::device)

add_executable(rf_spark_smoke tests/spark_smoke.hip)
target_include_directories(rf_spark_smoke PRIVATE ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY} ${ROCWMMA_INCLUDE})
target_compile_options(rf_spark_smoke PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_spark_smoke PRIVATE rf_attn rf_kernels rf_core hip::device)

add_executable(rf_flash_smoke tests/flash_smoke.hip)
target_include_directories(rf_flash_smoke PRIVATE ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY})
target_compile_options(rf_flash_smoke PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_flash_smoke PRIVATE rf_kernels rf_core rf_backend hip::device)

add_executable(rf_dwd_smoke tests/dwd_smoke.hip)
target_include_directories(rf_dwd_smoke PRIVATE ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY} ${ROCWMMA_INCLUDE})
target_compile_options(rf_dwd_smoke PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_dwd_smoke PRIVATE rf_kernels rf_core hip::device)

add_executable(rf_relayvsr_smoke tests/relayvsr_smoke.hip)
target_include_directories(rf_relayvsr_smoke PRIVATE ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY} ${ROCWMMA_INCLUDE})
target_compile_options(rf_relayvsr_smoke PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_relayvsr_smoke PRIVATE rf_kernels rf_core hip::device)

add_executable(rf_conv_smoke tests/conv_smoke.hip)
target_include_directories(rf_conv_smoke PRIVATE ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY})
target_compile_options(rf_conv_smoke PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_conv_smoke PRIVATE rf_kernels rf_core hip::device ${RF_HIPBLAS_LIB})


# ---- Host model / pipeline / engine library ----
find_package(Threads REQUIRED)
set(RF_HOST_SOURCES
  ${RF_ENGINE_SRC}/nn/norm.cpp
  ${RF_ENGINE_SRC}/nn/linear.cpp
  ${RF_ENGINE_SRC}/nn/mlp.cpp
  ${RF_ENGINE_SRC}/plan/dense.cpp
  ${RF_ENGINE_SRC}/plan/make.cpp
  ${RF_ENGINE_SRC}/plan/cache.cu
  ${RF_ENGINE_SRC}/plan/spark.cpp
  ${RF_ENGINE_SRC}/lora/keys.cpp
  ${RF_ENGINE_SRC}/lora/stack.cpp
  ${RF_ENGINE_SRC}/lora/fold.cu
  ${RF_ENGINE_SRC}/lora/branch_stub.cpp
  ${RF_ENGINE_SRC}/models/common/blob_store.cpp
  ${RF_ENGINE_SRC}/models/common/dial.cpp
  ${RF_ENGINE_SRC}/models/common/graph.cpp
  ${RF_ENGINE_SRC}/models/common/liteca.cpp
  ${RF_ENGINE_SRC}/models/common/plato_key.cpp
  ${RF_ENGINE_SRC}/models/common/spectral.cpp
  ${RF_ENGINE_SRC}/models/common/quantize.cpp
  ${RF_ENGINE_SRC}/models/common/tokenizer.cpp
  ${RF_ENGINE_SRC}/models/common/tokenizer_load.cpp
  ${RF_ENGINE_SRC}/models/common/fit.cpp
  ${RF_ENGINE_SRC}/models/common/tile.cpp
  ${RF_ENGINE_SRC}/models/common/resample.cpp
  ${RF_ENGINE_SRC}/models/common/vram.cpp
  ${RF_ENGINE_SRC}/models/h3/adaln_prune.cpp
  ${RF_ENGINE_SRC}/models/h3/controlnet.cpp
  ${RF_ENGINE_SRC}/models/h3/layout.cpp
  ${RF_ENGINE_SRC}/models/h3/lora_policy.cpp
  ${RF_ENGINE_SRC}/models/h3/ref_lora.cpp
  ${RF_ENGINE_SRC}/models/h3/step_head.cpp
  ${RF_ENGINE_SRC}/models/h3/dit.cpp
  ${RF_ENGINE_SRC}/models/h3/dit_branch.cpp
  ${RF_ENGINE_SRC}/models/h3/dit_graph.cpp
  ${RF_ENGINE_SRC}/models/h3/dit_liteca.cpp
  ${RF_ENGINE_SRC}/models/h3/dit_quantize.cpp
  ${RF_ENGINE_SRC}/models/h3/dit_weights.cpp
  ${RF_ENGINE_SRC}/models/h3/dit_sampler.cpp
  ${RF_ENGINE_SRC}/models/h3/dit_spectral.cpp
  ${RF_ENGINE_SRC}/models/h3/dit_windowed.cpp
  ${RF_ENGINE_SRC}/models/h3/refmod.cpp
  ${RF_ENGINE_SRC}/models/h3/refmod_build.cpp
  ${RF_ENGINE_SRC}/models/h3/options.cpp
  ${RF_ENGINE_SRC}/models/h3/geometry.cpp
  ${RF_ENGINE_SRC}/models/h3/pack.cpp
  ${RF_ENGINE_SRC}/models/h3/request.cpp
  ${RF_ENGINE_SRC}/models/h3/cache.cpp
  ${RF_ENGINE_SRC}/models/h3/codecs.cpp
  ${RF_ENGINE_SRC}/models/h3/codecopsd.cpp
  ${RF_ENGINE_SRC}/models/h3/prompt_format.cpp
  ${RF_ENGINE_SRC}/models/h3/pipeline.cpp
  ${RF_ENGINE_SRC}/models/h3/pipeline/encode.cpp
  ${RF_ENGINE_SRC}/models/h3/pipeline/inpaint.cpp
  ${RF_ENGINE_SRC}/models/h3/pipeline/upscale.cpp
  ${RF_ENGINE_SRC}/models/h3/video_vae.cpp
  ${RF_ENGINE_SRC}/models/h3/video_vae_encode.cpp
  ${RF_ENGINE_SRC}/models/h3/audio_vae.cpp
  ${RF_ENGINE_SRC}/models/h3/audio_vae_weights.cpp
  ${RF_ENGINE_SRC}/models/h3/latent_upscaler.cpp
  ${RF_ENGINE_SRC}/models/h3/image_vae.cpp
  ${RF_ENGINE_SRC}/models/h3/tae_stub.cpp
  ${RF_ENGINE_SRC}/models/h3/dwd_head.cpp
  ${RF_ENGINE_SRC}/models/qwen3vl/qwen3vl.cpp
  ${RF_ENGINE_SRC}/models/qwen3vl/weights.cpp
  ${RF_ENGINE_SRC}/models/qwen3vl/tokens.cpp
  ${RF_ENGINE_SRC}/models/qwen35/qwen35.cpp
  ${RF_ENGINE_SRC}/models/relayvsr/dit.cpp
  ${RF_ENGINE_SRC}/models/relayvsr/dit_weights.cpp
  ${RF_ENGINE_SRC}/models/relayvsr/flash_vae.cpp
  ${RF_ENGINE_SRC}/models/relayvsr/options.cpp
  ${RF_ENGINE_SRC}/models/relayvsr/pipeline.cpp
  ${RF_ENGINE_SRC}/models/relayvsr/schedule.cpp
  ${RF_ENGINE_SRC}/engine/engine.cpp
  ${RF_ENGINE_SRC}/engine/c_api.cpp
  ${RF_ENGINE_SRC}/gpu/profile.cpp
  ${RF_ENGINE_SRC}/engine/options.cpp
  ${RF_ENGINE_SRC}/engine/banner.cpp
  ${RF_ENGINE_SRC}/engine/media.cpp
  ${RF_ENGINE_SRC}/engine/inpaint.cpp
  ${RF_ENGINE_SRC}/engine/registry_hip.cpp
)
set_source_files_properties(
  ${RF_ENGINE_SRC}/plan/cache.cu
  ${RF_ENGINE_SRC}/lora/fold.cu
  PROPERTIES LANGUAGE HIP)
add_library(rf_host STATIC ${RF_HOST_SOURCES})
target_include_directories(rf_host PUBLIC
  ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY}
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela
  /opt/rocm/core-10.0/include /opt/rocm/core-10.0/include/hipblaslt)
target_compile_definitions(rf_host PUBLIC
  TELA_STATIC TELA_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../native/assets")
target_compile_options(rf_host PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_host PUBLIC
  rf_kernels rf_linear rf_attn rf_norm rf_backend rf_core hip::device ${RF_HIPBLAS_LIB} Threads::Threads ${CMAKE_DL_LIBS})
target_link_libraries(rf_host PRIVATE OpenBLAS::OpenBLAS)

add_executable(rf_cli
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela/main.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela/render.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela/quantize.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela/refmod.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela/preview.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela/render_spec.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela/serve/jobs.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela/serve/routes.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela/serve/http.cpp
)
target_include_directories(rf_cli PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/apps/tela
  ${RF_ENGINE_SRC} ${RF_ENGINE_INC} ${RF_THIRD_PARTY}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../native/third_party/cpp-httplib
  /opt/rocm/core-10.0/include /opt/rocm/core-10.0/include/hipblaslt)
target_compile_options(rf_cli PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wno-unused-command-line-argument -include ${RF_COMPAT}>)
target_link_libraries(rf_cli PRIVATE rf_host Threads::Threads ${CMAKE_DL_LIBS})
