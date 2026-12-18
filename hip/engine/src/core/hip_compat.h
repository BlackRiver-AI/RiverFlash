#pragma once
// Small CUDA-ism shims for the hipified Tela core. The math is HIP's own
// bf16/fp16 conversion; these names only bridge upstream spelling.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#ifndef __float2bfloat16_rn
#define __float2bfloat16_rn __float2bfloat16
#endif

__host__ __device__ __forceinline__ __hip_bfloat162 __floats2bfloat162_rn(float lo, float hi) {
  return __hip_bfloat162{__float2bfloat16(lo), __float2bfloat16(hi)};
}
