#pragma once

#include <cuda_runtime.h>

namespace strata::kernels::decode_shared {

__device__ __forceinline__ float sigmoid_scale(float value, float gate) {
    const float sigmoid = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-gate)));
    // Match the standalone scale even for subnormals in a --use_fast_math TU.
    float scaled;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(scaled) : "f"(value), "f"(sigmoid));
    return scaled;
}

}  // namespace strata::kernels::decode_shared
