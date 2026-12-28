#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace mco {

void launch_smoke_add_f32(const float* a,
                          const float* b,
                          float* c,
                          int64_t n,
                          cudaStream_t stream);

}  // namespace mco
