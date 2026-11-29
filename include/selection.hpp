#pragma once
#include "common.hpp"
#include <array>
inline constexpr const char* selection_version="shape-v1";
inline constexpr std::array<const char*,6> kernel_names={"naive","tiled16","tiled32","register64","cublas","auto"};
// Fixed from the job-3749 T4 training set, before held-out measurements.
// Custom implementations only: cuBLAS is an independent baseline.
inline int select_custom_kernel(int m,int n,int k){
    require(m>0 && n>0 && k>0,"invalid selection dimensions");
    const std::size_t blocks=((std::size_t(m)+63)/64)*((std::size_t(n)+63)/64);
    if(k>=64 && blocks>=16)return 3; // Register reuse with more output blocks.
    if(k<64 || (k>=512 && blocks<=4))return 0; // Shallow K or tiny long-K output.
    return 1; // Conservative shared-memory tile for other small outputs.
}
