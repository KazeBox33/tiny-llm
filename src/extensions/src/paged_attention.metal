#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

template <typename T>
[[kernel]] void paged_cache_update_kernel(
    device const T* values [[buffer(0)]],
    device T* pages [[buffer(1)]],
    constant int& page_id [[buffer(2)]],
    constant int& start [[buffer(3)]],
    constant int& page_size [[buffer(4)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {
    // One thread per feature: values[0,h,t,d] -> pages[page_id,h,start+t,d].
    const uint d = pos.x, t = pos.y, h = pos.z;
    const uint dim = grid.x, length = grid.y, heads = grid.z;
    const size_t src = (size_t(h) * length + t) * dim + d;
    const size_t dst = ((size_t(page_id) * heads + h) * page_size + start + t) * dim + d;
    pages[dst] = values[src];
}

instantiate_kernel("paged_cache_update_bf16", paged_cache_update_kernel, bfloat16_t);
instantiate_kernel("paged_cache_update_f32", paged_cache_update_kernel, float);
