#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

inline float row_inverse_rms(float sum, uint dim, float eps, threadgroup float* partials,
                             ushort group, ushort lane, uint groups) {
    sum = simd_sum(sum);
    if (groups == 1) return rsqrt(sum / float(dim) + eps);

    if (lane == 0) partials[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        float total = simd_sum(lane < groups ? partials[lane] : 0.0f);
        if (lane == 0) partials[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partials[0];
}

template <typename T>
[[kernel]] void week2_rms_norm_register_cached(
    device const T* x [[buffer(0)]], device const T* weight [[buffer(1)]], device T* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]], constant float& eps [[buffer(4)]],
    threadgroup float* partials [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], uint threads [[threads_per_threadgroup]]) {
    const size_t base = size_t(row) * dim;
    const uint first = 4 * tid;
    float values[4];
    float sum = 0;
    for (uint i = 0; i < 4; ++i) {
        values[i] = first + i < dim ? float(x[base + first + i]) : 0.0f;
        sum += values[i] * values[i];
    }
    const float inv = row_inverse_rms(sum, dim, eps, partials, group, lane, threads / 32);
    for (uint i = 0; i < 4 && first + i < dim; ++i)
        out[base + first + i] = T(values[i] * inv * float(weight[first + i]));
}

template <typename T>
[[kernel]] void week2_rms_norm(
    device const T* x [[buffer(0)]], device const T* weight [[buffer(1)]], device T* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]], constant float& eps [[buffer(4)]],
    threadgroup float* partials [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const size_t base = size_t(row) * dim;
    constexpr uint threads = 256;
    float sum = 0;
    for (uint col = tid; col < dim; col += threads) {
        const float value = float(x[base + col]);
        sum += value * value;
    }
    const float inv = row_inverse_rms(sum, dim, eps, partials, group, lane, threads / 32);
    for (uint col = tid; col < dim; col += threads)
        out[base + col] = T(float(x[base + col]) * inv * float(weight[col]));
}

instantiate_kernel("week2_rms_norm_register_cached_bf16", week2_rms_norm_register_cached, bfloat16_t);
instantiate_kernel("week2_rms_norm_register_cached_f16", week2_rms_norm_register_cached, half);
instantiate_kernel("week2_rms_norm_register_cached_f32", week2_rms_norm_register_cached, float);
instantiate_kernel("week2_rms_norm_bf16", week2_rms_norm, bfloat16_t);
instantiate_kernel("week2_rms_norm_f16", week2_rms_norm, half);
instantiate_kernel("week2_rms_norm_f32", week2_rms_norm, float);

template <typename T>
[[kernel]] void week2_rope(
    device const T* x [[buffer(0)]], device const int* offsets [[buffer(1)]], device T* out [[buffer(2)]],
    constant uint& length [[buffer(3)]], constant uint& heads [[buffer(4)]], constant uint& pairs [[buffer(5)]], // 进来的格式可以看成这个 (1,128,16,128) (B,L,H,D)
    constant float& exponent_step [[buffer(6)]], constant uint& traditional [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]) {
    const uint pair = gid.x, first_head = 4 * gid.y, token = gid.z;
    const uint batch = token / length, pos = token % length;
    const float angle = (float(offsets[batch]) + float(pos)) * fast::exp2(float(pair) * exponent_step);
    const float c = fast::cos(angle), s = fast::sin(angle);

    // Qwen3 pairs the two halves of a head; traditional RoPE pairs neighbors.
    const uint real = traditional ? 2 * pair : pair;
    const uint imag = real + (traditional ? 1 : pairs);
    for (uint h = first_head; h < min(first_head + 4, heads); ++h) {
        const size_t start = (size_t(token) * heads + h) * (2 * pairs); // 2*pair 相当于是dim
        const float a = float(x[start + real]), b = float(x[start + imag]);
        out[start + real] = T(a * c - b * s);
        out[start + imag] = T(b * c + a * s);
    }
}

instantiate_kernel("week2_rope_bf16", week2_rope, bfloat16_t);
instantiate_kernel("week2_rope_f16", week2_rope, half);
instantiate_kernel("week2_rope_f32", week2_rope, float);

template <typename T>
[[kernel]] void week2_swiglu(
    device const T* gate [[buffer(0)]], device const T* up [[buffer(1)]],
    device T* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float g = float(gate[i]);
    const float silu = g / (1.0f + fast::exp(-g));
    out[i] = T(silu * float(up[i]));
}

instantiate_kernel("week2_swiglu_bf16", week2_swiglu, bfloat16_t);
instantiate_kernel("week2_swiglu_f16", week2_swiglu, half);
instantiate_kernel("week2_swiglu_f32", week2_swiglu, float);

namespace prefill {
using BF8 = simdgroup_matrix<bfloat, 8, 8>;
constexpr constant uint D = 128, BQ = 32, BK = 16;
constexpr constant uint QV_STRIDE = D + 2, KT_STRIDE = BK + 2;

// Each thread copies one feature column. K is staged transposed for Q @ K^T.
template <uint Rows, bool Transpose = false>
inline void load_tile(threadgroup bfloat* dst, device const bfloat* src, uint live, uint tid) {
    for (uint row = 0; row < Rows; ++row) {
        uint index = Transpose ? tid * KT_STRIDE + row : row * QV_STRIDE + tid;
        dst[index] = row < live ? src[row * D + tid] : bfloat(0);
    }
}

// As in Day 4, lane bits 0 and 3 select the four pairs of columns in a row.
inline float row_max(float x) {
    x = max(x, simd_shuffle_xor(x, 1));
    return max(x, simd_shuffle_xor(x, 8));
}

inline float row_sum(float x) {
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 8);
}
}  // namespace prefill

[[kernel]] void week2_dense_prefill_mma_bf16_d128(
    device const bfloat* q [[buffer(0)]], device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]], device const float* mask [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& length [[buffer(5)]], constant uint& context [[buffer(6)]],
    constant float& scale [[buffer(7)]], constant uint& causal [[buffer(8)]],
    constant uint& masked [[buffer(9)]], constant uint& heads [[buffer(10)]],
    constant uint& kv_heads [[buffer(11)]], uint2 block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    using namespace prefill;
    const uint q0 = block.x * BQ;
    const uint kv_head = block.y / (heads / kv_heads);  // batch stays folded into the head index
    const size_t q_base = (size_t(block.y) * length + q0) * D;
    const size_t kv_base = size_t(kv_head) * context * D;
    const uint row = group * 8 + ((lane >> 1) & 3) + ((lane >> 2) & 4);
    const uint col = (lane & 1) * 2 + ((lane >> 1) & 4);
    const uint query_pos = q0 + row;

    threadgroup bfloat q_tile[BQ * QV_STRIDE];
    threadgroup bfloat kv_tile[D * KT_STRIDE];  // K^T [128,18] or V [16,130]
    load_tile<BQ>(q_tile, q + q_base, min(BQ, length - q0), tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -INFINITY, l = 0.0f;
    simdgroup_float8x8 accum[D / 8];
    for (uint j = 0; j < D / 8; ++j)
        accum[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Skip tiles that lie entirely in the future of this query block.
    const int past = int(context) - int(length);
    const uint end = causal ? uint(max(0, past + int(min(q0 + BQ, length)))) : context;
    for (uint start = 0; start < end; start += BK) {
        const size_t offset = kv_base + size_t(start) * D;
        const uint live = min(BK, context - start);
        load_tile<BK, true>(kv_tile, k + offset, live, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each SIMD group produces 8 x 16 scores as two adjacent fragments.
        simdgroup_float8x8 scores[2];
        for (uint j = 0; j < 2; ++j)
            scores[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dim = 0; dim < D; dim += 8) {
            BF8 left;
            simdgroup_load(left, q_tile + group * 8 * QV_STRIDE + dim, QV_STRIDE);
            for (uint j = 0; j < 2; ++j) {
                BF8 right;
                simdgroup_load(right, kv_tile + dim * KT_STRIDE + j * 8, KT_STRIDE);
                simdgroup_multiply_accumulate(scores[j], left, right, scores[j]);
            }
        }

        float local_max = -INFINITY;
        for (uint j = 0; j < 2; ++j) {
            for (uint i = 0; i < 2; ++i) {
                const uint key_pos = start + j * 8 + col + i;
                const bool valid = query_pos < length && key_pos < context &&
                    (!causal || int(key_pos) <= past + int(query_pos));
                float score = valid ? scores[j].thread_elements()[i] * scale : -INFINITY;
                if (masked && valid)
                    score += mask[(size_t(block.y) * length + query_pos) * context + key_pos];
                scores[j].thread_elements()[i] = score;
                local_max = max(local_max, score);
            }
        }

        // Rebase both numerator and denominator to the same running maximum.
        const float next_m = max(m, row_max(local_max));
        const float alpha = m == -INFINITY ? 0.0f : fast::exp(m - next_m);
        BF8 weights[2];
        float local_sum = 0.0f;
        for (uint j = 0; j < 2; ++j) {
            for (uint i = 0; i < 2; ++i) {
                const float score = scores[j].thread_elements()[i];
                const float p = score == -INFINITY ? 0.0f : fast::exp(score - next_m);
                local_sum += p;
                weights[j].thread_elements()[i] = bfloat(p);
            }
        }
        l = l * alpha + row_sum(local_sum);
        m = next_m;

        // All groups must finish reading K before V reuses its storage, and vice versa.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_tile<BK>(kv_tile, v + offset, live, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < D / 8; ++j) {
            for (uint i = 0; i < 2; ++i) accum[j].thread_elements()[i] *= alpha;
            for (uint t = 0; t < 2; ++t) {
                BF8 values;
                simdgroup_load(values, kv_tile + t * 8 * QV_STRIDE + j * 8, QV_STRIDE);
                simdgroup_multiply_accumulate(accum[j], weights[t], values, accum[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (query_pos >= length) return;
    for (uint j = 0; j < D / 8; ++j)
        for (uint i = 0; i < 2; ++i)
            out[q_base + row * D + j * 8 + col + i] =
                l > 0.0f ? bfloat(accum[j].thread_elements()[i] / l) : bfloat(0);
}
