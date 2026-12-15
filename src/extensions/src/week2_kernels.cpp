#include "tiny_llm_ext.h"
#include "mlx/utils.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#endif

namespace tiny_llm_ext {

mx::array rms_norm(const mx::array& x, const mx::array& weight, float eps, mx::StreamOrDevice s) {
    if (x.ndim() == 0 || x.shape().back() == 0 || weight.ndim() != 1 ||
        weight.shape()[0] != x.shape().back()) {
        throw std::invalid_argument("rms_norm: expected x=[..., D] and weight=[D] with D > 0");
    }
    if (weight.dtype() != x.dtype() ||
        (x.dtype() != mx::bfloat16 && x.dtype() != mx::float16 && x.dtype() != mx::float32)) {
        throw std::invalid_argument("rms_norm: x and weight must have the same BF16, FP16 or FP32 dtype");
    }
    auto stream = mx::to_stream(s);
    return mx::array(x.shape(), x.dtype(), std::make_shared<Week2RMSNorm>(stream, eps),
                     {mx::contiguous(x, false, stream), mx::contiguous(weight, false, stream)});
}

void Week2RMSNorm::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
    throw std::runtime_error("rms_norm: this extension is GPU-only");
}

void Week2RMSNorm::eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
#ifdef _METAL_
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (!out.size()) return;

    const unsigned dim = out.shape().back();
    const bool cached = dim <= 4096;
    const unsigned simd_width = 32;
    const unsigned needed_threads = (dim + 3) / 4;
    const unsigned groups = cached ? (needed_threads + simd_width - 1) / simd_width : 8; // 不cache就用 固定用 256 个线程处理一行
    const unsigned threads = groups * simd_width;
    const char* dtype = out.dtype() == mx::bfloat16 ? "bf16" : out.dtype() == mx::float16 ? "f16" : "f32";
    std::string name = cached ? "week2_rms_norm_register_cached_" : "week2_rms_norm_";
    auto& device = mx::metal::device(stream().device);
    auto kernel = device.get_kernel(name + dtype, device.get_library("tiny_llm_ext"));
    if (kernel->threadExecutionWidth() != simd_width || threads > kernel->maxTotalThreadsPerThreadgroup()) {
        throw std::runtime_error("rms_norm: unsupported Metal threadgroup size");
    }
    auto& encoder = device.get_command_encoder(stream().index);
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(inputs[0], 0);
    encoder.set_input_array(inputs[1], 1);
    encoder.set_output_array(out, 2);
    encoder.set_bytes(dim, 3);
    encoder.set_bytes(eps_, 4);
    // One sum per SIMD group; Metal requires 16-byte aligned allocation sizes.
    const size_t bytes = groups * sizeof(float);
    encoder.set_threadgroup_memory_length((bytes + 15) / 16 * 16, 0); // 16字节对齐
    encoder.dispatch_threadgroups(MTL::Size(out.size() / dim, 1, 1), MTL::Size(threads, 1, 1));
#else
    throw std::runtime_error("rms_norm: Metal backend required");
#endif
}

mx::array rope(const mx::array& x, const mx::array& offsets, int dims, float base,
               bool traditional, mx::StreamOrDevice s) {
    if (x.ndim() != 4 || dims <= 0 || dims % 2 != 0 || x.shape()[3] != dims) {
        throw std::invalid_argument("rope: expected [B, L, H, D] with positive even D equal to dims");
    }
    if (x.dtype() != mx::bfloat16 && x.dtype() != mx::float16 && x.dtype() != mx::float32) {
        throw std::invalid_argument("rope: expected BF16, FP16 or FP32 input");
    }
    if (offsets.ndim() != 1 || offsets.shape()[0] != x.shape()[0] || offsets.dtype() != mx::int32) {
        throw std::invalid_argument("rope: expected one int32 offset per batch row");
    }
    if (!std::isfinite(base) || base <= 0) {
        throw std::invalid_argument("rope: base must be finite and positive");
    }
    auto stream = mx::to_stream(s);
    return mx::array(x.shape(), x.dtype(), std::make_shared<Week2RoPE>(stream, dims, base, traditional),
                     {mx::contiguous(x, false, stream), mx::contiguous(offsets, false, stream)});
}

void Week2RoPE::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
    throw std::runtime_error("rope: this extension is GPU-only");
}

void Week2RoPE::eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
#ifdef _METAL_
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (!out.size()) return;

    const unsigned length = out.shape()[1], heads = out.shape()[2], pairs = dims_ / 2;
    const float exponent_step = -std::log2(base_) / pairs;
    const unsigned traditional = traditional_;
    const char* dtype = out.dtype() == mx::bfloat16 ? "bf16" : out.dtype() == mx::float16 ? "f16" : "f32";
    auto& device = mx::metal::device(stream().device);
    auto kernel = device.get_kernel(std::string("week2_rope_") + dtype, device.get_library("tiny_llm_ext"));
    auto& encoder = device.get_command_encoder(stream().index);
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(inputs[0], 0);
    encoder.set_input_array(inputs[1], 1);
    encoder.set_output_array(out, 2);
    encoder.set_bytes(length, 3);
    encoder.set_bytes(heads, 4);
    encoder.set_bytes(pairs, 5);
    encoder.set_bytes(exponent_step, 6);
    encoder.set_bytes(traditional, 7);

    // Grid axes: feature pair, block of four heads, flattened batch/token.
    const unsigned blocks = (heads + 3) / 4;
    const unsigned width = std::min(pairs, 128u);
    encoder.dispatch_threads(MTL::Size(pairs, blocks, size_t(out.shape()[0]) * length),
                             MTL::Size(width, std::min(blocks, 128u / width), 1));
#else
    throw std::runtime_error("rope: Metal backend required");
#endif
}

mx::array swiglu(const mx::array& gate, const mx::array& up, mx::StreamOrDevice s) {
    if (gate.shape() != up.shape()) {
        throw std::invalid_argument("swiglu: gate and up must have the same shape");
    }
    if (gate.dtype() != up.dtype() ||
        (gate.dtype() != mx::bfloat16 && gate.dtype() != mx::float16 && gate.dtype() != mx::float32)) {
        throw std::invalid_argument("swiglu: gate and up must have the same BF16, FP16 or FP32 dtype");
    }
    auto stream = mx::to_stream(s);
    return mx::array(gate.shape(), gate.dtype(), std::make_shared<Week2SwiGLU>(stream),
                     {mx::contiguous(gate, false, stream), mx::contiguous(up, false, stream)});
}

void Week2SwiGLU::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
    throw std::runtime_error("swiglu: this extension is GPU-only");
}

void Week2SwiGLU::eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
#ifdef _METAL_
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (!out.size()) return;

    const char* dtype = out.dtype() == mx::bfloat16 ? "bf16" : out.dtype() == mx::float16 ? "f16" : "f32";
    auto& device = mx::metal::device(stream().device);
    auto kernel = device.get_kernel(std::string("week2_swiglu_") + dtype, device.get_library("tiny_llm_ext"));
    auto& encoder = device.get_command_encoder(stream().index);
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(inputs[0], 0);
    encoder.set_input_array(inputs[1], 1);
    encoder.set_output_array(out, 2);
    // Only matching feature indices interact, so a flat grid covers every shape.
    const size_t threads = std::min<size_t>(out.size(), 256);
    encoder.dispatch_threads(MTL::Size(out.size(), 1, 1), MTL::Size(threads, 1, 1));
#else
    throw std::runtime_error("swiglu: Metal backend required");
#endif
}

mx::array _dense_attention_prefill_mma(
    const mx::array& q, const mx::array& k, const mx::array& v, const mx::array& mask,
    float scale, bool is_causal, bool has_mask, int num_heads, int num_kv_heads, mx::StreamOrDevice s) {
    if (q.ndim() != 3 || k.ndim() != 3 || k.shape() != v.shape() ||
        q.shape(2) != 128 || k.shape(2) != 128 || q.shape(1) < 9 || k.shape(1) < 1 ||
        q.dtype() != mx::bfloat16 || k.dtype() != mx::bfloat16 || v.dtype() != mx::bfloat16) {
        throw std::invalid_argument("tiled prefill: expected BF16 [B*H, L, 128] with L >= 9 and matching K/V");
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || num_heads % num_kv_heads ||
        q.shape(0) % num_heads || k.shape(0) != (q.shape(0) / num_heads) * num_kv_heads) {
        throw std::invalid_argument("tiled prefill: inconsistent batch or grouped-query heads");
    }
    if (mask.dtype() != mx::float32 || (has_mask && (is_causal || mask.ndim() != 3 ||
        mask.shape(0) != q.shape(0) || mask.shape(1) != q.shape(1) || mask.shape(2) != k.shape(1)))) {
        throw std::invalid_argument("tiled prefill: expected an additive FP32 [B*Hq, L, S] mask");
    }
    auto stream = mx::to_stream(s);
    auto op = std::make_shared<Week2DensePrefillMMA>(stream, scale, is_causal, has_mask, num_heads, num_kv_heads);
    return mx::array(q.shape(), q.dtype(), op, {q, k, v, mask});
}

void Week2DensePrefillMMA::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
    throw std::runtime_error("tiled prefill: this extension is GPU-only");
}

void Week2DensePrefillMMA::eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
#ifdef _METAL_
    auto& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (!out.size()) return;
    for (const auto& input : inputs) {
        if (!input.flags().row_contiguous) {
            throw std::invalid_argument("tiled prefill: native inputs must be row-contiguous");
        }
    }
    const unsigned length = out.shape(1), context = inputs[1].shape(1);
    const unsigned causal = is_causal_, masked = has_mask_;
    auto& device = mx::metal::device(stream().device);
    auto kernel = device.get_kernel("week2_dense_prefill_mma_bf16_d128", device.get_library("tiny_llm_ext"));
    if (kernel->threadExecutionWidth() != 32 || kernel->maxTotalThreadsPerThreadgroup() < 128) {
        throw std::runtime_error("tiled prefill: expected four 32-lane SIMD groups");
    }
    auto& encoder = device.get_command_encoder(stream().index);
    encoder.set_compute_pipeline_state(kernel);
    for (unsigned i = 0; i < 4; ++i) encoder.set_input_array(inputs[i], i);
    encoder.set_output_array(out, 4);
    encoder.set_bytes(length, 5);
    encoder.set_bytes(context, 6);
    encoder.set_bytes(scale_, 7);
    encoder.set_bytes(causal, 8);
    encoder.set_bytes(masked, 9);
    encoder.set_bytes(num_heads_, 10);
    encoder.set_bytes(num_kv_heads_, 11);
    // x selects 32 query positions; y selects one (batch, query head).
    encoder.dispatch_threadgroups(MTL::Size((length + 31) / 32, out.shape(0), 1), MTL::Size(128, 1, 1));
#else
    throw std::runtime_error("tiled prefill: Metal backend required");
#endif
}

}  // namespace tiny_llm_ext
