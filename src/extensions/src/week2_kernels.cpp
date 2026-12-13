#include "tiny_llm_ext.h"
#include "mlx/utils.h"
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

}  // namespace tiny_llm_ext
