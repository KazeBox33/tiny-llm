#include "tiny_llm_ext.h"
#include "mlx/utils.h"
#include <algorithm>
#include <stdexcept>

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#endif

namespace tiny_llm_ext {

mx::array paged_cache_update(const mx::array& pages, const mx::array& values, int page_id,
                             int start, mx::StreamOrDevice s) {
    if (pages.ndim() != 4 || values.ndim() != 4 || values.shape(0) != 1 ||
        pages.shape(1) != values.shape(1) || pages.shape(3) != values.shape(3) ||
        !pages.size() || !values.size()) {
        throw std::invalid_argument(
            "paged_cache_update: expected nonempty pages [P,H,page_size,D] and values [1,H,length,D]");
    }
    if (pages.dtype() != values.dtype() || (pages.dtype() != mx::float32 && pages.dtype() != mx::bfloat16)) {
        throw std::invalid_argument("paged_cache_update: expected matching float32 or bfloat16 arrays");
    }
    if (page_id < 0 || page_id >= pages.shape(0) || start < 0 || values.shape(2) > pages.shape(2) - start) {
        throw std::invalid_argument("paged_cache_update: write must fit in one existing page");
    }
    return mx::array(pages.shape(), pages.dtype(),
                     std::make_shared<PagedCacheUpdate>(mx::to_stream(s), page_id, start), {pages, values});
}

void PagedCacheUpdate::eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) {
    throw std::runtime_error("paged_cache_update: this extension is GPU-only");
}

void PagedCacheUpdate::eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
#ifdef _METAL_
    const auto& pages = inputs[0];
    const auto& values = inputs[1];
    if (!pages.flags().row_contiguous || !values.flags().row_contiguous) {
        throw std::invalid_argument("paged_cache_update: both arrays must be row-contiguous");
    }
    // The pool owns the buffer. Earlier array handles are not snapshots of its contents.
    auto& out = outputs[0];
    out.copy_shared_buffer(pages);

    auto& device = mx::metal::device(stream().device);
    const char* name = pages.dtype() == mx::bfloat16 ? "paged_cache_update_bf16" : "paged_cache_update_f32";
    auto kernel = device.get_kernel(name, device.get_library("tiny_llm_ext"));
    auto& encoder = device.get_command_encoder(stream().index);
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(values, 0);
    encoder.set_output_array(out, 1);
    encoder.set_bytes(page_id_, 2);
    encoder.set_bytes(start_, 3);
    encoder.set_bytes(pages.shape(2), 4);

    const int dim = values.shape(3);
    encoder.dispatch_threads(MTL::Size(dim, values.shape(2), values.shape(1)),
                             MTL::Size(std::min(dim, 256), 1, 1));
#else
    throw std::runtime_error("paged_cache_update: Metal backend required");
#endif
}

}  // namespace tiny_llm_ext
