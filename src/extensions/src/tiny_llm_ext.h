#pragma once

#include <mlx/array.h>
#include <mlx/stream.h>
#include <vector>
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;

namespace tiny_llm_ext {

void load_library(mx::Device d, const char *path);

mx::array rms_norm(const mx::array& x, const mx::array& weight, float eps, mx::StreamOrDevice s = {});

class Week2RMSNorm : public mx::Primitive {
public:
    Week2RMSNorm(mx::Stream stream, float eps) : mx::Primitive(stream), eps_(eps) {}
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    const char* name() const override { return "Week2RMSNorm"; }

private:
    float eps_;
};

mx::array rope(const mx::array& x, const mx::array& offsets, int dims, float base,
               bool traditional, mx::StreamOrDevice s = {});

class Week2RoPE : public mx::Primitive {
public:
    Week2RoPE(mx::Stream stream, int dims, float base, bool traditional)
        : mx::Primitive(stream), dims_(dims), base_(base), traditional_(traditional) {}
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    const char* name() const override { return "Week2RoPE"; }

private:
    int dims_;
    float base_;
    bool traditional_;
};

mx::array swiglu(const mx::array& gate, const mx::array& up, mx::StreamOrDevice s = {});

class Week2SwiGLU : public mx::Primitive {
public:
    explicit Week2SwiGLU(mx::Stream stream) : mx::Primitive(stream) {}
    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override;
    const char* name() const override { return "Week2SwiGLU"; }
};

mx::array quantized_matmul(
    const mx::array &scales,
    const mx::array &biases,
    int group_size,
    int bits,
    const mx::array &a,
    const mx::array &b,
    bool transpose_b=false,
    mx::StreamOrDevice s={},
    bool use_simd=true
);

class QuantizedMatmul : public mx::Primitive{ //这是一个MLX自定义的底层算子
public: 
    explicit QuantizedMatmul(mx::Stream stream, int group_size , int bits, bool transpose_b, bool use_simd):mx::Primitive(stream),group_size_(group_size),
    bits_(bits),transpose_b_(transpose_b),use_simd_(use_simd){}

    void eval_cpu(const std::vector<mx::array> & inputs,
        std::vector<mx::array>& outputs) override;
    void eval_gpu(const std::vector<mx::array> & inputs,
        std::vector<mx::array>& outputs) override;

    const char* name() const override{return "QuantizedMatmul";}

    bool is_equivalent(const mx::Primitive &other) const override;

private:
    int group_size_;
    int bits_;
    bool transpose_b_;
    bool use_simd_;
};

}  // namespace tiny_llm_ext
