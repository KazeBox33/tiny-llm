import mlx.core as mx

from extensions import tiny_llm_ext


class FastRMSNorm:
    def __init__(self, dim: int, weight: mx.array, eps: float = 1e-5):
        self.dim = dim
        self.weight = weight
        self.eps = eps
        self.dispatch_counts = {"register_cached": 0, "fixed_width_fallback": 0}

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim == 0 or x.shape[-1] != self.dim:
            raise ValueError(f"FastRMSNorm expects a final dimension of {self.dim}")
        out = tiny_llm_ext.rms_norm(x, self.weight.astype(x.dtype), self.eps)
        # MLX is lazy: these count requested paths, not completed GPU launches.
        path = "register_cached" if self.dim <= 4096 else "fixed_width_fallback"
        self.dispatch_counts[path] += 1
        return out
