import mlx.core as mx
from extensions import tiny_llm_ext

from .quantize import QuantizedWeights, dequantize_weights, quantized_linear
from .basics import linear


class Embedding:
    def __init__(self, vocab_size: int, embedding_dim: int, weight: mx.array):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.weight = weight

    def __call__(self, x: mx.array) -> mx.array:
        return self.weight[x, :]

    def as_linear(self, x: mx.array) -> mx.array:
        return linear(x, self.weight)


class QuantizedEmbedding:
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        weight: QuantizedWeights,
        *,
        use_custom_kernel: bool = False,
    ):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.weight = weight
        self.use_custom_kernel = use_custom_kernel

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_custom_kernel:
            return tiny_llm_ext.quantized_embedding(
                mx.contiguous(x),
                mx.contiguous(self.weight.scales),
                mx.contiguous(self.weight.biases),
                mx.contiguous(self.weight.weight),
                self.weight.group_size,
                self.weight.bits,
            )
        return dequantize_weights(
            self.weight.weight[x, :],
            self.weight.scales[x, :],
            self.weight.biases[x, :],
            self.weight.group_size,
            self.weight.bits,
        )

    def as_linear(self, x: mx.array) -> mx.array:
        return quantized_linear(x, self.weight)
