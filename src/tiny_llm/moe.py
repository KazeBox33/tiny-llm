import mlx.core as mx

from .basics import silu
from .quantize import QuantizedWeights, quantized_linear


def grouped_expert_linear(
    x: mx.array,
    w_experts: QuantizedWeights,
    expert_ids: mx.array,
    *,
    sorted_indices: bool = False,
) -> mx.array:
    """Apply one packed expert matrix per input row, preserving row order."""
    if expert_ids.shape != x.shape[:-1]:
        raise ValueError("expected one expert id per input row")
    # Each row is a 1 x D matrix; only the right operand varies by expert.
    return mx.gather_qmm(
        x[..., None, :],
        w_experts.weight,
        w_experts.scales,
        w_experts.biases,
        rhs_indices=expert_ids,
        transpose=True,
        group_size=w_experts.group_size,
        bits=w_experts.bits,
        sorted_indices=sorted_indices,
    ).squeeze(-2)


def route_topk(
    x: mx.array,
    w_router: QuantizedWeights,
    top_k: int,
    norm_topk_prob: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    if not 1 <= top_k <= w_router.weight.shape[0]:
        raise ValueError("top_k must be between 1 and the number of experts")
    router_logits = quantized_linear(x, w_router)
    router_probs = mx.softmax(router_logits, axis=-1, precise=True)
    expert_ids = mx.argpartition(-router_probs, kth=top_k - 1, axis=-1)[..., :top_k]
    expert_scores = mx.take_along_axis(router_probs, expert_ids, axis=-1)
    if norm_topk_prob:
        expert_scores = expert_scores / mx.sum(expert_scores, axis=-1, keepdims=True)
    return router_probs, expert_ids, expert_scores


class Moe:
    def __init__(
        self,
        w_router: QuantizedWeights,
        w_gate: QuantizedWeights,
        w_up: QuantizedWeights,
        w_down: QuantizedWeights,
        num_experts_per_tok: int,
        norm_topk_prob: bool = False,
    ):
        self.w_router = w_router
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down
        self.num_experts_per_tok = num_experts_per_tok
        self.norm_topk_prob = norm_topk_prob

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, hidden_size = x.shape
        _, expert_ids, expert_scores = route_topk(
            x,
            self.w_router,
            top_k=self.num_experts_per_tok,
            norm_topk_prob=self.norm_topk_prob,
        )
        # Job t * k + r is the r-th selected expert of token t. Group once
        # for all three projections, without first copying each token k times.
        k = self.num_experts_per_tok
        ids = expert_ids.reshape(-1)
        tokens = x.reshape(-1, hidden_size)
        if batch * length == 1:
            # One token never picks the same expert twice.
            order = None
            inputs = mx.broadcast_to(tokens, (k, hidden_size))
        else:
            order = mx.argsort(ids)
            ids = ids[order]
            inputs = tokens[order // k]

        def project(rows: mx.array, weights: QuantizedWeights) -> mx.array:
            return grouped_expert_linear(
                rows, weights, ids, sorted_indices=order is not None
            )

        gate = project(inputs, self.w_gate)
        up = project(inputs, self.w_up)
        outputs = project(silu(gate) * up, self.w_down)
        if order is not None:
            outputs = outputs[mx.argsort(order)]
        outputs = outputs.reshape(batch, length, k, hidden_size)
        return mx.sum(outputs * expert_scores[..., None], axis=-2)
