# Week 2 Day 3 Task 2: route small row counts

The linear layer counts activation rows as the product of all dimensions
except the feature dimension. This counts token positions in this forward
pass, not the length already stored in the KV cache.

| Activation | Rows | BF16 schedule (matvec enabled) |
| --- | ---: | --- |
| `[2560]` or `[1, 1, 2560]` | 1 | x4 matvec |
| `[2, 4, 2560]` | 8 | x4 matvec |
| `[3, 3, 2560]` | 9 | Day 2 matmul |

Calling `quantized_matvec_custom` directly with nine rows is an error.
Calling `quantized_linear` on the same input is supported. A layer created
with `use_simdgroup_matvec=False` uses Day 2 even for a single row. The
vanilla wrapper explicitly disables SIMD matvec: the generic wrapper in this
fork enables it by default. Both paths reuse the packed weights, restore the
leading dimensions, and add the optional linear-layer bias once.

## Verification

- Run `.venv/bin/python -m pytest -q tests/test_week_2_matvec_routing.py`.
  The tests check the selected native flag as well as output shape, dtype,
  bias, numerical agreement with MLX, and rejection before native dispatch.
- Upstream book revision `05a15d2`: the three Day 3 Task 2 test bodies ran
  against the learner implementation on GPU for seeds 0 through 4. They cover
  1 row, 8 rows, and the Qwen3-4B 2560-to-1024 projection.
- This task tests dispatch and correctness. It does not establish a speedup
  or an optimal crossover at eight rows.
