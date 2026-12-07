# Week 2 Day 4 Task 1: load and multiply a W4 tile

This adds the BF16 kernel, not the model checkpoint or its dispatcher.
The existing Day 3 decode path and pre-edit baseline are unchanged.

- One 128-thread group owns a 32x32 output tile. Four SIMD groups each own
  a 16x16 quadrant, represented by four 8x8 FP32 accumulator fragments.
- Each step along the feature dimension stages 32 BF16 features per row.
  Each thread unpacks one word (eight W4 codes) into shared BF16 storage.
  The matching G128 scale and bias are selected by output channel and feature
  group. The right fragment is loaded transposed; no full dense W is built.
- Threads zero missing rows in the staged tiles. All threads participate in
  both barriers. The store narrows to BF16 once and bounds-checks each lane's
  two adjacent elements independently (important for the 97th output).

## Verify without the Task 2 dispatcher

Build the learner extension, then run:

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 .venv/bin/python -m pytest -q tests/test_week_2_prefill_tile.py
```

The test-only Swift launcher selects the production metallib entry
`quantized_matmul_simdgroup_w4a16_g128_bf16` by name. On the Apple M5 the
four (rows, features, output channels) shapes (10,256,97), (32,128,32),
(65,384,37), and (33,128,1) matched the independent CPU oracle with intact
output guards. For the three fixtures with exactly representable reconstructed
weights, the results also matched the Day 2 GPU implementation bit for bit.
The fourth checks BF16 rounding of reconstructed weights before the MMA.
The focused Week 1/2 regression suite passed 155 tests, including these four.
This is a correctness check; there is no end-to-end speed claim yet.
