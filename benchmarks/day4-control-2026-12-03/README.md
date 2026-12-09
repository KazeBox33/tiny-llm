# Day 4 pre-edit control (2026-12-03)

- Learner: `KazeBox33/tiny-llm@f8d67b2` (Day 3). Harness/tests:
  `skyzh/tiny-llm@05a15d2d07d77e3e9b924fdb84e410d527c8334f`.
- GPU: Apple M5, 10 GPU cores, 24 GB; MLX 0.32.4, mlx-lm 0.32.2,
  Python 3.12.13. Qwen3-0.6B-MLX-4bit, cached snapshot
  `173234aa840d113125e9f2271100ddbaf16c9620`.
- The JSON source commit is the **harness**. Its dirty flag reflects replacing
  the starter with the learner's sources in an isolated checkout. The learner
  repository and its local, uncommitted Metal comment were not edited.
- To recreate that checkout: start from the harness revision, replace its
  `src/tiny_llm` and `src/extensions` directories with those from the learner
  commit, apply `measurement-compat.patch`, and build both extensions. The
  patch adapts the MLX encoder accessor, adds last-row slicing *before* final
  norm and head, cache release, and the profile configuration interface.
  Later-checkpoint operators fail closed; no Day 4 kernel was added.

## Correctness before editing

The full upstream reference Day 4 file passed (6 tests). On the learner, the
upstream `partial_tiles` test passed (1 selected): BF16 input (10,256) and
97 weight rows. This is not evidence of tiled execution: the learner's native
dispatch selects the scalar kernel for M=10 for both settings. Both upstream
10-token model tests (seeds 0 and 4) fail as expected with
`unknown Week 2 checkpoint 'simd-matmul'`.

## Measurements

Run the two commands in the pinned Day 4 guide's “Keep the Pre-Edit Control”
section with this checkout (or invoke their underlying Python modules). Keep
their flags unchanged for the post-edit comparison and use new output paths.
This run invoked the modules directly. The benchmark alternated learner, MLX,
MLX, learner in fresh processes. The profiler ran afterwards.

| Baseline | Prefill tok/s | Decode tok/s | Peak MLX allocation (MiB) |
| --- | ---: | ---: | ---: |
| Learner quantized-matvec | 932.91 | 144.12 | 958.12 |
| MLX | 4368.58 | 259.86 | 586.84 |

128 prompt tokens, 129 output tokens, last logits, 2 warmups, 2 repeats,
seed 0, offline. Per-run values and memory metric definition are in
`week2-day4-control.json`.

The 128-token prefill replay used 4 warmups and 12 iterations. Median group
times: projections 121.53 ms (91.26%), normalization/position/activation
8.08 ms (6.07%), attention 3.53 ms (2.65%), cache update 0.021 ms (0.016%).
These shares describe replay, not a hardware timeline of the real request.
Request bound was 128, logical cache length went from 0 to 128; actual cache
capacity was null because this checkpoint does not enable bounded allocation
by default. See `week2-day4-control-attribution.json`.
