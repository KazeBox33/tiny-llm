# Week 2 Day 3 Task 3: use the matvec in Qwen3

See [the pinned guide](https://github.com/skyzh/tiny-llm/blob/05a15d2d07d77e3e9b924fdb84e410d527c8334f/book/src/week2-03-decode-matvec.md#task-3-use-it-in-the-model).
Here a checkpoint is a choice of inference implementation, not another set of model weights.

| Input to a projection | `packed-weights` | `quantized-matvec` |
| --- | --- | --- |
| 9-token prefill (one request) | Day 2 scalar | Day 2 scalar |
| Decode one new token using that cache | Day 2 scalar | Day 3 BF16 x4 |
| Short prefill of 1 to 8 tokens | Day 2 scalar | Day 3 BF16 x4 |

During initialization the model attaches the checkpoint's matvec flag to every
packed linear weight: Q/K/V/O, gate/up/down, and the vocabulary projection
(tied or separate). No second weight buffer is needed. Embedding lookup still
reads only selected rows; using the same embedding as an output projection
goes through linear dispatch. The existing default small-row behavior is
preserved by defaulting the model to `quantized-matvec`. The optional
`use_mlx_quantized_linear=True` is a numerical control: it changes only the
projection backend to MLX's packed operation.

## Run and verify

From the repository root, with the local 0.6B snapshot and Metal extension:

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python main.py --solution tiny_llm --loader week2 --week2-checkpoint quantized-matvec --model qwen3-0.6b --max-tokens 16
.venv/bin/python -m pytest -q tests/test_week_2_model.py -k checkpoint
```

- Real 0.6B generation ran through the CLI. The local integration tests count
  every native projection call in a two-layer model (15 per forward), verify
  both directions of dispatch, compare logits, and cover tied and untied heads.
  The focused Week 1/2 regression suite passed 151 tests.
- The current book uses MLX 0.32.4. Ran its complete, unchanged Day 3 test file
  against the learner model in an isolated environment: 9 passed. The temporary
  build used the newer MLX Metal command-encoder accessor in two C++ files;
  the matvec arithmetic was unchanged. No project dependency was upgraded.
- On the fork's MLX 0.29.1, for upstream seed 2, 1 of 128 decode logits exceeds
  the course tolerance against MLX's packed implementation (-5.34375 vs
  -4.125). On that same fixture the learner x4, scalar, and independently
  unpacked FP32-matmul control produce identical BF16 prefill and decode logits.
  Neither tolerances nor model math were changed to hide the discrepancy.

## Matched end-to-end replay

Apple M5, MLX 0.29.1, Qwen3-0.6B-MLX-4bit snapshot
`173234aa840d113125e9f2271100ddbaf16c9620`. The existing local benchmark
uses full prefill logits, not the newer guide's last-logit mode. Both variants
used the same 128-token prompt, 128 teacher-forced single-token steps, bounded
cache, seed 336, 2 warmups and 2 measured requests. Median decode rate is the
reciprocal of median per-step latency. Generation, sampling, and tokenization
are not being timed here; the timed calls are model forwards with `mx.eval`.

| Checkpoint | Prefill ms (two runs) | Decode ms/token (two runs) | Decode tok/s |
| --- | --- | --- | ---: |
| packed-weights | 179.73, 184.79 | 11.232, 11.212 | 89.1 |
| quantized-matvec | 184.31, 185.27 | 7.131, 7.117 | 140.4 |

Decode throughput was 1.58x on this workload; final top-1 token was 15956 in
both runs. No prefill improvement is expected from this change at 128 rows.
These are not full category profiles or concurrent serving measurements.

```sh
SNAP="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-MLX-4bit/snapshots/173234aa840d113125e9f2271100ddbaf16c9620"
for mode in vanilla x4; do
  HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python scripts/bench_decode_matvec.py \
    --worker "$mode" --x2 . --x4 . --model "$SNAP" --prompt 128 --decode 128 \
    --warmup 2 --repeats 2 --op-iters 12 --out "/tmp/task3-$mode.json"
done
```
