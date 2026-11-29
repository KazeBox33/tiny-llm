# Week 2 Day 3 Task 1: BF16 x4 decode matvec

对应[教材 Task 1](https://github.com/skyzh/tiny-llm/blob/05a15d2d07d77e3e9b924fdb84e410d527c8334f/book/src/week2-03-decode-matvec.md#task-1-write-the-decode-matvec)。起点是学习分支的 x2 提交 `9cf770b`，这里只实现 Task 1，不新增 Task 2 的 Python 专用入口或 Task 3 的模型 checkpoint。

## 读代码

1. [Metal 内核](../src/extensions/src/quantized_matmul.metal)：找 `quantized_matvec_x4_fast_w4a16_g128`。BF16 输入是 `[M,N]`，物理权重是 `uint32[K,N/8]`，输出是 `[M,K]`。一个 SIMD group 的 32 个 lane 合算四列，两个 SIMD group 共算八列。
2. 一个 lane 每轮读连续两个权重字（相应的输入是 16 个激活）。它用原始激活求 `x_sum`；另存预缩放激活，用掩码求每列的 `qdot`。当前 16 项属于同一量化组，所以该列的贡献是 `scale*qdot + bias*x_sum`。四列共用激活，各自从不同的权重行取数。没有创建展开后的权重矩阵。
3. [C++ 分派](../src/extensions/src/quantized_matmul.cpp)：开启 SIMD 且 `1 <= M <= 8` 时 BF16 使用 x4，FP16 保持原 x2。BF16 的网格是 `(ceil(K/8), M, 1)`，每块 64 个线程。大于八行或关闭 SIMD 使用原朴素内核；原 CPU 实现未改。
4. [Python 开关](../src/tiny_llm/quantize.py)：教材拼写 `use_simdgroup` 与本分支原有的 `use_simd` 表示同一件事。两者都省略时保持原先默认开启。比较 BF16 新旧结果使用 `quantized_matmul_vanilla`。

**手算一个尾块：** 设 `M=1,N=640,K=5`。第一组算列 0–3，第二组只算列 4，不读列 5–7 的权重和量化参数。lane 0 在第一轮读字 0、1，在第二轮读字 64、65。没有下一对字的 lane 仍参加最后的归约。

## 验收

从学习仓库根目录运行：

```sh
PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv" CMAKE_ARGS="-U*Python* -DPython_EXECUTABLE=$PWD/.venv/bin/python" pdm run --skip pre_run build-ext
.venv/bin/python -m pytest -q -W error::RuntimeWarning tests/test_week_2_matvec_x4.py tests/test_week_2_simd_matvec.py
```

新加的 6 个用例用 NumPy 独立构建输入和权重，逐元素核对 BF16 输出，覆盖部分 lane 无数据、部分输出列无效、第二轮输入跨度、八行边界、九行回退和实际投影形状。原 SIMD 测试 14 项一起跑共 20 项；连同已有的模型、缓存和量化等聚焦回归共 139 项通过。全程不需要下载模型或启动 CUDA 服务器。

本分支的旧版测试目录不含新版 Day 3 文件。另从上述教材提交独立运行了原始 `test_task_1_matvec_kernel_matches_vanilla_gpu` 及其 `assert_allclose`，连接本分支 learner 实现，随机种子 0–4 全部通过。这不是 Day 3 整章测试。

数值对齐不能证明启动了哪个内核。另用 MLX 的 Metal capture 验证了 BF16 实际选择：

| 输入行数 | SIMD 开关 | 捕获的内核 |
|---:|---|---|
| 1、8 | 开启 | `quantized_matvec_x4_fast_w4a16_g128_bf16` |
| 9 | 开启 | `quantized_matmul_w4a16_g128_bf16` |
| 1 | 关闭 | `quantized_matmul_w4a16_g128_bf16` |

这里确认的是结果与分派，不是整模性能提升。

## 2026-11-29：同机速度对照

Apple M5（24 GiB），macOS 26.5.2，MLX 0.29.1。使用真实 Qwen3 MLX-4bit 权重；三条路径都是 BF16 激活、4-bit 权重、G128。x2 来自本任务之前独立编译的学习代码，x4 与 vanilla 使用本任务版本。不是拿 FP16 x2 和 BF16 x4 比。

| 模型 | vanilla 解码 tok/s | x2 解码 tok/s | x4 解码 tok/s | x4 / vanilla | x4 相对 x2 |
|---|---:|---:|---:|---:|---:|
| [0.6B 原始记录](../benchmarks/task1_w4_x4_qwen3_0_6b_m5.json) | 93.79 | 140.87 | 141.04 | 1.50x | +0.12% |
| [4B 原始记录](../benchmarks/task1_w4_x4_qwen3_4b_m5.json) | 28.76 | 45.84 | 45.59 | 1.59x | -0.55% |

这是**整模型、单请求、已有 KV cache 的固定 token 回放**。先用 32 个 token 做 prefill，再逐个输入相同的 16 个 token；每步用 `mx.eval` 等待 logits 完成。加载模型、分词、采样和第一次预热不计入 decode。每次换版本都独立启动进程，串行运行 x2 → x4 → vanilla → vanilla → x4 → x2；每个进程预热 2 次、测量 3 次，报告 6 个样本的中位单步延迟的倒数。验证三个版本使用的 token 序列完全相同；两个模型各自最后一步的 top-1 也在三个版本间一致。这不是服务端并发吞吐或长上下文测试。

**结论：** 两个协作版本都明显快于一线程一输出的朴素版，但没有观察到 x4 对 x2 的稳定整模收益。4B 的 decode 单步从 vanilla 的 34.77 ms 降到 x4 的 21.94 ms，而 x2 是 21.82 ms。单测第一层的 4B q_proj 时，x2 → x4 为 487 → 445 µs；down_proj 为 297 → 302 µs，lm_head 为 1785 → 1781 µs。算子数据是反复使用相同权重、同步到主机的调用延迟（每条路径 50 次），**不是纯 GPU 内核时间**，不能据此断言整模瓶颈。32 行 prefill 不触发 x4，4B 三种测量均约 361–362 ms。

复现：在当前学习仓库根目录，先编译本任务扩展（见上方验收命令）。然后在临时目录构建 x2。若在个人仓库复现，下面的 x2 提交换成 `23d3762`。

```sh
ROOT=$PWD
OLD="$(mktemp -d)/x2"
git worktree add --detach "$OLD" 9cf770b
(cd "$OLD/src/extensions" && VIRTUAL_ENV="$ROOT/.venv" PATH="$ROOT/.venv/bin:$PATH" CMAKE_ARGS="-DPython_EXECUTABLE=$ROOT/.venv/bin/python" "$ROOT/.venv/bin/python" build.py)
SNAP="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B-MLX-4bit/snapshots/52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495"
.venv/bin/python scripts/bench_decode_matvec.py --x2 "$OLD" --x4 "$ROOT" --model "$SNAP" --out /tmp/task1-4b.json
```
