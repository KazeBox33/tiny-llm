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
