# Week 2 Day 4: SIMD Prefill on Apple M5

**结论：128-token prefill 的整模型吞吐提升到 Day 3 的 2.85 倍；单 token decode 没有可辨认的稳定提升。** 本次比较的是同一个 learner 模型的两个 checkpoint，不是拿单个 Metal kernel 和完整 MLX 模型混比。

## 整模型实测

Apple M5（10 GPU 核、24 GB），Qwen3-0.6B-MLX-4bit，同一离线快照、seed 0、输入 128、输出 129、只算最后一行 logits；每个新进程预热 2 次，交替顺序测量。MLX 0.32.4、mlx-lm 0.32.2、Python 3.12.13。

| 同场对照，两次测量的中位数 | Prefill tok/s | Decode tok/s | MLX 分配器峰值 MiB |
|---|---:|---:|---:|
| Day 3 quantized-matvec | 935.20 | 146.00 | 958.08 |
| Day 4 simd-matmul | 2666.09 | 141.25 | 958.08 |
| 完整 MLX | 4365.65 | 260.27 | 586.84 |

- 同场 Day 3 的 prefill 与[修改前的对照](../day4-control-2026-12-03/README.md)（932.91 tok/s）相差 0.25%。Day 4 的 prefill 已达到完整 MLX 的 61.1%；不要把它解读为整个请求加速 2.85 倍。
- 首轮 decode 差 -3.25%，追加六次交替测量后：prefill 936.00 → 2663.89 tok/s；decode 142.76 → 142.03 tok/s（-0.5%，单次样本范围重叠）；按完整请求耗时算的输出吞吐 124.83 → 135.88 tok/s（+8.9%）。不能从这些数据推断 decode 一定变慢或完全等速。
- 两个 learner 的峰值相同。该指标包含驻留模型，是 MLX 分配器记录的峰值，不是设备总内存或系统物理内存峰值。

## 收益来自哪里

公开算子同步回放，4 次预热、12 次测量；下表是各组的中位时间，**不是整模型运行时的 GPU 时间线**。

| 算子组 | Prefill Day 3 → Day 4，ms | Decode Day 3 → Day 4，ms |
|---|---:|---:|
| 投影 | 121.59 → 36.11 | 3.005 → 2.998 |
| Attention | 3.54 → 3.48 | 0.748 → 0.734 |
| 归一化、位置编码、激活 | 8.10 → 8.07 | 3.971 → 3.968 |
| KV cache 更新 | 0.022 → 0.021 | 0.313 → 0.307 |

Prefill 的投影时间下降 70.3%，在回放中的占比从 91.2% 降到 75.7%，仍是第一大项。这个结果符合预期：权重按块解包并跨输入行复用，而不是为每一行重复解包。实验测到了时间，但没有直接测 DRAM 流量。Decode 继续走 Day 3 的 matvec，Day 4 的 decode 回放中反而是归一化、位置编码和激活占比最高（49.6%），这给了 Day 5 的优化一个可测的起点。如果换形状后投影时间没有下降，或仅回放变快而整模型不变快，应重查调度与分块，而不是外推本次加速比。

## 验证与复现

- Learner 实现：fork 提交 `bb9dad9`。固定教材/测量工具：`skyzh/tiny-llm@05a15d2d07d77e3e9b924fdb84e410d527c8334f`。JSON 的 source 指测量工具，dirty 表示它加载了 learner 的代码，不表示测了参考实现。
- 固定教材的 Day 4 学生版 6 项全部通过；learner 的模型与 tile 测试在 Metal 验证模式下 25 项通过，包含 8/9 行分界、共享和独立输出头。额外舍入用例要求实际调度的输出与按名称启动的 tiled kernel 逐位相同、与 scalar 不同，排除了静默走 scalar 的可能。真实 0.6B checkpoint 离线生成了 16 个 token。
- Learner 分支的 Week 1/2 大范围回归：331 通过、5 跳过、11 失败。失败均是该分支**旧讲义**的 GPU Flash Attention 占位实现，不是上面固定版本的 SIMD Prefill Day 4 测试。
- 复现：在独立目录 checkout 固定教材并按其锁文件建环境，把其 `src/tiny_llm`、`src/extensions` 替换成上述 learner 提交的同名目录（不要带旧 build）。在该目录应用[兼容补丁](../day4-control-2026-12-03/measurement-compat.patch)时**只取下列路径**；不要应用旧的 quantize / qwen3 stub。运行下列命令，勿覆盖原始结果：

```bash
git apply --include='src/extensions/src/*.cpp' --include='src/tiny_llm/kv_cache.py' \
  --include='src/tiny_llm/week2_kernels.py' /path/to/measurement-compat.patch
pdm run build-ext
pdm run build-ext-ref
pdm run test --week 2 --day 4
export PYTHONPATH=src HF_HUB_OFFLINE=1
.venv/bin/python -m benches.bench_course_progression --offline --solution tiny_llm --suite week2 \
  --variant week2-quantized-matvec --variant week2-simd-matmul --variant mlx --repeats 2 \
  --model qwen3-0.6b --input-len 128 --output-len 129 --warmup 2 --prefill-logits last --json-output product.json
.venv/bin/python -m benches.profile_week2_kernels --solution tiny_llm --model qwen3-0.6b \
  --case quantized-matvec:prefill:128 --case simd-matmul:prefill:128 --warmup 4 --iterations 12 --json-output prefill.json
```

Decode 回放把两个 case 的 `prefill` 改为 `decode` 并使用新输出文件；六次复测去掉 `--variant mlx`，改用 `--repeats 6` 并使用新输出文件。

原始数据：[三方整模型对照](week2-day4-product.json)、[六次复测](week2-day4-paired-repeat.json)、[prefill 回放](week2-day4-attribution.json)、[decode 回放](week2-day4-decode-attribution.json)。
