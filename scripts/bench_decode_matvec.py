"""Paired BF16 Metal benchmark for Task 1. Build the x2 and x4 checkouts first."""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from functools import partial
from importlib.metadata import version
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def worker(args):
    import mlx.core as mx
    from mlx_lm import load
    from tiny_llm import quantize
    from tiny_llm.qwen3_week2 import Qwen3ModelWeek2
    from extensions import tiny_llm_ext

    root = args.x2 if args.worker == "x2" else args.x4
    for module in (quantize, tiny_llm_ext):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"wrong checkout loaded: {module.__file__}")
    enabled = args.worker != "vanilla"
    model_options, weight_options = {}, {}
    if "checkpoint" in signature(Qwen3ModelWeek2).parameters:
        model_options["checkpoint"] = "quantized-matvec" if enabled else "packed-weights"
        weight_options["use_simdgroup_matvec"] = enabled
    else:
        # The historical x2/x4 checkouts predate per-model checkpoints.
        quantize.quantized_matmul = partial(quantize.quantized_matmul, use_simd=enabled)
    hf, _ = load(str(args.model))
    model = Qwen3ModelWeek2(hf, **model_options)
    mx.random.seed(336)
    layers = {
        "q_proj": hf.model.layers[0].self_attn.q_proj,
        "down_proj": hf.model.layers[0].mlp.down_proj,
        "lm_head": hf.model.embed_tokens if hf.args.tie_word_embeddings else hf.lm_head,
    }
    operators = {}
    for name, layer in layers.items():
        w = quantize.QuantizedWeights.from_mlx_layer(layer, **weight_options)
        if w.scales.dtype != mx.bfloat16 or w.group_size != 128 or w.bits != 4:
            raise ValueError("expected BF16 W4/G128")
        k, words = w.weight.shape
        x = mx.random.normal((1, words * 8)).astype(mx.bfloat16)
        mx.eval(x, w.weight, w.scales, w.biases)
        times = []
        for rep in range(5 + args.op_iters):
            start = perf_counter()
            y = quantize.quantized_linear(x, w)
            mx.eval(y)
            elapsed = (perf_counter() - start) * 1e6
            if rep >= 5:
                times.append(elapsed)
        operators[name] = {"m_n_k": [1, words * 8, k], "us": times}

    # Teacher forcing keeps the amount of work identical even if BF16 ties
    # cause a different prediction. All tokens and slices exist before timing.
    tokens = mx.random.randint(256, 12000, (1, args.prompt + args.decode))
    prompt = tokens[:, : args.prompt]
    steps = [tokens[:, i : i + 1] for i in range(args.prompt, tokens.shape[1])]
    mx.eval(prompt, *steps)
    rounds = []
    for rep in range(args.warmup + args.repeats):
        cache = model.create_kv_cache(capacity=tokens.shape[1])
        start = perf_counter()
        mx.eval(model(prompt, 0, cache))
        middle = perf_counter()
        for j, token in enumerate(steps):
            logits = model(token, args.prompt + j, cache)
            mx.eval(logits)
        end = perf_counter()
        if rep >= args.warmup:
            rounds.append(
                {
                    "prefill_ms": (middle - start) * 1000,
                    "ms_per_token": (end - middle) * 1000 / len(steps),
                }
            )
    return {
        "source": subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "device": mx.metal.device_info()["device_name"],
        "mlx": version("mlx"),
        "os": platform.mac_ver()[0],
        "operators": operators,
        "rounds": rounds,
        "token_ids": tokens.tolist()[0],
        "last_argmax": logits.argmax(-1).item(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "x2", "x4", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--prompt", type=int, default=32)
    p.add_argument("--decode", type=int, default=16)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--op-iters", type=int, default=25)
    p.add_argument("--worker", choices=("x2", "x4", "vanilla"), help=argparse.SUPPRESS)
    args = p.parse_args()
    for key in ("model", "x2", "x4", "out"):
        setattr(args, key, getattr(args, key).resolve())
    if min(args.prompt, args.decode, args.warmup, args.repeats, args.op_iters) < 1:
        p.error("lengths and repeat counts must be positive")
    if args.worker:
        args.out.write_text(json.dumps(worker(args)))
        return

    order = ("x2", "x4", "vanilla", "vanilla", "x4", "x2")
    runs = {mode: [] for mode in order}
    with TemporaryDirectory() as tmp:
        for mode in order:
            root = args.x2 if mode == "x2" else args.x4
            out = Path(tmp) / "worker.json"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--worker",
                    mode,
                    "--out",
                    str(out),
                ],
                check=True,
                env={
                    **os.environ,
                    "PYTHONPATH": str(root / "src"),
                    "HF_HUB_OFFLINE": "1",
                },
            )
            run = json.loads(out.read_text())
            runs[mode].append(run)
            rate = 1000 / statistics.median(r["ms_per_token"] for r in run["rounds"])
            print(f"{mode}: {rate:.2f} tok/s", flush=True)
    if (
        len({tuple(run["token_ids"]) for blocks in runs.values() for run in blocks})
        != 1
    ):
        raise RuntimeError("different input tokens across runs")
    summary = {}
    for mode, blocks in runs.items():
        median = statistics.median
        decode = median(r["ms_per_token"] for run in blocks for r in run["rounds"])
        summary[mode] = {
            "ms_per_token": decode,
            "tok_s": 1000 / decode,
            "prefill_ms": median(
                r["prefill_ms"] for run in blocks for r in run["rounds"]
            ),
            "projection_us": {
                name: median(t for run in blocks for t in run["operators"][name]["us"])
                for name in blocks[0]["operators"]
            },
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "snapshot": args.model.name,
                "seed": 336,
                "prompt": args.prompt,
                "decode": args.decode,
                "warmup_per_block": args.warmup,
                "repeats_per_block": args.repeats,
                "operator_warmup": 5,
                "operator_repeats_per_block": args.op_iters,
                "order": order,
                "summary": summary,
                "runs": runs,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
