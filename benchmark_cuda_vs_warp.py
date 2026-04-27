#!/usr/bin/env python3
"""
Minimal CUDA vs Warp benchmark.

This script runs the same SAXPY workload on GPU using:
1) Native CUDA kernel via PyCUDA
2) Warp kernel via NVIDIA Warp

It reports average/median latency and estimated memory bandwidth.
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class BenchmarkResult:
    backend: str
    mean_ms: float
    median_ms: float
    std_ms: float
    bandwidth_gbs: float
    output: np.ndarray


def benchmark_pycuda(
    x_host: np.ndarray,
    y_host: np.ndarray,
    alpha: float,
    warmup: int,
    iters: int,
) -> BenchmarkResult:
    import pycuda.autoinit  # noqa: F401
    import pycuda.driver as cuda
    from pycuda.compiler import SourceModule

    n = x_host.size
    x_host = np.ascontiguousarray(x_host, dtype=np.float32)
    y_host = np.ascontiguousarray(y_host, dtype=np.float32)
    out_host = np.empty_like(x_host)

    module = SourceModule(
        r"""
        __global__ void saxpy_kernel(
            const float* x,
            const float* y,
            float* out,
            const float alpha,
            const int n)
        {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < n) {
                out[idx] = alpha * x[idx] + y[idx];
            }
        }
        """
    )
    saxpy_kernel = module.get_function("saxpy_kernel")

    d_x = cuda.mem_alloc(x_host.nbytes)
    d_y = cuda.mem_alloc(y_host.nbytes)
    d_out = cuda.mem_alloc(out_host.nbytes)
    cuda.memcpy_htod(d_x, x_host)
    cuda.memcpy_htod(d_y, y_host)

    block_size = 256
    grid_size = (n + block_size - 1) // block_size

    for _ in range(warmup):
        saxpy_kernel(
            d_x,
            d_y,
            d_out,
            np.float32(alpha),
            np.int32(n),
            block=(block_size, 1, 1),
            grid=(grid_size, 1, 1),
        )
    cuda.Context.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        saxpy_kernel(
            d_x,
            d_y,
            d_out,
            np.float32(alpha),
            np.int32(n),
            block=(block_size, 1, 1),
            grid=(grid_size, 1, 1),
        )
        cuda.Context.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1e3)

    cuda.memcpy_dtoh(out_host, d_out)

    mean_ms = statistics.mean(times_ms)
    median_ms = statistics.median(times_ms)
    std_ms = statistics.pstdev(times_ms)
    bytes_per_iter = 3 * x_host.nbytes  # read x, read y, write out
    bandwidth_gbs = (bytes_per_iter / (mean_ms * 1e-3)) / 1e9

    return BenchmarkResult(
        backend="pycuda-native",
        mean_ms=mean_ms,
        median_ms=median_ms,
        std_ms=std_ms,
        bandwidth_gbs=bandwidth_gbs,
        output=out_host,
    )


def benchmark_warp(
    x_host: np.ndarray,
    y_host: np.ndarray,
    alpha: float,
    warmup: int,
    iters: int,
    device: str,
) -> BenchmarkResult:
    import warp as wp

    wp.init()

    n = x_host.size
    x_host = np.ascontiguousarray(x_host, dtype=np.float32)
    y_host = np.ascontiguousarray(y_host, dtype=np.float32)

    @wp.kernel
    def saxpy_kernel(
        x: wp.array(dtype=wp.float32),
        y: wp.array(dtype=wp.float32),
        out: wp.array(dtype=wp.float32),
        alpha: float,
    ):
        tid = wp.tid()
        out[tid] = alpha * x[tid] + y[tid]

    x_wp = wp.array(x_host, dtype=wp.float32, device=device)
    y_wp = wp.array(y_host, dtype=wp.float32, device=device)
    out_wp = wp.empty(n, dtype=wp.float32, device=device)

    for _ in range(warmup):
        wp.launch(
            kernel=saxpy_kernel,
            dim=n,
            inputs=[x_wp, y_wp, out_wp, float(alpha)],
            device=device,
        )
    wp.synchronize_device(device)

    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        wp.launch(
            kernel=saxpy_kernel,
            dim=n,
            inputs=[x_wp, y_wp, out_wp, float(alpha)],
            device=device,
        )
        wp.synchronize_device(device)
        times_ms.append((time.perf_counter() - t0) * 1e3)

    out_host = out_wp.numpy()

    mean_ms = statistics.mean(times_ms)
    median_ms = statistics.median(times_ms)
    std_ms = statistics.pstdev(times_ms)
    bytes_per_iter = 3 * x_host.nbytes  # read x, read y, write out
    bandwidth_gbs = (bytes_per_iter / (mean_ms * 1e-3)) / 1e9

    return BenchmarkResult(
        backend=f"warp-{device}",
        mean_ms=mean_ms,
        median_ms=median_ms,
        std_ms=std_ms,
        bandwidth_gbs=bandwidth_gbs,
        output=out_host,
    )


def print_result(result: BenchmarkResult) -> None:
    print(
        f"[{result.backend}] mean={result.mean_ms:.4f} ms "
        f"median={result.median_ms:.4f} ms std={result.std_ms:.4f} ms "
        f"bw={result.bandwidth_gbs:.2f} GB/s"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare native CUDA (PyCUDA) and Warp on a SAXPY workload."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=1 << 24,
        help="Vector size (default: 2^24)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=100,
        help="Timed iterations (default: 100)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Warmup iterations (default: 20)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=2.0,
        help="SAXPY alpha (default: 2.0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Warp device string (default: cuda:0)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(42)
    x = rng.random(args.n, dtype=np.float32)
    y = rng.random(args.n, dtype=np.float32)
    ref = args.alpha * x + y

    pycuda_result = None
    warp_result = None

    try:
        pycuda_result = benchmark_pycuda(
            x_host=x,
            y_host=y,
            alpha=args.alpha,
            warmup=args.warmup,
            iters=args.iters,
        )
        print_result(pycuda_result)
        print(
            f"[pycuda-native] correctness: "
            f"{np.allclose(pycuda_result.output, ref, rtol=1e-5, atol=1e-6)}"
        )
    except Exception as exc:  # pragma: no cover - runtime environment dependent
        print(f"[pycuda-native] skipped: {exc}")

    try:
        warp_result = benchmark_warp(
            x_host=x,
            y_host=y,
            alpha=args.alpha,
            warmup=args.warmup,
            iters=args.iters,
            device=args.device,
        )
        print_result(warp_result)
        print(
            f"[warp-{args.device}] correctness: "
            f"{np.allclose(warp_result.output, ref, rtol=1e-5, atol=1e-6)}"
        )
    except Exception as exc:  # pragma: no cover - runtime environment dependent
        print(f"[warp-{args.device}] skipped: {exc}")

    if pycuda_result and warp_result:
        speedup = warp_result.mean_ms / pycuda_result.mean_ms
        print(
            "Relative latency (warp/native): "
            f"{speedup:.3f}x ({(speedup - 1.0) * 100.0:+.2f}% vs native)"
        )
        print(
            "Note: this compares Python-level wrappers. "
            "Hand-optimized C++ CUDA can further reduce overhead."
        )


if __name__ == "__main__":
    main()
