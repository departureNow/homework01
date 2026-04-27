# homework01

## CUDA vs Warp minimal benchmark

This repository includes a simple benchmark script to compare:

- Native CUDA kernel through **PyCUDA**
- **NVIDIA Warp** kernel

for the same SAXPY workload:

`out[i] = alpha * x[i] + y[i]`

### File

- `benchmark_cuda_vs_warp.py`

### Install

Use a Python environment with CUDA runtime/driver available, then install:

```bash
pip install numpy pycuda warp-lang
```

### Run

```bash
python benchmark_cuda_vs_warp.py --n 16777216 --warmup 20 --iters 100 --device cuda:0
```

### Example output

```text
[pycuda-native] mean=0.9123 ms median=0.9011 ms std=0.0521 ms bw=220.45 GB/s
[pycuda-native] correctness: True
[warp-cuda:0] mean=0.9810 ms median=0.9708 ms std=0.0602 ms bw=205.01 GB/s
[warp-cuda:0] correctness: True
Relative latency (warp/native): 1.075x (+7.50% vs native)
```

### How to interpret

- **Lower mean/median latency is better**
- `Relative latency (warp/native)`:
  - `1.00x` means equal performance
  - `>1.00x` means Warp is slower than native CUDA in this test
  - `<1.00x` means Warp is faster in this test

### Why there can be a gap

1. Warp adds abstraction/JIT layers (often small, but measurable).
2. Native CUDA allows more hand-tuned low-level optimization.
3. For simple kernels, the gap is often small; for heavily optimized kernels, native CUDA can pull further ahead.
