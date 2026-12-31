# Patches

Base: `ggml-org/llama.cpp` commit `e251ff1` (2026-12-22). The files apply in order with `git apply` or `git am`. They depend on each other, so apply the whole series.

| Patch | Content | Switch |
|---|---|---|
| 0001 | Matrix-vector kernels for compute capability 5.x: launch shape, 16-bit products, bit planes for Q2_0, faster Q4_K, NVFP4, MXFP4 experts, F32 and BF16 | on, `GGML_CUDA_MMVQ_PLANES` sets the largest batch for bit planes (default 2) |
| 0002 | Batched MMQ kernels on Maxwell | on, `GGML_CUDA_MMQ_NODP4A_DENSE_MAX` and `GGML_CUDA_MMQ_NODP4A_MOE_MAX` set the largest batch |
| 0003 | AllReduce for three and more GPUs and for GPUs older than Volta, 8 reductions in flight, NCCL probe | `GGML_CUDA_AR_HOST_SUM=4194304` sums payloads of 4 MiB and more on the host |
| 0004 | Sparse tile attention on NVIDIA GPUs, shared blocks for every head ratio | `GGML_CUDA_FATTN_TILE_SPARSE_RATIO=4` |
| 0005 | Lightning indexer: one thread per key for small batches, SGEMM for large ones | `GGML_CUDA_INDEXER_KEY=1`, `GGML_CUDA_INDEXER_GEMM=64` |
| 0006 | AVX2 `tanh` | on |
| 0007 | Meta backend and scheduler: experts of host RAM on the GPUs for prompt batches, early uploads, split allocation | `GGML_META_OP_OFFLOAD=1`, `GGML_META_OP_OFFLOAD_MIN=384`, `GGML_SCHED_EARLY_COPY=11`, `GGML_META_FAST_HOST_INPUT=1`, `GGML_META_ALLOC_SPLIT=1` |
| 0008 | Pinned buffers from a mapping, direct reads, upload stream, CUDA graphs before Volta | `GGML_CUDA_HOST_MMAP=4`, `GGML_CUDA_GRAPH_FORCE=1` |
| 0009 | Tensor split for `nemochonk`, `nemotron_h_moe`, `flint`, `laguna`, `inkling2` and Hadamard-folded `qwen35` | `LLAMA_NEMOCHONK_TENSOR=1`, `LLAMA_INKLING_TENSOR=1` with `GGML_META_FATTN_BIAS=1`, `LLAMA_HDMD_MIXER_DEVS` sets the GPUs per mixer for Bonsai (default 2) |
| 0010 | MTP block for output rows, visible key count for the attention kernel | `LLAMA_MTP_OUT_ROWS=1` |
| 0011 | Hot set of experts on the GPUs, shared expert before the wait for the CPU, BF16 routers | `LLAMA_MOE_HOT=file`, `LLAMA_MOE_HOT_ADAPT=1`, `LLAMA_MOE_HOT_MARGIN` (default 4), `LLAMA_MOE_HOT_DECAY` (default 0.98), `LLAMA_MOE_HOT_IDS_FIRST=384`, `LLAMA_MOE_HOT_SAVE=file`. `LLAMA_ROUTER_BF16=1` with the routers in host memory (`-ot 'ffn_gate_inp[.]weight=CPU'`) sends them to the GPUs as BF16 when that is exact |
| 0012 | Short candidate list for top-k | on |
| 0013 | Tests | `TBO_MM`, `TBO_MMID` define performance cases |
| 0014 | Scheduler: a split is queued before the wait for the copies of its host inputs | on |
| 0015 | `ggml_mul_mat_id_cols`: expert product with MXFP4 matrices stored by columns, for AVX2 and CUDA | used by 0016 |
| 0016 | `down` experts in host memory rewritten by columns, for experts with a squared ReLU | `LLAMA_MOE_DOWN_COLS=1`, needs a load mode without mmap (`-lm dio`) |

`GGML_CUDA_AR_BF16_THRESHOLD=0` is an upstream variable. It keeps the partial sums of the tensor split in F32.

## Tests

The complete series, built from a clean upstream tree:

| Test | Result |
|---|---|
| `test-backend-ops -o FLASH_ATTN_EXT,LIGHTNING_INDEXER,GET_ROWS` | 5300/5300 |
| the same without `GET_ROWS`, sparse attention and both indexer paths forced on | 5035/5035 |
| `test-backend-ops -o MUL_MAT`, quantized weights, 1 to 8 columns | 1199/1199 |
| `test-backend-ops -o 'MUL_MAT_.*'` | 4552/4552 |
| `test-backend-allreduce -m internal`, groups of 2, 3 and 4 GPUs | 891/891 |
| `test-llama-archs` for `flint`, `laguna` and `nemotron_h_moe`, tensor split against the CPU | passed, NMSE at most 2.4e-6 |

The complete `MUL_MAT` set stops at a BF16 case in cuBLAS on this chip, also on clean upstream.
