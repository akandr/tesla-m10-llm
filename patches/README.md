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
| 0017 | Q8_0 matrices with the same input in one launch on Maxwell, results written into their `CONCAT` | on, `GGML_CUDA_DISABLE_FUSION=1` turns all fusions off |
| 0018 | MXFP4 expert kernel with 8 threads per row and `VMAD` on halves, 4 warps per call for the column product of 2 to 8 tokens | on |
| 0019 | Update and read of the hyper-connection streams in one kernel | on |
| 0020 | Partial sums sent in 16 bits with 6 bits of exponent and 10 significant bits, for three and more GPUs | `GGML_CUDA_AR_E6M9_THRESHOLD=1` sets the smallest payload in bytes, with `GGML_CUDA_AR_BF16_THRESHOLD=0` |
| 0021 | Uploads of new hot experts next to the output head | on |
| 0022 | The tokens of the last step and the next draft in one batch of the MTP block | `LLAMA_MTP_MERGE_CATCH_UP=1` |
| 0023 | MTP output head with the rows of some tokens | `LLAMA_MTP_HEAD_IDS=file` with token ids, for `nemochonk` |
| 0024 | Reshape of a recurrent state history that is split over the GPUs, needed for `--spec-draft-n-max 4` | on |
| 0025 | A scheduler and a graph for every small batch size | `LLAMA_GRAPH_SLOTS=6` sets the largest one |
| 0026 | Further draft tokens after confident ones | `LLAMA_MTP_P_NEXT=0.95` with `--spec-draft-n-max 3` |
| 0027 | Software prefetch in the MXFP4 dot product of the CPU | on |

`GGML_CUDA_AR_BF16_THRESHOLD=0` is an upstream variable. It keeps the partial sums of the tensor split in F32.

## Tests

The complete series, built from a clean upstream tree:

| Test | Result |
|---|---|
| `test-backend-ops -o FLASH_ATTN_EXT,LIGHTNING_INDEXER,GET_ROWS` | 5300/5300 |
| the same without `GET_ROWS`, sparse attention and both indexer paths forced on | 5035/5035 |
| `test-backend-ops -o MUL_MAT`, quantized weights, 1 to 8 columns | 1199/1199 |
| `test-backend-ops -o 'MUL_MAT_.*'` | 4557/4557 |
| `test-backend-ops -o HC_UPDATE` | 24/24 |
| `test-backend-allreduce -m internal`, groups of 2, 3 and 4 GPUs, sums as F32, as BF16 and in the format of 0020 | 891/891 each |
| `test-llama-archs` for `flint`, `laguna`, `nemotron_h_moe`, `qwen35` and `qwen4exp`, tensor split against the CPU | passed, NMSE at most 3.7e-6 |
| `test-llama-archs` for `nemochonk` on each GPU and on the CPU | passed |

The complete `MUL_MAT` set stops at a BF16 case in cuBLAS on this chip, also on clean upstream.
