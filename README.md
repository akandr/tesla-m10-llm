# LLMs on a Tesla M10

![Tesla M10 in a desktop case with a printed fan duct](docs/m10-in-case.jpg)

The Tesla M10 is a server card from 2016 with four Maxwell GPUs, 8 GB of memory on each and no fan. This repository has 27 patches for llama.cpp, launch settings and measurements for running current language models on it.

NemoChonk Nano 95B-A7B is larger than the memory of the card. Over a conversation of 53000 tokens it generates 29 tokens per second and reads prompts at 150. Upstream llama.cpp reaches 6.7 and 27 on the same machine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/models-dark.png">
  <img src="figures/models-light.png" alt="Generation and prompt speed of nine models with upstream llama.cpp and with this repository">
</picture>

| Model, file | Context | Upstream, t/s | This repo, t/s | VRAM per GPU | Host RAM |
|---|---:|---:|---:|---:|---:|
| [Cascade-3 30B-A3B](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) Q4_1 | 64k | 14.7 | **56.0** | 5.8 GiB | 2 GiB |
| [Flint 1.1 40B-A2.5B](https://huggingface.co/unsloth/flint-v1.1-GGUF) UD-Q4_K_XL | 64k | 13.3 | **36.6** | 7.0 GiB | 2 GiB |
| [Qwen4 35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-Q4_K_M | 64k | 19.8 | **29.2** | 7.8 GiB | 13 GiB |
| [NemoChonk Nano 95B-A7B](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF) MXFP4_MOE | 64k | 8.2 | **37.8** | 7.5 GiB | 51 GiB |
| [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) Q2_0 | 64k | 4.4 | **15.9** | 4.9 GiB | 3 GiB |
| [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) INT4 | 64k | 6.6 | **12.9** | 5.2 GiB | 3 GiB |
| [Qwen3.8 27B Coder390](https://huggingface.co/nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2) Q4 mix | 64k | 9.7 | **12.9** | 7.0 GiB | 3 GiB |
| [Inkling 2 Mini 26B-A5B](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) UD-Q4_K_M | 32k | 5.1 | **12.6** | 6.8 GiB | 2 GiB |
| [Laguna S 2.1 118B-A8B](https://huggingface.co/bartowski/Laguna-S-2.1-GGUF) Q4_K_M | 64k | 4.5 | **12.3** | 7.8 GiB | 57 GiB |

Generation through `llama-server`, greedy, three coding prompts with 512 new tokens each, on a [Core i7-7700 with DDR4-2400](#hardware). Upstream is commit `e251ff1` with the fastest settings found. This repo runs Flint and Muse Glimmer from files rewritten with `tools/kq32.py` and `tools/kvdup.py`.

[Best setup](#best-setup) | [Build](#build) | [Patches](#patches) | [Hardware](#hardware) | [Investigation](#investigation) | [Related work](#related-work) | [Files](#files)

## Best setup

NemoChonk Nano 95B has the highest LiveBench coding score of these models: 61.5 in December 2026, listed as Mistral 5 Nano. Muse Glimmer 1.5 has 55.6 and Qwen4 35B 53.1. [`config/nemochonk-95b.sh`](config/nemochonk-95b.sh) starts NemoChonk and explains every switch.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/depth-dark.png">
  <img src="figures/depth-light.png" alt="Generation and prompt speed of the 95B model over conversations of up to 250000 tokens">
</picture>

- All four GPUs work on every token (`-sm tensor`).
- The host keeps all 14848 experts (46 GiB) in RAM. The GPUs hold copies of the most used ones. After each batch experts with more calls replace copies with fewer.
- The MTP head of the model drafts one token per step, and up to three when it is confident.

The variable `CONTEXT` selects the context size:

| `CONTEXT` | Expert copies on the GPUs | Conversation | Generation, mean | Prompt, mean | VRAM per GPU |
|---:|---:|---:|---:|---:|---:|
| 65536 | 4992 | 53000 tokens | 28.9 t/s | 150 t/s | 7.5 GiB |
| 131072 | 4864 | 121000 tokens | 26.5 t/s | 105 t/s | 7.7 GiB |
| 262144 | 2688 | 251000 tokens | 21.5 t/s | 85 t/s | 7.5 GiB |

For edits of long files add `--spec-type ngram-mod --spec-ngram-mod-n-max 63 --spec-ngram-mod-n-match 48`. The server then also drafts up to 63 tokens from repeated text in the context. Rewriting a file of 5.5 KB went from 47.4 to 51.9 t/s.

[`config/llama-swap.yaml`](config/llama-swap.yaml) has entries for six models. The commands of all nine are in [`bench/models.json`](bench/models.json).

## Build

CUDA 12.9 is the last release that compiles for this chip.

```sh
git clone https://github.com/akandr/tesla-m10-llm
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout e251ff1
git apply ../tesla-m10-llm/patches/*.patch
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=OFF \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc
cmake --build build -j --target llama-server
```

A model that fits into the card:

```sh
GGML_CUDA_GRAPH_FORCE=1 GGML_CUDA_AR_BF16_THRESHOLD=0 GGML_CUDA_AR_E6M9_THRESHOLD=1 \
GGML_CUDA_AR_HOST_SUM=4194304 build/bin/llama-server -m Nemotron-Labs-Cascade-3-30B-A3B-Q4_1.gguf \
    -ngl 99 -sm tensor -c 65536 -b 2048 -ub 2048 -fa on -np 1 --jinja
```

The 95B model:

```sh
sudo sysctl vm.compaction_proactiveness=0
LLAMA=build/bin MODELS=/path/to/gguf ../tesla-m10-llm/config/nemochonk-95b.sh --port 8080
```

## Patches

| Patch | Change | Effect |
|---|---|---|
| 0001, 0002 | Kernels for Maxwell: 1 warp and 4 rows per block, 16-bit products, aligned reads, batched kernels without `dp4a` | Q8_0 weights read at 64 GB/s, before 40 GB/s |
| 0003 | Reduction over four GPUs without NCCL, eight of them in flight | 25 µs for 1024 values, before 101 µs |
| 0004 | Sparse attention kernel | prompt of 55000 tokens at 98 t/s, before 83 t/s |
| 0005 | Indexer kernels | generation at 242000 tokens of context 13.5 t/s, before 8.9 t/s |
| 0006 | AVX2 `tanh` for the expert activation | 0.9 ns per value, before 19.7 ns |
| 0007 | Prompt batches of experts in host RAM run on the GPUs, uploads during the computation | prompts at 64 t/s, before 37 t/s, and another 18% from the uploads |
| 0008 | Faster pinned memory, direct reads | model ready in 32 s, before 47 s |
| 0009 | Tensor split for six more model families | `-sm tensor` runs for models that upstream refuses |
| 0010, 0011 | Smaller buffer for the MTP head, hot set of experts on the GPUs | 32% of the experts on the GPUs serve 76% of the calls |
| 0012 | Sampling from the candidates that top-k can keep | 0.05 ms per token, before 0.40 ms |
| 0013 | Tests | |
| 0014 | The scheduler queues work before it waits for the inputs from the CPU | together with 0003 and 0011 a step takes 58 ms, before 61 ms |
| 0015, 0016 | Second expert matrix stored by columns, columns of zero inputs skipped | a step takes 61 ms, before 65 ms |
| 0017, 0018 | One launch for matrices with the same input, shorter expert kernels | six matrices of a mixer in 253 µs, before 325 µs |
| 0019, 0020 | Fused stream update, partial sums in 16 bits | a sum of 6144 values takes 34 µs, before 53 µs |
| 0021, 0022 | New experts uploaded next to the output head, MTP block once per step | a step takes 53 ms, before 58 ms, together with 0017 and 0018 |
| 0023 | The MTP head drafts from 32768 of the 262144 tokens | a step takes 48 ms, before 51 ms |
| 0024 | Reshape of a state history that is split over the GPUs | `--spec-draft-n-max 4` starts, before it stopped with an assertion |
| 0025, 0026 | A graph for every small batch size, longer drafts after confident ones | file rewrite at 47.4 t/s, before 40.3 t/s |
| 0027 | Prefetch in the MXFP4 product of the CPU | an expert matrix takes 65 µs, before 70 µs |

[`patches/README.md`](patches/README.md) lists all switches and the test results.

## Hardware

| Part | |
|---|---|
| GPU | Tesla M10, 4 × GM107, limit 53 W per GPU |
| Motherboard | MSI B250M PRO-VDH, card in the PCIe 3.0 x16 slot |
| CPU | Core i7-7700, 4 cores |
| RAM | 4 × 16 GB DDR4-2400, two channels |
| SSD | Kingston NV3 1 TB, NVMe |
| Software | Ubuntu 24.04, driver 580, CUDA 12.9 |

NemoChonk and Laguna compute part of their experts on the CPU. Their speed also depends on the memory of the host, 29.5 GB/s with 4 threads here.

**Full power needs a 3000 rpm fan.** With a 120 mm fan of 2060 rpm in the printed duct the hottest GPU reached 90 °C after three minutes at 53 W, and only 30 W per GPU were stable. The duct now has a fan rated for 3000 rpm. With the front and side panels off it keeps the GPUs between 47 and 73 °C at 53 W each. With the front panel on, the hottest GPU has to go down to 47 W.

The power socket takes an 8-pin PCIe plug. The 8-pin CPU plug (EPS) has a different pinout.

## Investigation

What limited the speed and what was done about it. Numbers such as 0003 refer to the [patches](#patches).

Most steps were measured with NemoChonk Nano 95B. It uses all four GPUs, the CPU and 51 GiB of host RAM.

The table shows one conversation about C++ code with 10 turns and 31000 tokens. The first line is upstream `e251ff1` with the layer split, `--fit`, the MTP head and `-ub 2048`. The other lines run the patched build and add one change after another. The last two lines were measured with the current patches, the line before them with the third published version, the two before it with the second and the others with the first. The sections below also use measurements of earlier builds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/steps-dark.png">
  <img src="figures/steps-light.png" width="800" alt="Generation and prompt speed of the 95B model with upstream and after twelve steps">
</picture>

| Step | Generation, t/s | Prompt, t/s | VRAM per GPU | Section |
|---|---:|---:|---:|---|
| upstream, layer split | 7.2 | 30 | 5.9 GiB | [1](#1-starting-point) |
| kernels for Maxwell, AVX2 `tanh` | 7.8 | 35 | 5.5 GiB | [2](#2-shape-of-the-kernel-launch), [3](#3-multiplications-and-loads) |
| tensor split, 10 expert layers on the GPUs | 13.3 | 37 | 6.9 GiB | [4](#4-four-gpus-on-every-token) |
| prompt batches of host experts on the GPUs | 13.4 | 64 | 7.1 GiB | [6](#6-reading-prompts) |
| adaptive hot set of 4608 experts | 15.5 | 65 | 6.9 GiB | [5](#5-a-model-larger-than-the-card) |
| faster prompt path with `-ub 2048`, 3840 experts | 16.0 | 124 | 7.6 GiB | [6](#6-reading-prompts) |
| indexer kernel | 16.5 | 124 | 7.6 GiB | [7](#7-generation-at-depth) |
| smaller buffers, 4864 experts | 18.3 | 134 | 7.5 GiB | [8](#8-smaller-buffers) |
| less work between the kernels, aligned reads | 20.7 | 134 | 7.5 GiB | [9](#9-work-between-the-kernels), [3](#3-multiplications-and-loads) |
| BF16 routers, 128 experts of the MTP block | 20.9 | 134 | 7.5 GiB | [9](#9-work-between-the-kernels) |
| zero inputs skipped, longer queue | 25.5 | 146 | 7.5 GiB | [9](#9-work-between-the-kernels) |
| one launch per input, 16-bit sums, cheaper drafts | 29.7 | 154 | 7.4 GiB | [3](#3-multiplications-and-loads), [4](#4-four-gpus-on-every-token), [10](#10-drafts) |
| drafts of 1 to 3 tokens | 29.0 | 153 | 7.5 GiB | [10](#10-drafts) |

### 1. Starting point

A plain memory read on one GM107 reaches 76 GB/s. The matrix-vector kernel of llama.cpp read Q8_0 weights at 40 GB/s.

With the layer split one GPU works at a time and the other three wait. A token takes as long as on a single GPU with enough memory. Another placement of the layers does not change that.

### 2. Shape of the kernel launch

For GPUs without `dp4a` upstream launches blocks of 4 warps, and a block computes one matrix row. Upstream has tuned tables for Pascal, Turing and newer chips. Maxwell gets the generic one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/kernel-shape-dark.png">
  <img src="figures/kernel-shape-light.png" width="720" alt="3D bars: weight read rate of the Q8_0 matrix-vector kernel for 1 to 8 warps and 1 to 8 rows per block">
</picture>

One warp with 4 rows per block reads 64 GB/s. More warps are never faster. 8 rows are 3% faster here and slower with Q5_K and Q6_K, so the patch uses 4. [Escher2112](https://github.com/Escher2112/llama.cpp-maxwell) and [duncandoestech](https://github.com/duncandoestech/nvidia-tesla-m10-llm) had found the same shape in November 2026.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/quant-types-dark.png">
  <img src="figures/quant-types-light.png" width="720" alt="Generation speed of a 7B model by quantization type, upstream and with the new launch shape">
</picture>

The expert kernel has its own constant of 2 rows per block. For MXFP4 experts 4 rows take 13 to 22% less time per call on this chip, with identical results. Experts with a gate also kept their sums in local memory, a problem that duncandoestech had found first. Without it, with 4 rows and with the short candidate list of [section 9](#9-work-between-the-kernels) Qwen4 35B generates 28.6 t/s, before 25.3.

### 3. Multiplications and loads

Maxwell has no 32-bit integer multiply. The compiler builds products from 16-bit `XMAD` instructions: one for a product that fits in 16 bits, three for 32 bits, six for 64 bits. In the disassembly the inner loop computed the 64-bit row address again about ten times per iteration.

| Change (patch 0001) | Result |
|---|---|
| Row addresses computed before the loop, sum × scale products with 16-bit operands | loop 14 to 30% shorter, Q4_K_M and Q5_K_M models 10 to 13% faster |
| Q2_0: ternary dot product on bit planes with AND and POPC | kernel 1.19 to 1.24 times faster, identical results |
| Q4_K: four words read per call | kernel 1.07 to 1.16 times faster |
| NVFP4: scale assembled from the code bits | kernel 1.6 to 2.2 times faster |

The weights are read through the texture cache. One of the five SMs of a GPU takes about 14 loads per clock, and a load of one byte costs as much as a load of four:

| Bytes per load | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Loads per clock from the cache | 14.3 | 14.1 | 14.2 | 7.2 | 3.6 |
| Read rate from memory, GB/s | 52 | 70 | 75 | 76 | 76 |

A block of MXFP4 has 17 bytes, and the kernel read it byte by byte. Five aligned words per block, as in llama.cpp [pull request 36172](https://github.com/ggml-org/llama.cpp/pull/36172), shorten an expert call by 16 to 26%. The routers of the expert layers are F32 matrices. One warp for 4 rows and 16 bytes per load read them in 90 µs, before 101 µs.

Arithmetic instructions differ in speed as well. Results per clock of one SM, measured with one instruction at a time:

| Instruction | Results per clock |
|---|---:|
| `FFMA`, `FADD`, `IADD`, `XMAD`, `VMAD` on halves of a word | 119 to 125 |
| shifts, `BFE`, `PRMT`, `VMAD` on bytes | 63 |
| conversions between integer and float, `FLO`, `POPC` | 32 |

The compiler shifts the upper half of a word down before it multiplies. `VMAD` reads that half directly. Conversions can be replaced by an addition, if the integer is kept in the mantissa of a float. The expert kernels of 0015 and 0018 use both. In 0018 eight threads share a row of 24 blocks. With 16 threads a quarter of them had nothing to do. Ten experts for two tokens take 144 µs, before 192 µs.

A launch costs about 10 µs on this chip for any matrix size. The recurrent layers multiply six matrices with the same vector. Patch 0017 computes them in one launch and writes three of the results next to each other, where two copies put them before.

For prompt batches upstream does not use its batched kernels (MMQ) on Maxwell. The fallback converts the whole matrix to F32 for every call. The MMQ kernels also run on Maxwell. With 0002 and micro-batches of 512 tokens the prompt speed on four GPUs went from 84 to 203 t/s for Qwen3-Coder-30B and from 109 to 210 t/s for gpt-oss-20b.

### 4. Four GPUs on every token

`-sm tensor` splits the large matrices over the GPUs, and the partial results are added several times per token. With NVIDIA's driver the GPUs of the M10 cannot access each other's memory, so each sum travels through the host. NCCL 2.32 has no code for this chip. The built-in reduction of llama.cpp worked for two GPUs and required Volta. Patch 0003 removes both limits.

| F32 values in one reduction | Upstream fallback, µs | Sums as F32, µs | Sums as BF16, µs | Sums in the format of 0020, µs |
|---:|---:|---:|---:|---:|
| 1024 | 101 | 20 | 20 | 20 |
| 4096 | 121 | 38 | 28 | 28 |
| 65536 | 490 | 384 | 207 | 208 |
| 1048576 | 4534 | 5938 | 3069 | 3078 |

BF16 is the upstream default and rounds every partial sum to 8 significant bits. Patch 0020 adds a format of the same size with 6 bits of exponent and 10 significant bits (`GGML_CUDA_AR_E6M9_THRESHOLD=1`). It covers magnitudes from 2^-37 to 2^25. Small sums also get fewer threads in 0020, because their launch costs more than their work. The 6144 values of one NemoChonk token take 34 µs in the new format and 49 µs as F32. With the upstream launch F32 took 53 µs.

Rounded sums change the output. The table has the KL divergence against a run with F32 sums over 4096 tokens of wikitext-2, with every reduction in the given format. The last column keeps F32 and rounds away the last two of its 24 bits:

| Model | BF16 | Format of 0020 | F32 with 22 bits |
|---|---:|---:|---:|
| Coder390 | 0.000004 | 0.000001 or less | 0.000001 or less |
| Bonsai | 0.000011 | 0.000001 or less | 0.000001 or less |
| Muse Glimmer | 0.000005 | 0.000001 or less | 0.000001 or less |
| NemoChonk | 0.00048 | 0.00041 | 0.00037 |
| Inkling | 0.0014 | 0.0015 | 0.0012 |
| Cascade-3 | 0.0029 | 0.0028 | 0.0022 |
| Laguna S | 0.0099 | 0.0081 | 0.0089 |
| Qwen4 | 0.010 | 0.010 | 0.0088 |
| Flint | 0.48 | 0.43 | 0.41 |

Coder390, Bonsai and Muse Glimmer have dense layers only, and their divergence falls with the number of bits. The other six models choose experts for each token, and a change in the last bit of a sum can choose another expert. Their divergence stays at the same level from 8 to 22 bits. Upstream with the layer split is as far from this build with F32 sums: 0.0016 for Inkling, 0.0029 for Cascade-3, 0.0086 for Laguna S, 0.011 for Qwen4 and 0.40 for Flint. The numbers of NemoChonk and Qwen4 were measured with all four GPUs at 26.5 W, see [section 13](#13-memory-compaction-and-bit-errors).

The perplexity stays within its error for every model and format. For Flint it is 150.9 ± 13.8 with F32 sums, 156.6 in the format of 0020 and 157.4 with 22 bits. All setups use the format of 0020. Against F32 sums it shortens a step of NemoChonk by 3.5% and makes five other models 0.4 to 2.4% faster. Payloads of 4 MiB and more are added by the CPU in F32, see [section 6](#6-reading-prompts).

Generation with `llama-bench` at 45 W per GPU with BF16 sums, tokens per second:

| Model | Upstream, layer split | Upstream, tensor split | + launch shape (section 2) | + reduction |
|---|---:|---:|---:|---:|
| Qwen3-Coder-30B-A3B Q4_K_M | 14.7 | 21.8 | 28.4 | 36.3 |
| gpt-oss-20b MXFP4 | 11.3 | 30.4 | 40.3 | 46.5 |
| Qwen2.5-Coder-32B Q4_K_M | 1.6 | 5.3 | 7.3 | 7.7 |

Upstream refuses the tensor split for several architectures and leaves GPUs idle for others:

| Model | Obstacle | Solution |
|---|---|---|
| Cascade-3 | no rules for Mamba2 mixers | mixer split by head groups, one reduction per layer |
| NemoChonk | excluded | delta-net mixer split by groups (6 of 24 per GPU), attention by Q heads |
| Bonsai | weights folded with a Hadamard transform | cuts on the borders of the rotation blocks |
| Flint, Laguna | the expert input is scaled by its largest value, and the row is split over the GPUs | each GPU scales by the largest value of its slice and undoes it before the reduction |
| Flint | a row of 512 weights has two K-quant blocks, too few for four GPUs | file converted to types with blocks of 32 (`tools/kq32.py`) |
| Muse Glimmer | 2 K/V heads feed only 2 GPUs | file rewritten with 4 K/V heads (`tools/kvdup.py`), the model computes the same function |
| Inkling 2 | biased attention fell back to the CPU | attention kept whole on every GPU |

### 5. A model larger than the card

The NemoChonk file has 51.4 GiB, of which 46.2 GiB are experts. A token uses 10 of 512 experts in each of 28 layers and in the MTP block. The usual layout puts whole expert layers on the GPUs until they are full. In the remaining layers the GPUs wait for the CPU.

In routing traces of 32 prompts 32% of the experts receive 75% of the calls. Patch 0011 keeps every expert in host RAM and copies the most used ones of all layers to the GPUs. GPU and CPU compute their experts at the same time, then the two sums are added. The set is updated after each batch.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/hot-set-dark.png">
  <img src="figures/hot-set-light.png" width="720" alt="Generation speed with whole expert layers, a fixed and an adaptive hot set for three sizes">
</picture>

3072 hot experts in 4.0 GiB per GPU are faster than 6144 experts as whole layers in 6.3 GiB.

A cache that loads every miss has the highest hit rate and the lowest speed. The upload of one expert (3.2 MiB) takes as much time as 3.1 calls on the GPU save. An expert is therefore replaced only when the call count of the new one is higher by a margin:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/policies-dark.png">
  <img src="figures/policies-light.png" width="720" alt="15 replacement policies by share of calls on the GPUs and uploads per token, coloured by token time">
</picture>

The lines are the fit `70.6 − 0.294 · share + 0.325 · uploads` in milliseconds, with a largest residual of 0.28 ms (`tools/hotpolfit.py`).

### 6. Reading prompts

With the experts on the CPU prompts ran at 37 t/s. Patch 0007 uploads the experts of a prompt batch and computes them on the GPUs (`GGML_META_OP_OFFLOAD=1`). Below 384 tokens the CPU is faster. A larger batch spreads the upload over more tokens, so the micro-batch grew from 512 to 2048.

The speed still fell from 100 t/s at the start of a conversation to 56 t/s after 55000 tokens. Four changes followed from the profiles:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/prompt-path-dark.png">
  <img src="figures/prompt-path-light.png" width="720" alt="Prompt speed after each of four changes, for prompts of 16 and 55 thousand tokens">
</picture>

- **Sparse attention (0004, 0010).** The model selects 2048 context positions per token with an indexer. The attention kernel for older GPUs read all positions and masked the rest. A sparse variant existed for AMD GPUs only. It also needs the number of selected positions, and the graph passed 0.
- **Indexer (0005).** Large batches are scored with one SGEMM per tile of keys, 3.9 times faster than the upstream kernel.
- **Reduction on the host (0003).** In the kernel each GPU reads the payloads of the other three over the shared x16 link. For large payloads four CPU threads now do the sum, and each GPU sends and receives one payload. This halves the traffic.
- **Early upload (0007).** The GPUs waited 95 of 570 ms per layer for the experts of a prompt batch. The routing is now computed first and the upload runs during the computation.

The first three changes move the logits about as much as a repeated run does (KL divergence 0.0003). The early upload does not change them.

### 7. Generation at depth

During generation the indexer scores every position of the context for one or two tokens. The upstream kernel spreads one key over 32 threads and adds the parts with shuffles. It reads 13 GiB/s, a kernel that only reads the keys reaches 69 GiB/s. In the new kernel each thread computes a whole key, and the key is read once for all tokens of the batch.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/indexer-dark.png">
  <img src="figures/indexer-light.png" width="720" alt="Time per indexer call by batch size for three kernels">
</picture>

The scores are bit-identical. Generation went from 15.3 to 17.5 t/s at 55000 tokens of context and from 8.9 to 13.5 t/s at 242000.

Qwen4 also selects its context positions, 2051 per token. The sparse attention kernel of [section 6](#6-reading-prompts) works for it with `GGML_CUDA_FATTN_TILE_SPARSE_RATIO=4`. At 46000 tokens of context prompts run at 106 t/s, before 55, and generation at 24.3 t/s, before 19.1.

### 8. Smaller buffers

100 MiB per GPU hold 125 experts. Two buffers were larger than needed:

- The MTP block computed attention and experts for every prompt token, and only the output rows were used. Patch 0010 computes only those rows. The buffer went from 514 to 24 MiB per GPU.
- For the split expert activation each GPU reserved the full 320 MiB and used 80 MiB. Patch 0007 reserves the share of the GPU.

The hot set grew from 3840 to 4864 experts.

### 9. Work between the kernels

A step of the 95B model verifies one draft token and computes the next one. It took 79 ms, and the GPUs ran kernels for 59 ms of it. Profiles of the server thread and of the GPUs showed what they waited for.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/step-time-dark.png">
  <img src="figures/step-time-light.png" width="800" alt="Time of one generation step after each of fourteen changes, for two tasks">
</picture>

- **Subgraphs (0007).** The tensor split builds a subgraph per GPU and keeps it for the next step. A counter of allocations tells when it is out of date. The draft model allocates twice per step. With one counter for all buffers this discarded the subgraphs of the main model every time. Now each buffer has its own counter.
- **Experts of the MTP block (0011).** All ten ran on the CPU. 128 of them now have copies on the GPUs.
- **Sampling (0012).** The sampler made a list of all 262144 tokens three times per step, and top-k kept 40 of them. The list now holds only the tokens that top-k can keep, an idea from miminashi.
- **Routers (0001, 0011).** The file stores the routers as F32, and every value is a BF16 number. `LLAMA_ROUTER_BF16=1` sends them to the GPUs as BF16. A router then takes 49 µs, and each GPU has 87 MiB more free memory.
- **Aligned reads (0001).** See [section 3](#3-multiplications-and-loads).
- **Zero inputs (0015, 0016).** The activation of the experts is a squared ReLU, and 83% of its results are zero. The next product multiplied them all the same. Its matrices are now stored by columns, and the columns of zero inputs are not read. Rewriting them in place after loading takes 5 s. For two tokens the product takes 44 µs on a GPU, before 163 µs. Ten calls on the CPU take 87 µs, before 622 µs.
- **Queue (0003, 0014).** The GPUs were idle for 19% of a step. The host can queue work ahead of them, but the reduction had two slots, and the host waited for a free one. The scheduler also let the GPUs finish everything before it queued the work that follows a CPU part. There are eight slots now, and this work is queued first.
- **Uploads (0021).** The GPU has one copy engine. New experts for the hot set were copied right before the logits, and the host waited up to 2.5 ms for these. The copies now run next to the output head. The head needs no transfers.
- **Stream update (0019).** Every layer mixes three residual streams. Four small kernels did this, 72 times per batch. One kernel takes 7 µs, the four took 24 µs.
- **Sums in 16 bits (0020).** The partial sums travel with 6 bits of exponent and 10 significant bits. BF16 has the same size and keeps 8.
- **Shared expert (0011).** It does not depend on the experts of the CPU. The GPUs now compute it before they wait for them. Without the longer queue this did not help. Laguna S went from 11.1 to 12.1 t/s with both.

The kernels for the routers, the aligned reads and the columns add in another order, and the output differs by rounding. The other changes leave it identical.

### 10. Drafts

The MTP head of a model proposes the next tokens and the main model checks them in one batch. Three changes made drafts cheaper:

- **One pass (0022).** The MTP block ran twice per step, for the checked tokens and for the next draft. Both are now one batch, as in the projects of miminashi and shinbunbun.
- **Short head (0023).** The output head reads 210 MiB per GPU, as much as three layers. The main model checks every draft, so the draft can do with the rows of 32768 frequent tokens. They cover 99.9% of the tokens in generated answers. The head takes 0.4 ms, before 3.3 ms, and as many drafts are accepted.
- **Draft length (0025, 0026).** The dense weights are read once per step, for any number of tokens. A second and a third draft token cost 10 ms each, a fifth of a step. They pay off if about half of them are accepted. The MTP block drafts a further token when the product of its probabilities is at least 0.95. Every batch size keeps its own graph. Without that a change of the length costs up to 30 ms.

| Draft | Rewrite a file, t/s | Explain code, t/s |
|---|---:|---:|
| 1 token | 40.3 | 33.4 |
| 3 tokens | 48.7 | 31.2 |
| 1 to 3 by confidence | 47.4 | 33.4 |

Ten turns of 128 tokens, most of them reasoning, gain nothing from the longer drafts. They run at 29.0 t/s, and at 29.7 with one token.

Drafts copied from the context (`--spec-type ngram-mod`) can be longer. Time of one step by draft length:

| Draft tokens | 1 | 8 | 24 | 48 | 63 |
|---|---:|---:|---:|---:|---:|
| Step, ms | 78 | 386 | 605 | 951 | 1045 |

After a partly accepted draft the accepted tokens are computed again. A draft of 63 tokens therefore pays off when about 40 of them are accepted. With `--spec-ngram-mod-n-match 48` it starts after 48 tokens that repeat the context. Speeds before the changes of [section 9](#9-work-between-the-kernels):

| Task | MTP only | + 63 tokens from the context |
|---|---:|---:|
| rewrite a file of 5.5 KB | 24.3 t/s | 33.5 t/s |
| rewrite a part at 50000 tokens of context | 22.8 t/s | 27.0 t/s |
| 18 answers without copied text | 17.9 t/s | 18.0 t/s |
| long reasoning that quotes code | 23.1 t/s | 22.0 t/s |

In the last case such drafts start and fail after a few tokens. The launch script therefore uses the MTP head alone.

### 11. Loading

NemoChonk with 3840 hot experts:

| Step | Ready after | Stop |
|---|---:|---:|
| before | 50.8 s | 7.6 s |
| hot experts copied from pinned memory | 46.6 s | 7.7 s |
| direct reads into the destination buffer | 42.6 s | 7.6 s |
| pinned memory from a mapping filled by 4 threads | 32.3 s | 2.3 s |

### 12. What did not help

| Idea | Result |
|---|---|
| `VMAD.S8.S8` byte products in the MXFP4 kernel | same time |
| Q4_K: two whole sub-blocks per call | 42% fewer instructions, 2.3 times slower |
| aligned reads for one Q8_0 matrix | up to 26% faster in a loop of its own, same speed in the model, where other kernels run in between and its longer code is fetched again |
| matrices with the same input in one launch with the upstream kernel | 31% fewer launches, step 4 to 5 ms longer. It pays off with the kernel of 0017 |
| one launch thread per GPU | 49.7 to 49.8 ms per token, 49.8 without |
| expert cache of llama.cpp (`--moe-cache-mib`) | works with the layer split only. On a patched build without drafts NemoChonk reaches 8.9 t/s with it and 13.5 t/s with whole expert layers in the tensor split |
| MTP drafts of three tokens for Coder390 (Q4_K) | 12.6 t/s with one token, 11.1 with up to three. The Q4_K kernel is limited by arithmetic, so every token costs time |
| dense weights as Q6_K, 23% fewer bytes | 51 GB/s because of the registers the kernel needs, Q8_0 reads 64 GB/s |
| experts replaced after two or three more calls | same step time as after four |
| partial sums as F16 with a scale of 1/16 | 11 significant bits from 0.001 to 1048064. Smaller sums lose bits and become zero below 0.000001, larger ones overflow |

### 13. Memory compaction and bit errors

**Memory compaction.** With 50 GiB of pinned weights the kernel thread `kcompactd0` ran for whole requests and interrupted the compute threads. Generation fell from 20.6 t/s to between 14 and 17. `vm.compaction_proactiveness=0` stops it.

**Bit errors.** Repeated runs of the same prompt sometimes gave slightly different logits. The cause is GPU 0 of this card. In large matrix products of cuBLAS it reads single bits wrong when its clock is close to the maximum:

| Clock of GPU 0, MHz | 980 | 1040 | 1090 | 1137 | 1150 |
|---|---:|---:|---:|---:|---:|
| Wrong products of 12000 | 0 | 0 | 2 | 16 | 13 |

The temperature has little effect. The same load gave 20 wrong products of 12000 at 52 to 60 °C and 16 at 40 °C. GPU 2 had one wrong product in 31000, GPU 1 and GPU 3 had none.

A lower power limit makes the errors rare. NemoChonk answered a fixed prompt and seed with the same text in 11 of 11 server runs with GPU 0 at 40 W or less, and in 15 of 20 at 53 W. The limit does not exclude errors, because the clock rises for a moment after every pause. In a test with pauses 4 of 5000 products were wrong at 26.5 W.

`GGML_CUDA_MMQ_NODP4A_DENSE_MAX=1000000` and `GGML_CUDA_INDEXER_GEMM=0` keep the quantized matrices and the indexer away from cuBLAS. With them Qwen4 repeated its logits in 13 of 13 runs at 53 W, and with cuBLAS in 6 of 11. The perplexity test takes 10% longer. Generation does not use cuBLAS.

## Related work

Other people work on this card and on similar ones. Some ideas used here were public earlier in their projects:

- [shinbunbun/llama-cpp-p100-patches](https://github.com/shinbunbun/llama-cpp-p100-patches): a large patch set for the Tesla P100 with more rows per block, an expert cache, early weight uploads, an indexer that reads each key once for two tokens and an MTP block that decodes the checked tokens together with the next draft.
- [Escher2112/llama.cpp-maxwell](https://github.com/Escher2112/llama.cpp-maxwell): 1 warp and 4 rows per block for Maxwell, measured on Quadro M4000.
- [duncandoestech/nvidia-tesla-m10-llm](https://github.com/duncandoestech/nvidia-tesla-m10-llm): the same kernel shape, CUDA graphs and sparse attention on the M10. An open-source driver lets the four GPUs write into each other's memory. Inkling 2 Mini runs at 22.6 t/s there.
- [miminashi/llama.cpp-m10](https://github.com/miminashi/llama.cpp-m10): F32 kernels, a fast reduction, a short candidate list for top-k and an MTP head that only stores K and V while it reads a prompt and runs once per step. Qwen3.6 35B runs at 37 t/s on one M10 and at 41 t/s on two.
- [ABagOfPotato/M10-llama-maxwell](https://github.com/ABagOfPotato/M10-llama-maxwell): MMQ kernels for experts and a reduction over more than two GPUs on the M10. Qwen4 35B runs at 22.8 t/s.

The M10 next to a newer GPU:

- [ABagOfPotato/NemoChonk-95B-on-a-RTX-4000-Tesla-M10](https://github.com/ABagOfPotato/NemoChonk-95B-on-a-RTX-4000-Tesla-M10): the same 95B model at 52 t/s with a Quadro RTX 4000.
- [Yafrovon/tesla-m10-llm](https://github.com/Yafrovon/tesla-m10-llm): one or two M10 compute the experts for cards from the GTX 1080 to the RTX 5070.
- [crgregersen/m10dis](https://github.com/crgregersen/m10dis): six M10 and an RTX 3070 Ti behind one PCIe switch.
- [BitMakerMan/Strata-maxwell-IQ3_s](https://github.com/BitMakerMan/Strata-maxwell-IQ3_s): Qwen3.8-Flash-Next on an RTX 3060 and two M10.

For cooling there is also a [shroud with two fans](https://github.com/cronos3k/NVIDIA-Tesla-M10-dual-fan-shroud) that blow directly onto the heatsink.

Papers on experts split between CPU and GPU: [Fiddler](https://arxiv.org/abs/2402.07033), [Huang et al.](https://arxiv.org/abs/2512.16473), [Ostinato](https://arxiv.org/abs/2611.11533), [Apto](https://arxiv.org/abs/2611.01859). On skipping the zeros of a ReLU: [ReLU Strikes Back](https://arxiv.org/abs/2310.04564), [PowerInfer](https://arxiv.org/abs/2312.12456). On drafts from repeated text: [SuffixDecoding](https://arxiv.org/abs/2411.04975).

## Files

| Path | Content |
|---|---|
| `patches/` | the series for llama.cpp `e251ff1` |
| `config/` | launch script, llama-swap example, lists of hot experts and of draft tokens |
| `bench/` | benchmark script, prompts and configurations |
| `data/` | numbers behind the figures, server logs in `data/logs/` |
| `figures/` | figures and `plot.py` |
| `tools/` | GGUF rewriters, expert and draft token lists from traces, policy fit |

## Author and license

Artur Andrzejczak, assisted by Claude.

| Part | License |
|---|---|
| Patches | [MIT](patches/LICENSE) |
| Scripts in `bench/`, `config/`, `figures/` and `tools/` | [GPL-3.0-or-later](LICENSE) |
| Text, data, figures and photo | [CC BY-SA 4.0](LICENSE-CC-BY-SA-4.0) |
