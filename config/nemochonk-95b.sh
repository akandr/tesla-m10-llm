#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Artur Andrzejczak
# usage: LLAMA=/path/to/llama.cpp/build/bin MODELS=/path/to/gguf [CONTEXT=65536|131072|262144] nemochonk-95b.sh [llama-server arguments]
# NemoChonk Nano 95B-A7B (MXFP4_MOE, 55 GB) on a Tesla M10.
# Needs 52 GiB of free host RAM and vm.compaction_proactiveness=0.
here=$(cd "$(dirname "$0")" && pwd)
context=${CONTEXT:-65536}

# a longer context leaves less GPU memory for expert copies and for the micro-batch
case $context in
    65536)  hot=64k  batch="-b 4096 -ub 2048 --spec-draft-n-ubatch 512"
            export GGML_META_ALLOC_SPLIT=1 ;; # split activations take one share per GPU
    131072) hot=128k batch="-b 2048 -ub 512" ;;
    262144) hot=256k batch="-b 2048 -ub 512" ;;
    *)      echo "CONTEXT must be 65536, 131072 or 262144" >&2; exit 1 ;;
esac

export LLAMA_NEMOCHONK_TENSOR=1            # allow -sm tensor for this architecture
export GGML_CUDA_GRAPH_FORCE=1             # CUDA graphs on a GPU older than Volta
export GGML_CUDA_AR_BF16_THRESHOLD=0       # partial sums travel in 16 bits ...
export GGML_CUDA_AR_E6M9_THRESHOLD=1       # ... with 10 significant ones
export GGML_CUDA_AR_HOST_SUM=4194304       # the host adds payloads of 4 MiB and more

# experts: all of them in host RAM, copies on the GPUs that follow the text
export LLAMA_MOE_HOT=$here/nemochonk-hot-$hot.txt
export LLAMA_MOE_HOT_ADAPT=1               # one replacement per layer and batch
export LLAMA_MOE_HOT_MARGIN=4 LLAMA_MOE_HOT_DECAY=0.98
export GGML_META_OP_OFFLOAD=1              # prompt batches of host experts run on the GPUs ...
export GGML_META_OP_OFFLOAD_MIN=384        # ... from this batch size, smaller ones stay on the CPU
export LLAMA_MOE_HOT_IDS_FIRST=384         # routing first, so that the uploads start early
export GGML_SCHED_EARLY_COPY=11            # upload while the GPUs compute
export GGML_META_FAST_HOST_INPUT=1         # host inputs without a stream synchronisation
export GGML_CUDA_HOST_MMAP=4               # 4 threads fault in the pinned memory
export LLAMA_MOE_DOWN_COLS=1               # down experts by columns, the columns of zero inputs are not read

# attention over a deep context
export GGML_CUDA_FATTN_TILE_SPARSE_RATIO=4 # skip the keys that the indexer did not select
export GGML_CUDA_INDEXER_GEMM=64           # indexer through SGEMM from 64 tokens
export GGML_CUDA_INDEXER_KEY=1             # one thread per key below 8 tokens

# drafts of the MTP block
export LLAMA_MTP_OUT_ROWS=1                # the block computes output rows only
export LLAMA_MTP_MERGE_CATCH_UP=1          # the tokens of the last step run together with the next draft
export LLAMA_MTP_HEAD_IDS=$here/nemochonk-draft-ids.txt # output rows of 32768 frequent tokens
export LLAMA_MTP_P_NEXT=0.95               # a further token only if the draft is this likely so far
export LLAMA_GRAPH_SLOTS=6                 # a graph for every batch size up to 6 tokens

export LLAMA_ROUTER_BF16=1                 # the F32 routers hold BF16 values, the GPUs get them as BF16

exec "${LLAMA:?}"/llama-server -m "${MODELS:?}"/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf \
    -c $context $batch -ngl 99 -sm tensor --fit off -lm dio -lzm off -t 4 -fa on -np 1 --jinja \
    -ot 'blk[.][0-9]+[.]ffn_(up_exps|down_exps|gate_inp)[.]weight=CPU' --cache-ram 6144 \
    --spec-type draft-mtp --spec-draft-n-max 3 "$@"
