# Data

The power limit is 53 W per GPU unless a file says 45 W. Speeds are tokens per second. In `models.csv` and `nemochonk-*.csv` they come from the server.

| File | Content |
|---|---|
| `models.csv` | `bench/bench.py bench/models.json`: upstream `e251ff1` (`stock-*`) and the patched build (`m10`), four prompts per model |
| `nemochonk-steps.csv` | `bench/bench.py --conversation 10 --corpus llama.cpp/src/llama-context.cpp bench/nemochonk-steps.json`. Steps 2 to 8 ran on the patches of commit `66505c5`, steps 9 and 10 on those of `639ce56`, step 11 on those of `49eab94`, steps 12 and 13 on the current ones |
| `nemochonk-depth.csv` | the same conversation with 17 turns, upstream and patched build |
| `nemochonk-long.csv` | 28000 characters per turn, contexts of 128k and 256k tokens, patched build |
| `qwen4-depth.csv` | the conversation with 15 turns for Qwen4, with and without `GGML_CUDA_FATTN_TILE_SPARSE_RATIO=4` |
| `mmvq-shape.csv`, `quant-types.csv` | launch shape of the matrix-vector kernel, one GPU, 45 W |
| `allreduce.csv` | time of one reduction over four GPUs |
| `hot-set.csv`, `hot-policies.csv` | expert placement and replacement policies |
| `prompt-path.csv`, `indexer.csv` | prompt speed after each change, indexer kernels |
| `draft-step.csv` | time of a verification step by draft length |
| `step-time.csv` | time of a generation step after each change of sections 9 and 10 |
| `load-width.csv` | cost of read-only loads by width |
| `logs/` | server log of the last run of each configuration, paths replaced |

In `models.csv` generation speed is the three answers of 512 tokens (`gen`, `edit`, `tests`), prompt speed the text of about 4000 tokens (`long`). The Coder390 file with its MTP head runs out of GPU memory in the upstream layer split at this context, so that run has no rows.
