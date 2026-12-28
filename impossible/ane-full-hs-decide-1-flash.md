# impossible/ — full-model CoreML/ANE conversion of `hindsight-ai/hs-decide-1-flash`

**Status:** closed, measured on Apple M4 (10-core CPU, 16 GB, macOS 26.5.1, arm64), stack
`torch 2.16.0`, `transformers 5.27.1`, `coremltools 9.0`, `mlx 0.33.0`, `mlx-vlm 0.8.6`.
Checkpoint `hindsight-ai/hs-decide-1-flash` tag `1127` (commit
`209dd164ddc8a203674cd15394a6aadb5896f960`, Apache-2.0), base `Qwen/Qwen3.5-0.8B`. Numbers are the
Step 0 spike measurements; the shipped backend is **MLX Q8 on the GPU** (`tools/decide_worker.py`,
`src/silicon/decisional_engine.mm`).

## What was tried, and what physically blocks it

### 1. TorchScript frontend — blocked on the hybrid backbone

A reference text-decoder wrapper with precomputed MRoPE `position_ids` and the classifier
readout matched the HF multimodal logits exactly (0.0 difference, fp32, T=539), so the blocker
is the converter, not the math.

* Stock rotary embedding: tracing succeeds (7.4 s, 3.0 GB graph, the 18 linear-attention layers
  unrolled), then `ct.convert` fails in
  `Qwen3_5TextRotaryEmbedding.recomposition_frequencies` in-place slice assignment:
  `ValueError: The update tensor should have shape [1, np.int32(539), np.int32(32)]. Got (1, 539, 11)`.
  That is coremltools `_internal_op_tensor_inplace_copy -> slice_update` refusing the interleaved
  MRoPE section write (`mrope_section [11, 11, 10]`, `partial_rotary_factor 0.25`).
* With precomputed `cos/sin` buffers (removing the MRoPE copy): tracing succeeds, the conversion
  reaches **10,158 ops** and then fails at the first GatedDeltaNet layer (`lm/0/linear_attn`):
  `ERROR converting 'int' op: TypeError: only 0-dimensional arrays can be converted to Python scalars`.
  The graph holds **204 `aten::Int`**, **144 `aten::copy_`**, **90 `aten::tensor_split`** and
  **78 `prim::NumToTensor`** nodes from `torch_chunk_gated_delta_rule`
  (`pad_size = (chunk_size - seq % chunk_size) % chunk_size` and per-chunk slice-updates), repeated
  across the **18 of 24** `linear_attention` layers (`full_attention_interval 4`). There is no
  CoreML MLProgram op for the chunked gated-delta recurrence.

### 2. torch.export frontend — blocked on GQA SDPA in coremltools 9.0

`torch.export` + `run_decompositions` converts the model but then fails on the decomposition fed to
coremltools: its SDPA lowering requires equal query and key/value head counts, and this backbone
is GQA with **8 query heads vs 2 KV heads** (`num_attention_heads 8`, `num_key_value_heads 2`,
`head_dim 256`). No MLProgram op covers the grouped SDPA case in coremltools 9.0.

### 3. ANE is slower even where it does work (the vision tower)

The vision tower (12 blocks, 768 hidden, patch 16, merge 2) does convert cleanly to an mlprogram
fp16 of **199.1 MB** (2.9 s convert, 4.2 s E5RT compile), and the ANE placement is genuine:
**MLComputePlan (CPU_AND_NE) puts 451 of 453 compute ops on the NeuralEngine**, 2 on CPU
(`ios18.reshape`, the conv patch-embed), 0 on GPU, estimated cost weight **ANE 0.949 / CPU 0.051**.

| Vision tower (512 px, 704 patches) | p50 | p95 |
|---|---|---|
| CoreML ANE (`CPU_AND_NE`) | **163.2 ms** | 178.3 ms |
| CoreML CPU only | 196.2 ms | 199.8 ms |
| MLX Q8 GPU | **82.9 ms** | — |
| MLX bf16 GPU | 84.3 ms | — |

ANE is **1.9x slower** than the MLX GPU for the same tower; the converted CoreML vision tower
matches torch fp32 at max abs 0.781, mean 0.0051, cosine 0.9984.

### 4. Hybrid ANE vision + MLX language is slower than pure MLX

Handing the tower to ANE and keeping the 24-layer backbone on the GPU costs **388 ms p50**
(197 ms ANE vision + 187 ms GPU language) against **250 ms** (bf16) / **280 ms** (Q8) for a single
pass of the whole multimodal graph on MLX. It is also strictly more machinery.

## Re-open condition

Re-open only when **all four** hold for a future coremltools release:

1. an MLProgram/ANE op exists for the **chunked gated-delta recurrence** (the linear-attention
   `chunk_gated_delta_rule` without `aten::Int` / in-place chunk slice-update, or an equivalent
   fused op), so the 18 `linear_attention` layers convert;
2. the converter handles **interleaved MRoPE** (`mrope_section [11, 11, 10]`) without the
   `slice_update` shape mismatch seen on `(1, 539, 11)` vs `(1, 539, 32)`;
3. `torch.export` + coremltools decompose **GQA SDPA with 8 query heads to 2 KV heads** (or an
   equivalent pattern rewrite is available); and
4. the ANE vision tower drops below the measured MLX GPU **82.9 ms** p50 at 512 px — today it is
   163.2 ms, so even a complete conversion would still lose to MLX on the tower.

Until then the contract stays: `hs-decide-1-flash` runs as MLX Q8 in a resident helper
(`tools/decide_worker.py`), one forward pass, zero generated tokens, `[MODEL_NOT_INSTALLED]`
(exit 4) when the verified bundle or the MLX runtime is missing — never a Vision, MetalFX,
text-only or non-neural fallback.
