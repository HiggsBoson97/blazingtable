# `blazingtable-studio` RPC & MCP Reference (v0.7.1)

Authoritative contract for the Studio Kernel surface. Every one of the **26** methods below is both a JSON-RPC method (`--rpc`/`--rpc-file`) and an MCP tool with the same name (`--mcp`); field names, required-ness, and error codes are identical on both surfaces. `blazingtable-studio --describe` prints this catalogue and the full 48-op canonical engine schema live from the running binary.

## 1. CLI Flags & Transport Framing

### Launch Flags
- `--store <dir>` — persistent document store directory (default `./studio-store`)
- `--metallib <path>` — override compiled Metal library path
- `--max-cached-sources <N>` — LRU cap on resident decoded RAW sources (`0` = unbounded; recommended `4` for multi-RAW shoots)
- `--cache-mb <MB>` — hard byte cap on resident decoded RAW cache in MiB (`0` = unbounded)
- `--mcp` — run stdio MCP server (newline-delimited JSON-RPC 2.0)
- `--rpc '<json>'` / `--rpc-file <path|->` — one-shot or streaming JSON-RPC 2.0
- `--describe` / `--version` / `--help`

### JSON-RPC over `--rpc` / `--rpc-file`
One request object per line; one response line per request, in one kernel session (state persists across lines).

```json
{"jsonrpc":"2.0","id":1,"method":"doc.get","params":{"doc":"d1","branch":"main"}}
```

- `id` may be a string or a number and is echoed verbatim; **omit `id` to send a notification and get no reply**.
- `params` is an object; `doc` defaults to `"default"`.
- `--rpc-file -` reads the request stream from stdin. A request line that is not a JSON object ⇒ `{"code":-32700,"message":"Parse error"}` (MCP surface) or `INVALID_PARAM` (kernel surface).

### MCP over `--mcp` (stdio, newline-delimited JSON-RPC 2.0)
| MCP method | Reply |
|---|---|
| `initialize` | `{"protocolVersion":"2025-06-18","capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"blazingtable-studio","version":"0.7.1"}}` |
| `notifications/initialized`, `notifications/cancelled` | no reply |
| `ping` | `{}` |
| `tools/list` | `{"tools":[{"name":…,"title":…,"description":…,"inputSchema":{"type":"object","properties":{…},"additionalProperties":false,"required":[…]}}]}` |
| `tools/call` | `{"content":[{"type":"text","text":"<result JSON>"}],"isError":false}` |

`tools/call` requires `params.name` (else `-32602 tools/call requires params.name`) and takes `params.arguments` (default `{}`). On a kernel error, `isError` is `true` and `content[0].text` is the **full JSON-RPC error envelope** (`{"jsonrpc":"2.0","id":…,"error":{…}}`) — parse `error.data.type`.

## 2. Method Catalogue (all 26)

`R` = required. Field types match `studio.describe`.

### `studio.describe` / `studio.status`
Fields: `doc` (string, optional, ignored). No `doc.open` needed.

`studio.status` → `{"version":"0.7.1","initialized":true,"store":"…","metallib":"…","gpu":"Apple M…","decode_count":N,"open_docs":N,"cached_sources":N,"cache_bytes":N,"cache_evictions":N,"max_cached_sources":N,"cache_mb":N,"metal_allocated_bytes":N,"methods":26,"docs":[<doc_json>]}`

`studio.describe` → `kernel`, `version`, `schema_source`, `store`, `metallib`, `gpu`, `ops` (all 48 canonical engine ops with params & mask support), `studio_ops` (`["studio_note"]`), `methods` (array of `{method, fields}`), `tools` (all 26 MCP tool definitions).

### `doc.open`
| Field | R | Type |
|---|---|---|
| `doc` | – | string (store directory name, `[A-Za-z0-9._:-]{1,128}`) |
| `path` | ✔ | string (RAW or RGB file) |
| `branch` | – | string |

→ `{"doc","source_hash","source_identity","cfa_ptr","decode_count","width","height","is_rgb_input","head_branch","head_commit","branches":[…]}`. Missing file ⇒ `DECODE_FAILED`. Re-opening an already-cached path does not re-decode.

### `doc.close`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |

→ `{"doc","closed":true,"released_source":bool,"cached_sources":N,"cache_bytes":N,"metal_allocated_bytes":N}`. Frees in-memory document state and releases unreferenced RAW buffers; commits/ledger on disk remain intact and can be re-opened later.

### `doc.get`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` / `commit` | – | string ref (default = current branch head) |

→ `{"doc","commit","graph":{"graph_hash","source":{…},"op_count","ops":[…]},"actor":{…},"message","timestamp","parents":[…],"source_hash","cfa_ptr","decode_count"}`.

### `doc.inspect`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` / `commit` | – | string ref (default = head) |
| `output` | – | object `{color_space, bit_depth, width, height, format, quality, roi?, icc_path?}` |

→ Optical & metadata inspection without writing a file: `width`, `height`, `bit_depth`, `exif` (`make`, `model`, `lens`, `iso`, `shutter`, `aperture`, `focal_mm`, `orientation`, `timestamp`, `capture_datetime`, `date_time_original`, `sensor`, `rawprepare`, `rawprepare_offset`, `active`, …), `metrics` (`p01`, `p05`, `p50`, `p95`, `p99`, `mean_luma`, `highlight_clip_pct`, `shadow_clip_pct`, `sharpness`, `noise_sigma`), `audit` (`nan_count`, `inf_count`), `pixels_sha256`, `graph_hash`, `op_count`.

An **unborn** document (opened, but no commit yet) is inspectable: the response carries `unborn:true`, `commit:""` and a `hint` describing the neutral baseline (explicit `flip` rows + 0 EV exposure + AgX) instead of failing. Nothing is committed or written. An explicitly named `branch` that does not exist, or an unknown commit hash, still returns `COMMIT_NOT_FOUND`.

### `doc.log`
Fields: `doc`, `branch`, `limit` (default `100`, newest first).
→ `{"doc","branch","entries":[{"seq","action","from","to","message","timestamp"}]}`.

### `doc.diff`
Fields: `doc`, `from` (R), `to` (R).
→ `{"from","to","from_graph","to_graph","identical":bool,"changed_ops":[…]}`.

### `branch.create` / `branch.list` / `branch.checkout` / `branch.delete`
- `branch.create`: `doc`, `name` (R, `[A-Za-z0-9._:-]{1,128}`, no `/`), `from` (default = current head) → `{"branch","head"}`
- `branch.list`: `doc` → `{"doc","head","branches":[{"name","head","current":bool}]}`
- `branch.checkout`: `doc`, `name` (R) → `{"doc","branch","head"}`
- `branch.delete`: `doc`, `name` (R) → `{"branch","deleted":true}` (refuses deleting checked-out branch with `INVALID_PARAM`)

### `grade.patch` (incremental edit — **preferred for slider tweaks**)
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` | – | string (default = checked-out branch) |
| `expect_head` | ✔ | string: current head commit, or `"*"` to force |
| `patches` | ✔ | array of `{action, op?, instance?, multi_name?, enabled?, params?, mask?, ops?}` |
| `actor` | – | object `{kind: human\|agent\|system, id, model}` |
| `message` / `timestamp` / `prompt` / `request_id` | – | string |

Supported `action` values:
- `set` — upsert/merge `params` (and optional `mask`/`enabled`/`multi_name`) onto `op` (and optional `instance`, default `0`), preserving all other ops and untouched parameters on that op
- `add_instance` — append a new multi-instance row for `op` (auto-assigning the next `instance` if omitted)
- `enable` / `disable` — toggle `enabled` on `op#instance` without dropping parameters
- `remove` — remove `op#instance` from the graph
- `replace_all` — replace the entire op list with `ops`

→ `{"doc","branch","commit","graph_hash","prev_commit","actor":{…},"changed_ops":[…],"ledger_seq","ledger_entry_hash","op_count"}`.

### `grade.apply` (**full-graph replacement** — overwrites all ops)
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` | – | string (default = checked-out branch) |
| `expect_head` | ✔ | string: current head commit, or `"*"` to force |
| `ops` | ✔ | array of `{op, enabled?, instance?, multi_name?, params?, mask?}` |
| `actor` | – | object `{kind: human\|agent\|system, id, model}` |
| `message` / `timestamp` / `prompt` / `request_id` | – | string |

**Warning:** `grade.apply` replaces the entire grade graph with `ops`. Use `grade.patch` when modifying an existing grade or imported `.xmp`.

→ `{"doc","branch","commit","graph_hash","prev_commit","actor":{…},"changed_ops":[…],"ledger_seq","ledger_entry_hash","op_count"}`.

### `grade.validate`
Fields: `doc`, `branch` / `commit`, `ops` (optional preview ops).
→ `{"valid","operable","lowers_to_pipeline","lowering_error","errors":[…],"xmp_lossless","lossy_constructs":[…],"op_count","graph_hash"}`.

### `grade.undo` / `grade.redo`
Fields: `doc`, `branch`. → `{"doc","branch","commit","action":"undo"|"redo"}`; empty history ⇒ `INVALID_PARAM`.

### `style.apply`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` | – | string |
| `expect_head` | ✔ | string (head commit or `"*"`) |
| `style` / `style_path` | ✔ | string (darktable style name or `.dtstyle` path) |
| `overwrite` | – | boolean (default `false` = merge over existing graph; `true` = replace graph) |
| `actor` / `message` / `timestamp` / `prompt` / `request_id` | – | provenance metadata |

→ Same commit/ledger shape as `grade.apply`. Missing style ⇒ `INVALID_PARAM`; stale head ⇒ `REVISION_CONFLICT`.

### `batch.apply`
| Field | R | Type |
|---|---|---|
| `path` | – | string (directory of RAWs) |
| `paths` | – | array of file paths (provide `path` or `paths`) |
| `out_dir` | ✔ | string (output directory; **refused if equal to any source RAW directory**) |
| `style` / `style_path` | – | string (`.dtstyle` name or path) |
| `ops` | – | array of ops to apply |
| `output` | – | `OutputSpec` object |
| `actor` / `message` / `timestamp` / `prompt` / `request_id` | – | provenance metadata |

→ `{"count","ok_count","fail_count","read_only_sources":true,"decode_count","cache_evictions","results":[{"path","ok","commit","graph_hash","output_path","error?"}]}`. Runs safely under the active LRU cache budget.

### `shoot.cull`
| Field | R | Type |
|---|---|---|
| `path` | ✔ | string (folder of RAW/image files) |
| `limit` | – | integer (`0` = all images) |

→ Read-only triage: `{"items":[{"path","ok","burst_id","cull_score","pick_flag","raw_sharpness","focus_sharpness","face_count","eyes_open","eyes_detected_count","eyes_closed_count","eye_closed_confidence","min_eye_aspect_ratio","mean_luma","clip_hi_pct","clip_lo_pct","dynamic_range_stops","suggested_ev","suggested_wb_r","suggested_wb_b","reject_reasons","suspect_reasons","cpu_ms","wall_ms","ms"}],"summary":{"picks","reviews","rejects"},"total_ms","ms_per_image","cpu_ms_total","read_only":true}`. Never writes sidecars or modifies source folders.

- `burst_id` groups frames captured <= 2.0 s apart (`burst_001`, `burst_002`, …), sorted by EXIF `DateTimeOriginal` with file-mtime/filename fallback. Burst siblings keep distinct scores and can be ranked inside a burst.
- `raw_sharpness` is the continuous RMS-Laplacian metric (never clamped to 100); `focus_sharpness` is its smooth 0–100 asymptotic map (sharp ≈ 65–95, soft ≈ 15–55). No-face frames use a weighted multi-ROI statistic (center + rule-of-thirds).
- `cpu_ms` is per-item `CLOCK_THREAD_CPUTIME_ID`, `wall_ms` is per-item elapsed wall time, and `ms` is the per-item work time (`cpu_ms` when available). `total_ms` is the batch wall time, `ms_per_image` is the mean per-item `ms`, and `cpu_ms_total` is the summed per-item CPU time.
- `eyes_detected_count` / `eyes_closed_count` / `eye_closed_confidence` expose Vision ANE eye telemetry. A single face with a majority of clearly closed eyes (EAR <= ~0.10) is a hard `reject` (`closed_eyes`); group faces and borderline single-face blinks become `pick_flag:"review"` with `suspect_reasons:["closed_eyes_suspect"]` and no score penalty.
- `reject_reasons` only lists hard rejects; `suspect_reasons` lists review-only cautions.

### `render`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` / `commit` | – | string ref (default = head) |
| `output` | – | object `{color_space, bit_depth, width, height, roi?, format, quality, icc_path?}` |
| `out_path` | – | string (default: `<store>/renders/<render_key[0:32]>.<ext>`) |
| `view` | – | object `{edr, zebras, soft_proof, soft_proof_profile, zoom}` — display-only, never persisted |
| `cache_only` | – | boolean (default `false`; forces `format:"none"`, no file written) |
| `include_metrics` | – | boolean (default `false`; attaches optical `metrics` matching `doc.inspect`) |

`output` defaults: `color_space` (`srgb`|`display-p3`|`adobe-rgb`|`rec2020`, default `srgb`), `bit_depth` (8|16, default `16`), `width`/`height` (`0` = full), `roi` = `[x0,y0,x1,y1]` normalized crop rectangle, `format` (`png`|`tiff`|`jpeg`|`heic`|`none`, default `png`), `quality` (1–100, default `95`), `icc_path`. Output files embed source EXIF metadata and the target ICC profile.

→ `{"doc","branch","commit","graph_hash","render_key","pixels_sha256","file_sha256","source_hash","output_path","width","height","bit_depth","roi":{…},"icc":{"embedded","path","color_space"},"timing_ms","gpu_ms","export_ms","dispatches","fused_ops","decode_count","cfa_ptr","view_display_only","opaque_ops":[…],"not_executed_ops":[…],"warnings":[…],"metrics":{…},"audit":{"nan_count","inf_count"}}`. `icc.embedded` is measured from the written container bytes (JPEG APP2 / PNG iCCP / TIFF tag 34675 / HEIC `colr prof`), not inferred from the requested color space; sRGB JPEG and 8/16-bit TIFF exports now carry a real sRGB ICC profile.

`opaque_ops` lists every verbatim `.xmp` pass-through row (baseline modules such as `demosaic`/`highlights`/`flip`, demoted-but-replayable rows such as `agx`/`lens`/`cacorrectrgb`, and genuinely unknown modules). All of them are executed natively except `not_executed_ops`, which is the only group that raises an `OPAQUE_PASSTHROUGH` warning — an empty `not_executed_ops` means nothing was silently skipped.

### `render.compare`
Fields: `doc`, `a` (R), `b` (R), `output`.
→ `{"a":{"ref","commit","render_key","pixels_sha256"},"b":{…},"identical":bool,"same_render_key":bool,"decode_count"}`. Never writes files.

### `ledger.list` / `ledger.verify`
- `ledger.list`: `doc`, `limit` (default `200`, newest first) → `{"doc","count","entries":[…]}`
- `ledger.verify`: `doc` → `{"doc","verified":bool,"entries":N,"tampered":bool,"first_bad_seq":-1,"error":""}`

### `xmp.import` / `xmp.export`
- `xmp.import`: `doc`, `path` (R), `branch` (new name created from HEAD), `actor`, `message`, `timestamp` → `{"doc","branch","commit","graph_hash","op_count","warnings":[{"code","operation","message"}]}`. Preserves multi-instance ops, full `toneequal` (72-byte v2), `diffuse` (60-byte), `agx` (144/152-byte), parametric-only masks (`blendif == 0`), and opaque modules with `XMP_OPAQUE_PASSTHROUGH` / `XMP_PARAMS_UNDECODABLE` warnings. Baseline modules (`demosaic`, `highlights`, `flip`, `rawprepare`, …) are reported as `XMP_BASELINE_PASSTHROUGH` and executed natively on `render`.
- `xmp.export`: `doc`, `branch`/`commit`, `path`, `allow_lossy` (default `false`), `dt_target` (default `"5.6"`) → `{"doc","commit","graph_hash","path","xmp_sha256","lossless":bool,"darktable_lossless":bool,"disabled_nodes":[…],"warnings":[…]}`. Refuses lossy graphs with `XMP_LOSSY_EXPORT` unless `allow_lossy:true`. `lossless` describes Blazingtable's own round-trip; `darktable_lossless` additionally requires stock darktable to reproduce the file (AI `blazingtable:*` ops report `false` via `DT_IGNORED_BLAZINGTABLE_ONLY`, and `allow_lossy` with an AI mask disables its consumer row, listed in `disabled_nodes`).

## 3. Error Surface

Every kernel error is `{"jsonrpc":"2.0","id":…,"error":{"code":<int>,"message":"<TYPE>: detail","data":{"type":"<TYPE>","hints":[…]}}}`. Branch on `error.data.type`.

| `data.type` | `code` | Raised by |
|---|---|---|
| `UNKNOWN_METHOD` | -32601 | unknown RPC method, unknown op in `ops`/`patches`, unknown MCP tool |
| `UNKNOWN_FIELD` | -32602 | unknown method field or unknown op parameter |
| `INVALID_PARAM` | -32602 | missing/mistyped arg, bad `output`/`roi`, illegal actor, empty undo/redo, deleting checked-out branch, missing `.dtstyle`, `batch.apply` `out_dir == source_dir`, unparsable `.xmp` |
| `REVISION_CONFLICT` | 40900 | `grade.apply`/`grade.patch`/`style.apply`/`xmp.import` with stale `expect_head` |
| `DOC_NOT_FOUND` | 40401 | per-doc method before `doc.open` in this session |
| `BRANCH_NOT_FOUND` | 40402 | unknown branch name in a ref, `branch.checkout`, `branch.delete` |
| `COMMIT_NOT_FOUND` | 40403 | unknown commit hash, unborn branch head, missing object |
| `XMP_LOSSY_EXPORT` | 42201 | `xmp.export` on a graph `.xmp` cannot represent losslessly |
| `DECODE_FAILED` | 42202 | `doc.open` on a missing/unsupported file |
| `EXPORT_FAILED` | 42203 | `render`/`xmp.export` cannot write output |
| `RENDER_FAILED` | 42204 | Metal pipeline / lowering failure at render time |
| `STORE_FAILURE` | 50001 | store I/O, `fsync`/rename failure, ledger append failure |
| `INTERNAL` | -32603 | kernel not initialized, unwired method |

## 4. Full Engine Op & Mask Vocabulary

The Studio Kernel derives its entire op and parameter schema directly from the central Blazingtable engine (`blazingtable-cli --print-schema` / `x-blazingtable-ops`) — **zero duplicate whitelists**:
- **48 canonical engine ops** covering RAW prep, geometry (`flip`, `crop`, `ashift`, `lens`, `cacorrectrgb`), tone & color (`exposure`, `temperature`, `channelmixerrgb`, `colorbalancergb`, `colorequal`, `toneequal`, `agx`, `sigmoid`, `filmicrgb`, `rgbcurve`, `rgblevels`, `basecurve`, `primaries`, `velvia`, `vibrance`, `monochrome`, `lut3d`, …), denoise & detail (`denoiseprofile`, `nlmeans`, `rawdenoise`, `hotpixels`, `diffuse`, `sharpen`, `hazeremoval`, `vignette`, `grain`, …), `rasterfile`, and Apple Silicon AI ops (`ai_raw_denoise`, `ai_denoise`, `ai_mask`, `ai_upscale`).
- **AI op semantics (`v0.7.2`):** `ai_raw_denoise` defaults to `strength 0.30` / `blend 0.70`, runs an ISO-adaptive Anscombe-VST Bayer denoise (sigma `0.0065·√(ISO/160)`, refined per 2×2 quad by `√(local signal)`, near-identity below ISO 400) with per-channel `black[]` lanes, and treats `blend` as part of the render-cache key so `grade.patch` on `blend` never returns stale pixels. `ai_denoise` defaults to `strength 0.65` / `detail_recovery 0.35` / `chroma_strength 0.85`; its EXIF ISO conditioning applies to RAW-origin sources only and chroma detail recovery is a bounded `0.5×` of `detail_recovery`. `ai_upscale` defaults to `scale 2` / `sharpness 0.0` and runs Apple hardware MetalFX in the scene-linear `...ColorProcessingModeHDR` contract. `--list-ai-models` (CLI) reports which backend actually executed, including `coreml_executed:false` where learned weights are not shipped.
- **Studio-only op:** `studio_note` (carries `text`; triggers `XMP_LOSSY_EXPORT` unless `allow_lossy:true`).
- **Masks & multi-instance:** Drawn, parametric (including parametric-only `blendif == 0`), raster, and AI masks are supported on all mask-capable ops; multi-instance ops (`exposure`, `colorbalancergb`, `toneequal`, `rasterfile`, etc.) preserve distinct `instance` indices and `multi_name`s across `grade.patch`, `render`, and `.xmp` round-trips.
- **Opaque pass-through:** Imported darktable modules outside the op catalog are stored as opaque pass-through nodes and re-exported byte-for-byte in `.xmp`. Baseline rows (`demosaic`, `highlights`, `flip`, `rawprepare`, …) and demoted-but-decodable rows (`agx`, `channelmixerrgb`, `lens`, `cacorrectrgb`, …) are still executed natively on `render`; only genuinely unexecutable rows (e.g. `spots`) are listed in `not_executed_ops` and raise `OPAQUE_PASSTHROUGH`. `style.apply` therefore applies its modules instead of looking broken.
- **Canonical masks:** `mask.parametric.feather` / `mask.parametric.blur` (darktable blendop v14 `feathering_radius` / `blur_radius`) are first-class and rendered by a GPU separable pass; `ai_mask` `export_png` writes a canonical 0–1 matte at `exif.rawprepare` dimensions in sensor orientation, with the detection matte normalized to peak `1.0` and opacity applied only by the consumer. A `rasterfile` re-import of that PNG therefore renders exactly as strongly as the direct AI mask.
- Inspect the live schema anytime with `blazingtable-studio --describe` (or `studio.describe`).

## 5. Failure Recovery Recipes

| Symptom | Recovery |
|---|---|
| `REVISION_CONFLICT` | `doc.get` (fresh head) → `doc.log`/`doc.diff` → retry `grade.patch`/`grade.apply`/`style.apply` with the new `expect_head` |
| `DOC_NOT_FOUND` | `doc.open` the source in **this** session first |
| `XMP_LOSSY_EXPORT` | `grade.validate` → remove listed `lossy_constructs`, or retry with `allow_lossy:true` |
| Memory growth on multi-RAW shoot | Launch with `--max-cached-sources 4` (or `--cache-mb <N>`), call `doc.close` when done with a frame, monitor `studio.status` |
| Pixels differ on `render.compare` | `doc.diff` the two refs; `graph_hash` equality is the ground truth |
| `ledger.verify` `verified:false` | Treat store as untrusted; `first_bad_seq` + `error` locate the tampered entry |
