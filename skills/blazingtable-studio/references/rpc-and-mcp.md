# `blazingtable-studio` RPC & MCP Reference (v0.7.1)

Authoritative contract for the Studio Kernel surface. Every one of the 20 methods below is both a JSON-RPC method (`--rpc`/`--rpc-file`) and an MCP tool with the same name (`--mcp`); field names, required-ness and error codes are identical on both surfaces. `blazingtable-studio --describe` prints this catalogue live from the running binary.

## 1. Transport Framing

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

`tools/call` requires `params.name` (else `-32602 tools/call requires params.name`) and takes `params.arguments` (default `{}`). The tool reply unwraps the kernel's `result`; on a kernel error, `isError` is `true` and `content[0].text` is the **full JSON-RPC error envelope** (`{"jsonrpc":"2.0","id":…,"error":{…}}`) — parse `error.data.type`, not the top level.

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call",
 "params":{"name":"grade.apply","arguments":{"doc":"d1","expect_head":"*","ops":[{"op":"exposure","params":{"exposure":0.5}}],"actor":{"kind":"human","id":"me"}}}}
```

## 2. Method Catalogue (all 20)

`R` = required. Field types are the ones declared in `studio.describe`.

### `studio.describe` / `studio.status`
Fields: `doc` (string, optional, ignored). No `doc.open` needed.

```json
{"jsonrpc":"2.0","id":1,"method":"studio.status"}
```
→ `result`: `{"version":"0.7.1","initialized":true,"store":"…","metallib":"…","gpu":"Apple M…","decode_count":1,"open_docs":1,"methods":20,"docs":[<doc_json>]}`

`studio.describe` returns `kernel`, `version`, `store`, `metallib`, `gpu`, `methods` (each `{method, fields{field:type}}`), `tools` (full MCP tool catalogue).

### `doc.open`
| Field | R | Type |
|---|---|---|
| `doc` | – | string (store directory name) |
| `path` | ✔ | string (RAW or RGB file) |
| `branch` | – | string (accepted; the branch is chosen by the store's HEAD) |

```json
{"jsonrpc":"2.0","id":1,"method":"doc.open","params":{"doc":"d1","path":"/data/shoot/frame.dng"}}
```
→ `result` (`doc_json`): `{"doc","source_hash","source_identity","cfa_ptr","decode_count","width","height","is_rgb_input","head_branch","head_commit","branches":[…]}`
Missing file ⇒ `DECODE_FAILED`. Re-opening the same path in the same session does **not** re-decode (`decode_count` unchanged, identical `cfa_ptr`).

### `doc.get`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` / `commit` | – | string (branch name, 64-hex commit, `HEAD` or `@`; default = current branch head) |

→ `{"doc","commit","graph":{"graph_hash","source":{"kind","identity","width","height","exif_orientation","camera_make","camera_model"},"op_count","ops":[<edit-spec ops>]},"actor":{"kind","id","model"},"message","timestamp","parents":[...],"source_hash","cfa_ptr","decode_count"}`
Unborn branch ⇒ `COMMIT_NOT_FOUND`; unknown name ⇒ `BRANCH_NOT_FOUND`.

### `doc.log`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` | – | string (default = checked-out branch) |
| `limit` | – | integer (default `100`, newest first) |

→ `{"doc","branch","entries":[{"seq","action","from","to","message","timestamp"}]}`; `action ∈ commit|checkout|branch.create|branch.delete|undo|redo`.

### `doc.diff`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `from` | ✔ | string (ref) |
| `to` | ✔ | string (ref) |

→ `{"from","to","from_graph","to_graph","identical":bool,"changed_ops":["temperature","exposure"]}`

### `branch.create`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `name` | ✔ | string, `[A-Za-z0-9._-]`, no `/` |
| `from` | – | string ref (default = current head) |

→ `{"branch":"experiment","head":"<commit>"}`. No pixel work, no re-decode.

### `branch.list`
Fields: `doc`. → `{"doc","head":"main","branches":[{"name","head","current":bool}]}`

### `branch.checkout`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `name` | ✔ | string |

→ `{"doc","branch","head"}`; missing branch ⇒ `BRANCH_NOT_FOUND`.

### `branch.delete`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `name` | ✔ | string |

→ `{"branch","deleted":true}`. Deleting the **checked-out** branch is refused with `INVALID_PARAM` (`hint: check out another branch first`).

### `grade.apply` (commit with CAS + ledger provenance)
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` | – | string (default = checked-out branch) |
| `expect_head` | ✔ | string: current head commit, or `"*"` to force (dangerous) |
| `ops` | ✔ | array of `{op, enabled?, instance?, multi_name?, params?, …}` |
| `actor` | – | object `{kind: human\|agent\|system, id, model}` (default `{kind:"human", id:"", model:""}`) |
| `message` | – | string (default `"grade.apply"`) |
| `timestamp` | – | string (default = now, ISO-8601 UTC) |
| `prompt` | – | string (stored on the ledger entry) |
| `request_id` | – | string (accepted) |

```json
{"jsonrpc":"2.0","id":4,"method":"grade.apply","params":{"doc":"d1","branch":"main",
 "expect_head":"*","ops":[{"op":"temperature","params":{"red":1.35,"green":1.0,"blue":0.8}},
 {"op":"exposure","params":{"exposure":-0.4}}],
 "actor":{"kind":"agent","id":"session-1","model":"claude-opus-4"},
 "message":"cooler look","prompt":"make it cooler"}}
```
→ `{"doc","branch","commit","graph_hash","prev_commit","actor{…},"changed_ops":[…],"ledger_seq","ledger_entry_hash","op_count"}`

Rejections: stale head ⇒ `REVISION_CONFLICT` (nothing written); `actor` not an object ⇒ `INVALID_PARAM`; `kind:"agent"` without `model` ⇒ `INVALID_PARAM`; unknown op ⇒ `UNKNOWN_METHOD`; unknown op/params field ⇒ `UNKNOWN_FIELD`.

### `grade.validate`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` / `commit` | – | string ref (default = head) |
| `ops` | – | array (validates `base ∪ ops` without committing) |

→ `{"valid","operable","lowers_to_pipeline","lowering_error","xmp_lossless","lossy_constructs":["studio_note"],"op_count","graph_hash"}`

`xmp_lossless:false` plus the offending ops in `lossy_constructs` is the pre-flight check for `xmp.export`. `lowering_error` explains any `lowers_to_pipeline:false`.

### `grade.undo` / `grade.redo`
Fields: `doc`, `branch`. → `{"doc","branch","commit","action":"undo"|"redo"}`; empty history ⇒ `INVALID_PARAM` (`nothing to undo/redo on this branch`).

### `render`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` / `commit` | – | string ref (default = head) |
| `output` | – | object (see below) |
| `out_path` | – | string (default: derived from `output.format`) |
| `view` | – | object `{edr,zebras,soft_proof,soft_proof_profile}` — display-only, never persisted (`zoom` accepted and ignored) |
| `cache_only` | – | boolean (default `false`; forces `format:"none"`, no file written) |

`output` object (defaults from `OutputSpec`): `color_space` (`srgb`|`display-p3`|`adobe-rgb`|`rec2020`, default `srgb`), `bit_depth` (8|16, default `16`), `width`/`height` (`0` = full resolution), `roi` = `[x0,y0,x1,y1]`, `format` (`png`|`tiff`|`jpeg`|`heic`|`none`, default `png`), `quality` (1–100, default `95`), `icc_path`. With `out_path` omitted the file lands in `<store>/renders/<render_key[0:32]>.<ext>`; the on-disk extension is authoritative for the encoder.

```json
{"jsonrpc":"2.0","id":5,"method":"render","params":{"doc":"d1","branch":"main",
 "out_path":"/data/out/look.png","output":{"format":"png","bit_depth":16,"width":1600}}}
```
→ `{"doc","branch","commit","graph_hash","render_key","pixels_sha256","file_sha256","source_hash","output_path","width","height","bit_depth","timing_ms","gpu_ms","export_ms","dispatches","fused_ops","decode_count","cfa_ptr","view_display_only","audit":{"nan_count","inf_count"}}`

**Done when**: `pixels_sha256` is non-empty and `audit.nan_count`/`inf_count` are `0`. Bad `output` ⇒ `INVALID_PARAM`; GPU failure ⇒ `RENDER_FAILED`; unwritable path ⇒ `EXPORT_FAILED`.

### `render.compare`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `a` | ✔ | string ref (branch, `HEAD`, or commit hash) |
| `b` | ✔ | string ref |
| `output` | – | object (no file is ever written) |

→ `{"a":{"ref","commit","render_key","pixels_sha256"},"b":{…},"identical":bool,"same_render_key":bool,"decode_count"}`
`identical` is a strict `pixels_sha256` equality; `decode_count` stays `1` for one source.

### `ledger.list`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `limit` | – | integer (default `200`, newest first) |

→ `{"doc","count","entries":[{"seq","entry_hash","prev_entry_hash","commit","parent_commit","branch","actor":{…},"message","changed_ops":[…],"render_key","timestamp","prompt"}]}` (`prompt` is `null` when absent). Each entry's `prev_entry_hash` must equal the previous entry's `entry_hash`.

### `ledger.verify`
Fields: `doc`. → `{"doc","verified":bool,"entries":N,"tampered":bool,"first_bad_seq":-1,"error":""}`
`verified:false` ⇒ `tampered:true`, `first_bad_seq` = first broken link, `error` explains it.

### `xmp.import`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `path` | ✔ | string (`.xmp` sidecar) |
| `branch` | – | string (default = checked-out branch; **a new name is created from HEAD**) |
| `actor` | – | object (default `{system,"xmp.import",""}`) |
| `message` | – | string (default `"xmp.import"`) |
| `timestamp` | – | string |

→ `{"doc","branch","commit","graph_hash","op_count","warnings":[{"code","operation","message"}]}`
Missing file or unparsable sidecar ⇒ `INVALID_PARAM`. Re-exporting an imported commit is byte-idempotent.

### `xmp.export`
| Field | R | Type |
|---|---|---|
| `doc` | – | string |
| `branch` / `commit` | – | string ref (default = head) |
| `path` | – | string (write the `.xmp`; omit for the XML hash only) |
| `allow_lossy` | – | boolean (default `false`) |
| `dt_target` | – | string (default `"5.6"`) |

→ `{"doc","commit","graph_hash","path","xmp_sha256","lossless":bool,"warnings":[{"code","operation","message"}]}`

Refusal shape when the graph cannot be expressed losslessly and `allow_lossy` is not set (nothing is written):

```json
{"jsonrpc":"2.0","id":9,"error":{"code":42201,"message":"…",
 "data":{"type":"XMP_LOSSY_EXPORT","lossy_constructs":["studio_note"],
 "hints":["export with allow_lossy:true, or drop the studio-only nodes or pass allow_lossy:true to drop them"]}}}
```

## 3. Error Surface

Every kernel error is `{"jsonrpc":"2.0","id":…,"error":{"code":<int>,"message":"<TYPE>: detail","data":{"type":"<TYPE>","hints":[…]}}}`. Branch on `error.data.type`.

| `data.type` | `code` | Raised by |
|---|---|---|
| `UNKNOWN_METHOD` | -32601 | unknown RPC method, unknown op in `ops`, `tools/call` tool name unknown |
| `UNKNOWN_FIELD` | -32602 | a field the method does not accept, or an unknown op param |
| `INVALID_PARAM` | -32602 | missing/mistyped arg, bad `output`, illegal actor, empty undo/redo, deleting checked-out branch, unparsable `.xmp`, bad request body |
| `REVISION_CONFLICT` | 40900 | `grade.apply`/`xmp.import` with a stale `expect_head` |
| `DOC_NOT_FOUND` | 40401 | any method before `doc.open` in this session |
| `BRANCH_NOT_FOUND` | 40402 | unknown branch name in a ref, `branch.checkout`, `branch.delete` |
| `COMMIT_NOT_FOUND` | 40403 | unknown commit hash, unborn branch head, missing object |
| `XMP_LOSSY_EXPORT` | 42201 | `xmp.export` on a graph `.xmp` cannot represent |
| `DECODE_FAILED` | 42202 | `doc.open` on a missing/unsupported file |
| `EXPORT_FAILED` | 42203 | `render`/`xmp.export` cannot write the output |
| `RENDER_FAILED` | 42204 | Metal pipeline / lowering failure at render time |
| `STORE_FAILURE` | 50001 | store I/O, `fsync`/rename failure, ledger append failure |
| `INTERNAL` | -32603 | kernel not initialized, unwired method |

`--mcp` also emits transport-level `-32700 Parse error` for non-JSON lines and `-32602 tools/call requires params.name`.

## 4. Op Vocabulary (`grade.apply.ops`)

Accepted `op` values: `flip`, `crop`, `temperature`, `channelmixerrgb`, `colorequal`, `toneequal`, `agx`, `sigmoid`, `filmicrgb`, `sharpen`, `diffuse`, `vignette`, `hazeremoval`, `lut3d`, `colorbalancergb`, `exposure`, `studio_note`. Multi-instance ops: `exposure`, `colorbalancergb`, `rasterfile`. `studio_note` carries `text` and is the canonical studio-only (non-`.xmp`) op. Unlisted ops ⇒ `UNKNOWN_METHOD`; per-op param names come from `studio.describe` (`methods[].fields`).

## 5. Failure Recovery Recipes

| Symptom | Recovery |
|---|---|
| `REVISION_CONFLICT` | `doc.get` (fresh head) → `doc.log`/`doc.diff` to see who moved it → `grade.apply` with the new `expect_head` |
| `DOC_NOT_FOUND` | `doc.open` the source in **this** session first (sessions do not share in-memory docs, only the store) |
| `XMP_LOSSY_EXPORT` | `grade.validate` → remove/exclude the listed `lossy_constructs`, or retry with `allow_lossy:true` |
| Pixels differ on `render.compare` | `doc.diff` the two refs; `graph_hash` equality is the ground truth |
| `ledger.verify` `verified:false` | Treat the store as untrusted; `first_bad_seq` + `error` locate the tampered entry |
