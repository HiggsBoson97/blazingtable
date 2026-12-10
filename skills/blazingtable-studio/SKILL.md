---
name: blazingtable-studio
description: "Use when driving the Blazingtable Studio Kernel headlessly — persistent MCP sessions (blazingtable-studio --mcp) or scripted JSON-RPC (--rpc/--rpc-file) for full-engine non-destructive grading (all 48 ops + masks), incremental patching, shoot culling, optical inspection, styles, batch apply, branch/commit history, expect_head CAS commits, render comparison, the AI Edit Ledger, and .xmp import/export."
---

# Blazingtable Studio Kernel (`blazingtable-studio` v0.7.1)

One binary, three surfaces, one kernel: a Metal 4 FP32 render engine with 100% full-engine op & mask coverage (all 48 canonical engine ops derived directly from `blazingtable-cli --print-schema` plus `studio_note`) and a content-addressed, file-backed document store (commits, branches, reflog, hash-chained AI Edit Ledger). All **26** RPC methods are also MCP tools with identical names and schemas.

## When to Use

- An agent needs a **long-lived, in-process session** driving an entire shoot end-to-end (culling, inspecting, grading, patching, styles, batch export, `.xmp` round-trips) with bounded memory → `blazingtable-studio --mcp` (stdio MCP).
- A script needs **one-shot or newline-batched JSON-RPC** → `--rpc '<json>'` / `--rpc-file <path|->`.
- Standalone CLI drop-in for `darktable-cli` → use `blazingtable-cli` (shares the exact same 48-op engine and `.xmp` codec).

## Quickstart

```bash
blazingtable-studio --version                     # blazingtable-studio 0.7.1
blazingtable-studio --describe                    # kernel descriptor + all 26 MCP tools & 48 engine ops (JSON)
blazingtable-studio --store ./studio-store --rpc '{"jsonrpc":"2.0","id":1,"method":"studio.status"}'
blazingtable-studio --store ./studio-store --max-cached-sources 4 --mcp
```

MCP client config: command `blazingtable-studio`, args `["--mcp","--store","<dir>","--max-cached-sources","4"]` (default store `./studio-store`; `--max-cached-sources <N>` caps resident decoded RAWs in the LRU cache, `--cache-mb <MB>` sets a byte cap; add `--metallib <path>` only to override the Metal library).

`--rpc-file -` reads the request stream from stdin; each request line carrying an `id` gets exactly one response line, all in one kernel session.

**Done when**: `studio.status` returns `{"initialized":true,...}` with bounded `cached_sources` / `cache_bytes` / `metal_allocated_bytes`.

## Critical Rule: `grade.apply` vs `grade.patch`

- **`grade.apply` REPLACES the entire grade graph** with the `ops` array you pass. Any op not listed in `ops` is removed! Use `grade.apply` only for initial grading or intentional full-graph replacement.
- **`grade.patch` EDITS the existing graph incrementally** (`set`, `add_instance`, `enable`, `disable`, `remove`, `replace_all`), preserving all untouched ops, masks, multi-instance rows, and opaque `.xmp` pass-through modules. **Always use `grade.patch` when tweaking one or a few sliders on an existing grade or imported `.xmp`.**

## Core Workflow (26 Tools)

| Goal | Methods | Notes |
|---|---|---|
| Triage a shoot | `shoot.cull` | Read-only folder burst grouping + focus/exposure scoring; never mutates RAW folders |
| Open, inspect & close | `doc.open`, `doc.inspect`, `doc.get`, `doc.close`, `studio.status` | `doc.open` shares a bounded LRU cache; `doc.inspect` returns histogram percentiles, clip %, focus/noise metrics, EXIF/ICC; `doc.close` frees resident buffers while keeping store commits intact |
| Edit & patch | `grade.patch`, `grade.apply`, `grade.validate`, `style.apply` | Prefer `grade.patch` for incremental edits; `grade.apply` replaces the full graph; `style.apply` applies a `.dtstyle` (merge or `overwrite:true`). All mutating calls require `expect_head` CAS (`"*"` to force) |
| Batch propagate | `batch.apply` | Applies `style` and/or `ops` across multiple RAW paths into `out_dir` (never the source dir) under the bounded LRU cache |
| Branch & history | `branch.create` / `list` / `checkout` / `delete`, `doc.log`, `doc.diff`, `grade.undo`, `grade.redo` | Zero-copy branches; reflog-backed undo/redo |
| Render & compare | `render`, `render.compare` | Embeds source EXIF + target ICC profile; supports `output.roi: [x0,y0,x1,y1]` crop and `include_metrics:true`; `render.compare` is bit-exact on `pixels_sha256` |
| AI Edit Ledger | `ledger.list`, `ledger.verify` | Hash-chained provenance: `actor`, `prompt`, `changed_ops`, `render_key` |
| `.xmp` boundary | `xmp.import`, `xmp.export` | Full darktable 5.6/5.7 bidirectional round-trip; preserves opaque modules losslessly (`XMP_OPAQUE_PASSTHROUGH`) and executes the decodable ones natively; refuses `studio_note` / lossy graphs with `XMP_LOSSY_EXPORT` unless `allow_lossy:true`; reports `darktable_lossless` + `disabled_nodes` for `blazingtable:*`-only ops |

Typical agent loop: `shoot.cull` → `doc.open` → `doc.inspect` → `grade.patch {expect_head}` (or `style.apply`) → `render {include_metrics:true}` → `xmp.export` → `doc.close`.

## Invariants & Failure Handling

- **`doc` is a store directory name.** Keep it to `[A-Za-z0-9._:-]` (max 128 chars) — never `/`, `\`, `..`, or an absolute path. Default is `default`; per-doc methods fail with `DOC_NOT_FOUND` until `doc.open` runs in this session.
- **Bounded Unified Memory.** Use `--max-cached-sources` (and/or `--cache-mb`) and call `doc.close` when finished with a frame in large shoots; `studio.status` reports `cached_sources`, `cache_bytes`, `cache_evictions`, and `metal_allocated_bytes`.
- **`REVISION_CONFLICT` = stale head.** Re-read with `doc.get`, inspect with `doc.log` / `doc.diff`, then retry with the fresh head. Nothing is written on conflict.
- **AI provenance is mandatory.** `actor: {kind: human|agent|system, id, model}`; `kind:"agent"` without `model` is `INVALID_PARAM`. Unknown fields are `UNKNOWN_FIELD`; unknown ops are `UNKNOWN_METHOD`.
- **Opaque `.xmp` modules.** Rows outside the op catalog are imported as opaque pass-through nodes and re-exported byte-for-byte. Baseline (`demosaic`, `highlights`, `flip`, `rawprepare`, …) and demoted-but-decodable (`agx`, `channelmixerrgb`, `lens`, `cacorrectrgb`, …) rows still run natively on `render`; only genuinely unexecutable rows (e.g. `spots`) appear in `not_executed_ops` and raise `OPAQUE_PASSTHROUGH`.
- **`ViewOptions` never leak.** `view` (`edr`, `zebras`, `soft_proof`, `soft_proof_profile`) affects only the display render — `render_key`, `pixels_sha256`, `graph_hash`, and written files are unchanged.
- **RAW sources are read-only.** The kernel only ever reads source RAWs; `batch.apply` refuses `out_dir` equal to a source directory.
- **`XMP_LOSSY_EXPORT` is a refusal, not a warning.** Narrow the graph (see `grade.validate.lossy_constructs`) or opt in with `allow_lossy:true`; nothing is written on refusal.
- **Unborn documents are inspectable.** `doc.open` names a branch but lands no commit; `doc.inspect` then returns `unborn:true` plus the neutral baseline metrics and a `hint` — no junk commit is needed and nothing is written. Unknown branch names / commit hashes stay `COMMIT_NOT_FOUND`.
- Exit codes: `0` = request(s) answered (RPC-level errors are still `0` — read `error`), `2` = bad usage / no request found, `1` = kernel or file init failure.

## References

- `references/rpc-and-mcp.md` — load when you need exact parameter names, required fields, request/response payloads for all 26 methods, MCP `tools/list`/`tools/call` framing, full 48-op + mask schema notes, or the structured error-code table.
