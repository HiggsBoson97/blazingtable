---
name: blazingtable-studio
description: "Use when driving the Blazingtable Studio Kernel headlessly — persistent MCP sessions (blazingtable-studio --mcp) or scripted JSON-RPC (--rpc/--rpc-file) for non-destructive grading, branch/commit history, expect_head CAS commits, render comparison, the AI Edit Ledger, and .xmp import/export."
---

# Blazingtable Studio Kernel (`blazingtable-studio` v0.7.1)

One binary, three surfaces, one kernel: a Metal 4 FP32 render engine with a content-addressed, file-backed document store (commits, branches, reflog, hash-chained AI Edit Ledger). Every RPC method is also an MCP tool with an identical name.

## When to Use

- An agent needs a **long-lived, in-process session** holding decoded RAWs and branches open → `blazingtable-studio --mcp` (stdio MCP).
- A script needs **one-shot or newline-batched JSON-RPC** → `--rpc '<json>'` / `--rpc-file <path|->`.
- Bulk export, `.xmp` replay, styles, AI masking/denoise/upscale of files on disk → use `blazingtable-cli` (drop-in `darktable-cli`), not the Studio Kernel.

## Quickstart

```bash
blazingtable-studio --version                     # blazingtable-studio 0.7.1
blazingtable-studio --describe                    # kernel descriptor + full MCP tool catalogue (JSON)
blazingtable-studio --store ./studio-store --rpc '{"jsonrpc":"2.0","id":1,"method":"studio.status"}'
blazingtable-studio --store ./studio-store --mcp   # MCP server on stdio, newline-delimited JSON-RPC 2.0
```

MCP client config: command `blazingtable-studio`, args `["--mcp","--store","<dir>"]` (default store `./studio-store`; add `--metallib <path>` only to override the Metal library).

`--rpc-file -` reads the request stream from stdin; each request line carrying an `id` gets exactly one response line, all in one kernel session.

**Done when**: `studio.status` returns `{"initialized":true,...}` and `decode_count` is stable across repeated work on the same source (one decode per source per session).

## Core Workflow

| Goal | Methods | Notes |
|---|---|---|
| Open & inspect | `doc.open` → `doc.get`, `studio.status` | `doc.open` decodes once into a shared zero-copy cache; reopen the same `path` to resume a session |
| Branch & commit | `branch.create` / `branch.list` / `branch.checkout` / `branch.delete`, `grade.apply` | `grade.apply` requires `expect_head` (CAS); pass `"*"` to force |
| Validate before commit | `grade.validate` | Reports `lowers_to_pipeline`, `xmp_lossless`, `lossy_constructs` |
| History | `doc.log`, `doc.diff`, `grade.undo`, `grade.redo` | Reflog-backed; diff reports `identical`, `changed_ops` |
| Render & compare | `render`, `render.compare` | Compare is bit-exact on `pixels_sha256`; never writes files |
| AI Edit Ledger | `ledger.list`, `ledger.verify` | Hash-chained provenance: `actor`, `prompt`, `changed_ops`, `render_key` |
| `.xmp` boundary | `xmp.import`, `xmp.export` | Export refuses lossy graphs with `XMP_LOSSY_EXPORT` unless `allow_lossy:true` |

Typical agent loop: `doc.open` → `grade.validate` → `grade.apply {expect_head}` → `render {cache_only:true}` → `render.compare` against the parent → `xmp.export`.

## Invariants & Failure Handling

- **`doc` is a store directory name.** Keep it to `[A-Za-z0-9._:-]` — never `/`, `\`, `..`, or an absolute path. Default is `default`; every method except `studio.describe`/`studio.status`/`doc.open` fails with `DOC_NOT_FOUND` until `doc.open` ran in this session.
- **`REVISION_CONFLICT` = stale head.** Re-read with `doc.get`, inspect with `doc.log` / `doc.diff`, then retry `grade.apply` with the fresh head. Nothing is written on conflict.
- **AI provenance is mandatory.** `actor: {kind: human|agent|system, id, model}`; `kind:"agent"` without `model` is `INVALID_PARAM`. Unknown fields are `UNKNOWN_FIELD` (never silently dropped); unknown ops are `UNKNOWN_METHOD`.
- **`ViewOptions` never leak.** `view` (`edr`, `zebras`, `soft_proof`, `soft_proof_profile`) affects only the drawable/display render — `render_key`, `pixels_sha256`, `graph_hash` and written files are unchanged.
- **RAW sources are read-only.** The kernel only ever reads `path`; grades live in the store, never in the source file.
- **`XMP_LOSSY_EXPORT` is a refusal, not a warning.** Narrow the graph (see `grade.validate.lossy_constructs`) or opt in with `allow_lossy:true`; nothing is written on refusal.
- Exit codes: `0` = request(s) answered (RPC-level errors are still `0` — read `error`), `2` = bad usage / no request found, `1` = kernel or file init failure.

## References

- `references/rpc-and-mcp.md` — load when you need exact parameter names, required fields, request/response payloads for all 20 methods, MCP `tools/list`/`tools/call` framing, op and output schemas, or the structured error-code table.
