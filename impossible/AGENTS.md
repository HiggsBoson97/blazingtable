# impossible/ — living walls index

Measured, closed approaches: paths that were tried on real hardware, blocked by a physical or
converter limit, and recorded so no later package re-opens them by accident. Link the record; never
paste its raw measurements into an issue, prompt or review — the trigger column is what a lead or
`wall_selector` needs to decide whether a wall applies.

| Record | Wall | Trigger condition (when the wall applies) |
|---|---|---|
| `ane-full-hs-decide-1-flash.md` | Full-model CoreML/ANE conversion of `hs-decide-1-flash`. coremltools 9.0 refuses the chunked gated-delta recurrence (`aten::Int` / in-place chunk slice-update across the 18 of 24 linear-attention layers) and the interleaved MRoPE `slice_update` (`[1, 539, 11]` vs `[1, 539, 32]`); and where ANE does work, the converted vision tower runs **1.9x slower** than MLX Q8 GPU (`163.2 ms` vs `82.9 ms` p50 at 512 px), so hybrid ANE vision + MLX language costs `388 ms` against `250–280 ms` pure MLX. | Any proposal to run `hs-decide-1-flash` (whole graph or just its vision tower) on CoreML/ANE, or any release claim of an ANE residency for that model. Re-open only when all four numbered conditions in the record hold. |

## Rules for this folder

- **One record per wall.** The filename names the blocked path; the file opens with
  `# impossible/ — <what was attempted>`, then Status (closed, with the measured hardware and
  software stack), the numbered blockers with their numbers, and a `## Re-open condition` list.
- **Re-open only when every numbered condition holds** for the same hardware, measured fresh. Append
  the new numbers to the record; never delete the old measurement that closed it.
- **A wall never changes the shipped contract.** Missing weights or an unavailable backend fail
  loudly with `[MODEL_NOT_INSTALLED]` (exit `4`) — never a Vision, MetalFX, text-only or
  non-neural fallback.
- **Keep this folder to walls.** Trigger conditions and index rows live here; optimization logs and
  per-package numbers belong in `session-recap.md`.
