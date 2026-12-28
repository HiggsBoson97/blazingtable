#!/usr/bin/env python3
"""P21 Wave 2 Track A gate — real CLI behaviour of the built `blazingtable` binary.

Every assertion runs the shipped binary (no C++ driver, no mocked engine):

  * `cull --help` and the legacy `cull <dir> --json` report keys stay intact;
  * `--strictness lenient|moderate|strict|extreme` moves picks monotonically and an
    invalid value exits `2`;
  * `--cull-to-target 10` selects fewer frames than `60` and `5`/`61`/`abc` exit `2`;
  * `--crop-suggest` yields 3-5 candidates per frame, each rect inside [0,1];
  * `--auto-triggers` and `--style-suggest` emit their plans;
  * `cull --json` carries the additive `pipeline` throughput block and repeats
    byte-identically once the wall-clock fields are dropped;
  * `cull --sidecar xmp --write-sidecars <dir>` writes `<filename>.xmp` (never
  `<stem>.xmp`), keeps a rejected frame at the XMP reject convention, and fails
  loudly with `"ok": false` + `XMP_WRITE_FAILED` when the output cannot be written
  or two frames would collide on one sidecar filename;
  * `--decisional` with a missing models dir exits `4` + `[MODEL_NOT_INSTALLED]`
    (fail-loud, zero telemetry-only substitution, no hung worker threads);
  * `render --write-grade ... --sidecar btgrade|xmp|both` writes the requested
    sidecars (`xmp:Rating`, `crs:Exposure2012` in the XML, no `.btgrade` in `xmp`
    mode, both files in `both` mode, invalid value exits `2`);
  * `match --list-styles` prints the 8 curated styles and an unknown `--style` slug
    exits `2` while listing the valid slugs;
  * one optional live `--decisional` smoke runs only when the local MLX weights,
    venv and lock helper are present.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402  (shared PNG fixture writer)
BUILD = ROOT / "build"
CLI = BUILD / "blazingtable"
GEN = BUILD / "gen_torture_dng"
LIVE_ROOT = Path("/tmp") / "bt-p21-step0"

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(args, timeout: int = 300, env: dict | None = None):
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    try:
        p = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                           timeout=timeout, env=full_env)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        return 124, "", f"timeout: {exc}"


def cull_json(args, timeout: int = 300, env: dict | None = None):
    rc, out, err = run([CLI, *args], timeout=timeout, env=env)
    try:
        return rc, json.loads(out), err
    except json.JSONDecodeError:
        return rc, None, err + "\n--stdout--\n" + out[-400:]


def write_edit_spec(path: Path) -> None:
    path.write_text(json.dumps({
        "ops": [
            {"op": "exposure", "instance": 0, "enabled": True, "params": {"exposure": 0.45}},
            {"op": "crop", "instance": 0, "enabled": True,
             "params": {"cx": 0.10, "cy": 0.10, "cw": 0.90, "ch": 0.90}},
        ]
    }))


def make_shoot(tmp: Path, count: int) -> Path:
    shoot = tmp / "shoot"
    shoot.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        rc, out, err = run([GEN, shoot / f"frame{i:02d}.dng", 256, 192, f"iso={400 + i * 200}"], timeout=180)
        if rc != 0:
            raise RuntimeError(f"gen_torture_dng failed: {err[-200:]}")
    return shoot


def test_cull_help() -> None:
    rc, out, err = run([CLI, "cull", "--help"])
    text = out + err
    check("cull_help_exit_0", rc == 0, f"rc={rc}")
    for flag in ("--strictness", "--cull-to-target", "--sidecar", "--write-sidecars",
                 "--decisional", "--crop-suggest", "--auto-triggers", "--style-suggest"):
        check(f"cull_help_lists_{flag.strip('-').replace('-', '_')}", flag in text)
    rc2, out2, _ = run([CLI, "help", "sidecar"])
    check("help_sidecar_topic", rc2 == 0 and ".xmp" in out2 and "btgrade" in out2)


def test_legacy_report(shoot: Path) -> None:
    rc, doc, err = cull_json(["cull", str(shoot), "--json"])
    check("legacy_cull_json_ok", rc == 0 and isinstance(doc, dict), err[-200:])
    if not isinstance(doc, dict):
        return
    items = doc.get("items") or []
    check("legacy_cull_item_count", len(items) == 7, f"items={len(items)}")
    legacy_keys = ("path", "ok", "cull_score", "pick_flag", "eyes_open", "focus_sharpness",
                   "raw_sharpness", "face_count", "burst_id", "cpu_ms", "wall_ms")
    check("legacy_cull_keys_present",
          all(all(k in it for k in legacy_keys) for it in items),
          str(sorted(items[0].keys())[:12] if items else []))
    check("legacy_burst_id_shape",
          all(str(it.get("burst_id", "")).startswith("burst_") for it in items))
    check("legacy_report_top_level",
          all(k in doc for k in ("ok", "count", "total_ms", "ms_per_image", "cpu_ms_total", "summary"))
          and doc.get("policy") == "p21-decisional-cull")
    policy_keys = ("composite_score", "is_burst_winner", "decision_mode", "flag", "star_rating",
                   "color_label", "unresolved_review", "reasons", "review_notes", "burst_policy_id")
    check("policy_fields_present",
          all(all(k in it for k in policy_keys) for it in items),
          str(sorted(set(policy_keys) - set(items[0].keys())) if items else []))
    check("telemetry_fields_present",
          all(all(k in it for k in ("dhash_64", "has_dhash", "iso", "timestamp_sec",
                                    "horizon_angle_deg")) for it in items))
    check("telemetry_iso_real",
          all(400 <= int(it["iso"]) <= 400 + 6 * 200 for it in items if it.get("ok")),
          str([it["iso"] for it in items]))
    check("telemetry_dhash_is_decimal_string",
          all(re.fullmatch(r"[0-9]+", str(it["dhash_64"])) for it in items))
    check("decision_mode_honest_without_decisional",
          all(it["decision_mode"] == "telemetry_only" for it in items))
    check("cull_scores_finite",
          all(math.isfinite(float(it["composite_score"])) and math.isfinite(float(it["cull_score"]))
              for it in items))


def test_strictness(shoot: Path) -> None:
    counts = {}
    for level in ("lenient", "moderate", "strict", "extreme"):
        rc, doc, err = cull_json(["cull", str(shoot), "--json", "--strictness", level])
        if rc != 0 or not isinstance(doc, dict):
            check(f"strictness_{level}_runs", False, err[-200:])
            return
        counts[level] = (doc["policy_summary"]["picks"], doc["policy_summary"]["rejects"])
    picks = [counts[k][0] for k in ("lenient", "moderate", "strict", "extreme")]
    rejects = [counts[k][1] for k in ("lenient", "moderate", "strict", "extreme")]
    check("strictness_picks_monotonic",
          all(picks[i] >= picks[i + 1] for i in range(3)), str(counts))
    check("strictness_rejects_monotonic",
          all(rejects[i] <= rejects[i + 1] for i in range(3)), str(counts))
    rc, _, _ = run([CLI, "cull", str(shoot), "--json", "--strictness", "loose"])
    check("strictness_invalid_exit_2", rc == 2, f"rc={rc}")


def test_cull_to_target(shoot: Path) -> None:
    rc10, doc10, err10 = cull_json(["cull", str(shoot), "--json", "--cull-to-target", "10"])
    rc60, doc60, err60 = cull_json(["cull", str(shoot), "--json", "--cull-to-target", "60"])
    if rc10 != 0 or rc60 != 0 or not isinstance(doc10, dict) or not isinstance(doc60, dict):
        check("cull_to_target_runs", False, (err10 + err60)[-200:])
        return
    n = int(doc10["count"])
    want10 = math.ceil(n * 10 / 100)
    want60 = math.ceil(n * 60 / 100)
    check("cull_to_target_10_selected",
          doc10["policy_summary"]["picks"] == want10 and doc10["cull_to_target"]["target"] == want10,
          f"picks={doc10['policy_summary']['picks']} want={want10}")
    check("cull_to_target_60_selected",
          doc60["policy_summary"]["picks"] == want60 and doc60["cull_to_target"]["target"] == want60,
          f"picks={doc60['policy_summary']['picks']} want={want60}")
    check("cull_to_target_10_lt_60",
          doc10["policy_summary"]["picks"] < doc60["policy_summary"]["picks"])
    for bad in ("5", "61", "abc"):
        rc, _, _ = run([CLI, "cull", str(shoot), "--json", "--cull-to-target", bad])
        check(f"cull_to_target_invalid_{bad}_exit_2", rc == 2, f"rc={rc}")


def test_suggestions(shoot: Path) -> None:
    rc, doc, err = cull_json(["cull", str(shoot), "--json", "--crop-suggest",
                              "--auto-triggers", "--style-suggest"])
    check("suggest_flags_run", rc == 0 and isinstance(doc, dict), err[-200:])
    if not isinstance(doc, dict):
        return
    items = [it for it in doc.get("items", []) if it.get("ok")]
    crops_ok = True
    detail = ""
    for it in items:
        cands = it.get("crop_candidates")
        if not isinstance(cands, list) or not (3 <= len(cands) <= 5):
            crops_ok = False
            detail = f"{it.get('path')}: {len(cands) if isinstance(cands, list) else cands}"
            break
        for c in cands:
            x0, y0, x1, y1 = c["rect"]
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                crops_ok = False
                detail = f"{it.get('path')}: rect={c['rect']}"
                break
        if not crops_ok:
            break
    check("crop_candidates_valid", crops_ok and bool(items), detail)
    triggers_ok = all(isinstance(it.get("auto_triggers"), dict)
                      and isinstance(it["auto_triggers"].get("edit_spec"), dict)
                      and isinstance(it["auto_triggers"]["edit_spec"].get("ops"), list)
                      and isinstance(it["auto_triggers"].get("reasons"), list)
                      for it in items)
    check("auto_triggers_present", triggers_ok and bool(items))
    styles_ok = all(isinstance(it.get("style_suggest"), dict)
                    and len(it["style_suggest"].get("styles", [])) == 8
                    and isinstance(it["style_suggest"].get("question"), dict)
                    for it in items)
    check("style_suggest_eight_styles", styles_ok and bool(items))


def deterministic_projection(doc: dict) -> dict:
    """The report minus wall-clock fields: identical inputs must produce identical JSON."""
    timing = {"cpu_ms", "wall_ms", "ms", "total_ms", "ms_per_image", "cpu_ms_total"}
    out = {k: v for k, v in doc.items() if k not in timing and k != "pipeline"}
    out["items"] = [{k: v for k, v in it.items() if k not in timing} for it in doc["items"]]
    return out


def test_pipeline_telemetry(shoot: Path) -> None:
    rc, doc, err = cull_json(["cull", str(shoot), "--json"])
    check("pipeline_run_ok", rc == 0 and isinstance(doc, dict), err[-200:])
    if not isinstance(doc, dict):
        return
    pipe = doc.get("pipeline")
    check("pipeline_block_present", isinstance(pipe, dict), str(sorted(doc.keys())))
    if not isinstance(pipe, dict):
        return
    check("pipeline_keys",
          all(k in pipe for k in ("mode", "count", "telemetry_ms", "model_start_ms",
                                  "infer_total_ms", "wall_ms", "photos_per_sec")),
          str(sorted(pipe)))
    check("pipeline_telemetry_only_mode",
          pipe["mode"] == "telemetry_only" and pipe["model_start_ms"] == 0.0
          and pipe["infer_total_ms"] == 0.0, str(pipe))
    check("pipeline_count_matches_report",
          int(pipe["count"]) == int(doc["count"]) == 7, str(pipe["count"]))
    check("pipeline_wall_covers_telemetry",
          pipe["wall_ms"] >= pipe["telemetry_ms"] - 1e-6, str(pipe))
    check("pipeline_photos_per_sec_math",
          pipe["wall_ms"] > 0 and abs(pipe["photos_per_sec"] - 7 * 1000.0 / pipe["wall_ms"]) <= 0.01,
          str(pipe))
    check("pipeline_keys_never_legacy",
          not any(k in doc for k in ("pipeline_ms", "serial", "pipelined")))

    rc2, doc2, err2 = cull_json(["cull", str(shoot), "--json"])
    check("pipeline_repeat_runs", rc2 == 0 and isinstance(doc2, dict), err2[-200:])
    if not isinstance(doc2, dict):
        return
    check("pipeline_repeat_keys_identical", sorted(doc2.get("pipeline", {})) == sorted(pipe))
    check("pipeline_repeat_json_deterministic",
          deterministic_projection(doc) == deterministic_projection(doc2))


def test_cull_xmp_sidecars(shoot: Path, tmp: Path) -> None:
    out_dir = tmp / "cull_xmp"
    rc, doc, err = cull_json(["cull", str(shoot), "--json", "--sidecar", "xmp",
                              "--write-sidecars", str(out_dir)])
    check("cull_xmp_sidecar_run", rc == 0 and isinstance(doc, dict), err[-200:])
    written = sorted(p.name for p in out_dir.glob("*.xmp")) if out_dir.is_dir() else []
    check("cull_xmp_written_all_frames", len(written) == 7, str(written))
    check("cull_xmp_filename_matches_source_filename",
          written == sorted(f"frame{i:02d}.dng.xmp" for i in range(7))
          and "frame00.xmp" not in written, str(written[:3]))
    check("cull_xmp_never_in_source_dir", not list(shoot.glob("*.xmp")))
    sample = (out_dir / written[0]).read_text() if written else ""
    check("cull_xmp_packet_has_rating_and_flag",
          re.search(r'xmp:Rating="[0-5]"', sample) is not None
          and re.search(r'bt:PickFlag="(pick|reject|unflagged)"', sample) is not None,
          sample[:300])
    rc, _, _ = run([CLI, "cull", str(shoot), "--json", "--sidecar", "xmp"])
    check("cull_xmp_requires_write_sidecars", rc == 2, f"rc={rc}")
    rc, _, _ = run([CLI, "cull", str(shoot), "--json", "--write-sidecars", str(tmp / "u")])
    check("cull_write_sidecars_rejects_btgrade", rc == 2, f"rc={rc}")
    rc, _, _ = run([CLI, "cull", str(shoot), "--json", "--sidecar", "nope"])
    check("cull_invalid_sidecar_exit_2", rc == 2, f"rc={rc}")

    both_dir = tmp / "cull_both"
    rc, doc, err = cull_json(["cull", str(shoot), "--json", "--sidecar", "both",
                              "--write-sidecars", str(both_dir)])
    both_written = sorted(p.name for p in both_dir.glob("*.xmp")) if both_dir.is_dir() else []
    check("cull_both_sidecar_writes_xmp_only",
          rc == 0 and isinstance(doc, dict) and len(both_written) == 7
          and not list(both_dir.glob("*.btgrade")) and not list(shoot.glob("*.btgrade"))
          and isinstance(doc.get("pipeline"), dict),
          f"rc={rc} {err[-200:]}")


def make_mixed_shoot(tmp: Path) -> Path:
    """One real DNG keeper plus flat frames cull policy marks reject under `extreme`."""
    shoot = tmp / "mixed_shoot"
    shoot.mkdir(parents=True, exist_ok=True)
    rc, _, err = run([GEN, shoot / "keeper.dng", 256, 192], timeout=180)
    if rc != 0:
        raise RuntimeError(f"gen_torture_dng failed: {err[-200:]}")
    w, h = 256, 192
    btio.write_png8_rgb(shoot / "white.png", w, h, bytes([250] * (w * h * 3)))
    btio.write_png8_rgb(shoot / "black.png", w, h, bytes([3] * (w * h * 3)))
    return shoot


def test_cull_xmp_rejected_frames(tmp: Path) -> None:
    shoot = make_mixed_shoot(tmp)
    out_dir = tmp / "mixed_xmp"
    rc, doc, err = cull_json(["cull", str(shoot), "--json", "--strictness", "extreme",
                              "--sidecar", "xmp", "--write-sidecars", str(out_dir)])
    check("cull_xmp_mixed_run_ok",
          rc == 0 and isinstance(doc, dict) and doc.get("ok") is True,
          f"rc={rc} {(err or '')[-200:]}")
    if not isinstance(doc, dict):
        return
    items = doc.get("items", [])
    rejects = [it for it in items if it.get("flag") == "reject"]
    check("cull_xmp_mixed_has_rejected_frame", len(rejects) >= 1,
          str([it.get("flag") for it in items]))
    source_names = sorted(p.name for p in shoot.iterdir())
    written = sorted(p.name for p in out_dir.glob("*.xmp")) if out_dir.is_dir() else []
    check("cull_xmp_filename_parity_is_full_filename",
          written == sorted(n + ".xmp" for n in source_names)
          and "keeper.xmp" not in written,
          f"written={written} sources={source_names}")
    problems = []
    for it in items:
        xmp_path = out_dir / (Path(it["path"]).name + ".xmp")
        text = xmp_path.read_text() if xmp_path.is_file() else ""
        if not text:
            problems.append(f"{xmp_path.name}:missing")
            continue
        try:
            ET.fromstring(text.strip())
        except ET.ParseError as exc:
            problems.append(f"{xmp_path.name}:xml:{exc}")
            continue
        flag = it.get("flag")
        want_flag = "pick" if flag == "pick" else ("reject" if flag == "reject" else "unflagged")
        m_flag = re.search(r'bt:PickFlag="([^"]+)"', text)
        m_rating = re.search(r'xmp:Rating="(-?[0-9]+)"', text)
        if not m_flag or m_flag.group(1) != want_flag:
            problems.append(f"{xmp_path.name}:flag={m_flag.group(1) if m_flag else None}")
            continue
        if not m_rating:
            problems.append(f"{xmp_path.name}:no-rating")
            continue
        rating = int(m_rating.group(1))
        if flag == "reject":
            # EXT: Adobe's reject convention is xmp:Rating="-1" (a parsed reject is 0 stars),
            # EXT: never the cull policy's 1|2 star rating that tripped XMP_PICK_FLAG_CONFLICT.
            if rating != -1:
                problems.append(f"{xmp_path.name}:reject-rating={rating}")
        elif not 0 <= rating <= 5:
            problems.append(f"{xmp_path.name}:rating={rating}")
    check("cull_xmp_rejected_frames_packets_valid", not problems, str(problems[:4]))
    rejected_names = sorted(Path(it["path"]).name + ".xmp" for it in rejects)
    check("cull_xmp_rejected_frame_sidecar_written",
          bool(rejected_names) and all((out_dir / n).is_file() for n in rejected_names),
          str(rejected_names))


def test_cull_xmp_write_failures(shoot: Path, tmp: Path) -> None:
    blocked = tmp / "blocked_sidecar_dir"
    blocked.write_text("not a directory")
    rc, doc, err = cull_json(["cull", str(shoot), "--json", "--sidecar", "xmp",
                              "--write-sidecars", str(blocked)])
    check("cull_xmp_blocked_output_dir_fails_loud",
          rc != 0 and isinstance(doc, dict) and doc.get("ok") is False
          and doc.get("code") == "XMP_WRITE_FAILED"
          and "[XMP_WRITE_FAILED]" in err,
          f"rc={rc} doc={doc} err={(err or '')[-200:]}")

    a_dir = tmp / "collide_a"
    b_dir = tmp / "collide_b"
    a_dir.mkdir(parents=True, exist_ok=True)
    b_dir.mkdir(parents=True, exist_ok=True)
    run([GEN, a_dir / "dup.dng", 128, 96], timeout=180)
    run([GEN, b_dir / "dup.dng", 128, 96, "iso=1000"], timeout=180)
    collide_out = tmp / "collide_out"
    rc, doc, err = cull_json(["cull", str(a_dir / "dup.dng"), str(b_dir / "dup.dng"),
                              "--json", "--sidecar", "xmp",
                              "--write-sidecars", str(collide_out)])
    leftover = list(collide_out.glob("*.xmp")) if collide_out.is_dir() else []
    check("cull_xmp_duplicate_basename_fails_loud",
          rc != 0 and isinstance(doc, dict) and doc.get("ok") is False
          and doc.get("code") == "XMP_WRITE_FAILED" and not leftover,
          f"rc={rc} doc={doc} leftover={leftover} err={(err or '')[-160:]}")


def test_decisional_fail_loud(shoot: Path, tmp: Path) -> None:
    missing = tmp / "no-models-here"
    started = time.monotonic()
    rc, out, err = run([CLI, "cull", str(shoot), "--json", "--decisional", "--fast"],
                       env={"BLAZINGTABLE_MODELS": str(missing),
                            "BLAZINGTABLE_DECIDE_MODEL_DIR": str(missing)})
    elapsed = time.monotonic() - started
    check("decisional_missing_exit_4", rc == 4, f"rc={rc} err={err[-200:]}")
    check("decisional_missing_model_not_installed",
          "[MODEL_NOT_INSTALLED]" in err, err[-300:])
    check("decisional_missing_no_fake_report", out.strip() == "", out[-200:])
    check("decisional_missing_no_hung_threads", elapsed < 120.0, f"elapsed={elapsed:.1f}s")


def test_render_sidecar(tmp: Path) -> None:
    dng = tmp / "render_in.dng"
    run([GEN, dng, 320, 240])
    spec = tmp / "look.json"
    write_edit_spec(spec)

    def render(tag: str, sidecar: str | None):
        out_png = tmp / f"{tag}.png"
        grade = tmp / f"{tag}.btgrade"
        args = [CLI, "render", dng, out_png, "--edit-json", spec, "--write-grade", grade,
                "--overwrite", "--log-json"]
        if sidecar is not None:
            args += ["--sidecar", sidecar]
        rc, out, err = run(args, timeout=600)
        doc = None
        try:
            doc = json.loads(out)
        except json.JSONDecodeError:
            pass
        return rc, doc, err

    rc, doc, err = render("bt", None)
    bt_xmp = tmp / "bt.xmp"
    check("render_default_btgrade_mode",
          rc == 0 and (tmp / "bt.btgrade").is_file() and not bt_xmp.is_file()
          and isinstance(doc, dict) and doc.get("sidecar", {}).get("mode") == "btgrade",
          err[-200:])

    rc, doc, err = render("xmp_only", "xmp")
    xmp_path = tmp / "xmp_only.xmp"
    xmp_text = xmp_path.read_text() if xmp_path.is_file() else ""
    check("render_xmp_mode_writes_no_btgrade",
          rc == 0 and xmp_path.is_file() and not (tmp / "xmp_only.btgrade").is_file(),
          f"rc={rc} {err[-200:]}")
    check("render_xmp_packet_is_xmp",
          xmp_text.startswith("<?xpacket begin=") and "x:xmpmeta" in xmp_text and "rdf:RDF" in xmp_text)
    check("render_xmp_has_rating", re.search(r'xmp:Rating="0"', xmp_text) is not None, xmp_text[:200])
    check("render_xmp_has_exposure2012",
          re.search(r'crs:Exposure2012="0\.45"', xmp_text) is not None, xmp_text[:400])
    check("render_xmp_has_crop",
          re.search(r'crs:HasCrop="True"', xmp_text) is not None
          and re.search(r'crs:CropTop="0\.1', xmp_text) is not None, xmp_text[:600])
    check("render_xmp_mode_report", isinstance(doc, dict)
          and doc.get("sidecar", {}).get("xmp", "").endswith("xmp_only.xmp")
          and doc["sidecar"].get("btgrade") == ""
          and math.isfinite(doc["audit"]["nan_count"]) and doc["audit"]["nan_count"] == 0)

    rc, doc, err = render("both", "both")
    check("render_both_mode_writes_pair",
          rc == 0 and (tmp / "both.btgrade").is_file() and (tmp / "both.xmp").is_file()
          and isinstance(doc, dict) and doc["sidecar"]["mode"] == "both",
          err[-200:])

    rc, doc, err = render("bad", "nope")
    check("render_invalid_sidecar_exit_2",
          rc == 2 and "btgrade|xmp|both" in (err + json.dumps(doc)), f"rc={rc} {err[-160:]}")

    rc, _, _ = run([CLI, "batch", str(dng), str(tmp / "batch_out"), "--sidecar", "nope"])
    check("batch_invalid_sidecar_exit_2", rc == 2, f"rc={rc}")

    both_xmp = tmp / "both.xmp"
    if both_xmp.is_file():
        rc, out, err = run([CLI, "render", "--validate", both_xmp])
        check("render_validate_rejects_xmp_as_grade", rc != 0, f"rc={rc}")


def test_batch_xmp_fallback(tmp: Path) -> None:
    dng = tmp / "batch_in.dng"
    run([GEN, dng, 320, 240])
    xmp = Path(str(dng) + ".xmp")
    xmp.write_text(
        '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"\n'
        '    crs:Exposure2012="0.25" crs:HasCrop="False"/>\n'
        ' </rdf:RDF>\n'
        '</x:xmpmeta>\n'
        '<?xpacket end="w"?>\n')
    out_dir = tmp / "batch_xmp_out"
    rc, out, err = run([CLI, "batch", dng, out_dir, "--sidecar", "xmp", "--json"], timeout=600)
    check("batch_xmp_sidecar_mode_ok",
          rc == 0 and '"sidecar_mode": "xmp"' in out and (out_dir / "batch_in.jpg").is_file(),
          f"rc={rc} {err[-200:]}")
    rc_bt, out_bt, err_bt = run([CLI, "batch", dng, tmp / "batch_bt_out", "--json"], timeout=600)
    check("batch_default_stays_btgrade_and_ignores_xmp",
          rc_bt == 0 and '"sidecar_mode": "btgrade"' in out_bt, f"rc={rc_bt} {err_bt[-200:]}")


def test_match_styles(tmp: Path) -> None:
    rc, out, err = run([CLI, "match", "--list-styles"])
    doc = None
    try:
        doc = json.loads(out)
    except json.JSONDecodeError:
        pass
    check("match_list_styles_exit_0", rc == 0 and isinstance(doc, dict), err[-200:])
    styles = (doc or {}).get("styles", [])
    check("match_list_styles_count_8", len(styles) == 8, f"count={len(styles)}")
    check("match_list_styles_shape",
          all(all(k in s for k in ("slug", "name", "description", "scene_tags",
                                   "match_skin_weight", "match_normalize_temperature", "ops"))
              for s in styles) and all(isinstance(s["ops"], list) for s in styles))
    slugs = [s["slug"] for s in styles]
    check("match_list_styles_unique_slugs", len(set(slugs)) == 8, str(slugs))

    dng = tmp / "match_in.dng"
    run([GEN, dng, 320, 240])
    rc, _, err = run([CLI, "match", "--source", dng, "--style", "definitely-not-a-style"])
    check("match_unknown_style_exit_2", rc == 2 and "UNKNOWN_STYLE" in err, f"rc={rc} {err[-200:]}")
    check("match_unknown_style_lists_valid", all(slug in err for slug in slugs), err[-300:])

    slug = slugs[0] if slugs else "clean-natural"
    rc, out, err = run([CLI, "match", "--source", dng, "--reference", dng,
                        "--style", slug, "--out-grade", tmp / "styled.btgrade",
                        "--sidecar", "both", "--json"], timeout=900)
    doc = None
    try:
        doc = json.loads(out)
    except json.JSONDecodeError:
        pass
    if rc == 0 and isinstance(doc, dict):
        check("match_style_handoff_reports_style",
              isinstance(doc.get("style"), dict) and doc["style"]["slug"] == slug
              and doc["style"]["escaped_none"] is False)
        check("match_sidecar_both_writes_pair",
              (tmp / "styled.btgrade").is_file() and (tmp / "styled.xmp").is_file()
              and isinstance(doc.get("sidecar"), dict) and doc["sidecar"]["mode"] == "both")
    else:
        check("match_style_handoff_reports_style", False, f"rc={rc} {err[-300:]}")

    rc, _, err = run([CLI, "match", "--source", dng, "--reference", dng,
                      "--sidecar", "bogus"])
    check("match_invalid_sidecar_exit_2", rc == 2, f"rc={rc} {err[-160:]}")


def test_optional_live_decisional(shoot: Path, tmp: Path) -> None:
    model = LIVE_ROOT / "hf_model" / "model.safetensors"
    python = LIVE_ROOT / "venv" / "bin" / "python"
    lock = shutil.which("with-lock.sh")
    if not (model.is_file() and python.is_file()):
        print("[INFO] live --decisional smoke skipped: local MLX weights/venv absent", flush=True)
        return
    frame = sorted(shoot.glob("*.dng"))[0]
    # WHY: ModelManager weakly_canonical()s the interpreter path, which resolves a
    # WHY: venv's bin/python symlink to the base interpreter and drops the venv, so
    # WHY: the smoke hands the helper an explicit wrapper that keeps the venv prefix.
    wrapper = tmp / "decide_python.sh"
    wrapper.write_text(f"#!/bin/sh\nexec {python} \"$@\"\n")
    wrapper.chmod(0o755)
    env = {"BLAZINGTABLE_DECIDE_MODEL_DIR": str(LIVE_ROOT / "hf_model"),
           "BLAZINGTABLE_DECIDE_PYTHON": str(wrapper)}
    cmd = [CLI, "cull", str(frame), "--json", "--decisional", "--fast"]
    if lock:
        cmd = [lock, "blazingtable-render", "300", "--", "nice", "-n", "10", *cmd]
    rc, out, err = run(cmd, timeout=900, env=env)
    doc = None
    try:
        doc = json.loads(out)
    except json.JSONDecodeError:
        pass
    ok = rc == 0 and isinstance(doc, dict)
    check("live_decisional_smoke_runs", ok, f"rc={rc} {err[-300:]}")
    if not ok:
        return
    item = doc["items"][0]
    check("live_decisional_hybrid_mode",
          item.get("decision_mode") == "hybrid_decisional"
          and doc.get("decision_mode") == "hybrid_decisional",
          f"item_mode={item.get('decision_mode')}")
    check("live_decisional_scores_in_range",
          0.0 <= float(item["blur_noul"]) <= 1.0
          and 0.0 <= float(item["under_noul"]) <= 1.0
          and 1.0 <= float(item["keeper_score_1to10"]) <= 10.0,
          f"blur={item.get('blur_noul')} keeper={item.get('keeper_score_1to10')}")
    check("live_decisional_no_fake_fallback",
          "[MODEL_NOT_INSTALLED]" not in err and math.isfinite(float(item["composite_score"])))

    pipe = doc.get("pipeline", {})
    check("live_pipeline_pipelined_model",
          isinstance(pipe, dict) and pipe.get("mode") == "pipelined"
          and pipe.get("model_start_ms", 0.0) > 0.0 and pipe.get("infer_total_ms", 0.0) > 0.0,
          str(pipe))

    serial_env = dict(env, BLAZINGTABLE_CULL_SERIAL="1")
    cmd_serial = [CLI, "cull", str(frame), "--json", "--decisional", "--fast"]
    if lock:
        cmd_serial = [lock, "blazingtable-render", "300", "--", "nice", "-n", "10", *cmd_serial]
    rc_s, out_s, err_s = run(cmd_serial, timeout=900, env=serial_env)
    serial_doc = None
    try:
        serial_doc = json.loads(out_s)
    except json.JSONDecodeError:
        pass
    if rc_s == 0 and isinstance(serial_doc, dict):
        s_item = serial_doc["items"][0]
        check("live_pipeline_serial_mode",
              serial_doc.get("pipeline", {}).get("mode") == "serial",
              str(serial_doc.get("pipeline")))
        check("live_serial_pipelined_same_decision",
              all(s_item.get(k) == item.get(k)
                  for k in ("path", "burst_id", "flag", "star_rating", "color_label"))
              and abs(float(s_item["keeper_score_1to10"]) - float(item["keeper_score_1to10"])) <= 1.0,
              f"serial={s_item.get('flag')}/{s_item.get('keeper_score_1to10')} "
              f"pipelined={item.get('flag')}/{item.get('keeper_score_1to10')}")
    else:
        check("live_pipeline_serial_mode", False, f"rc={rc_s} {err_s[-200:]}")


def main() -> int:
    if not CLI.is_file() or not GEN.is_file():
        print(f"[FAIL] P21 Wave 2 Track A: binary not built ({CLI})", flush=True)
        return 1
    with tempfile.TemporaryDirectory(prefix="bt_p21_cli_") as td:
        tmp = Path(td)
        shoot = make_shoot(tmp, 7)
        test_cull_help()
        test_legacy_report(shoot)
        test_strictness(shoot)
        test_cull_to_target(shoot)
        test_suggestions(shoot)
        test_pipeline_telemetry(shoot)
        test_cull_xmp_sidecars(shoot, tmp)
        test_cull_xmp_rejected_frames(tmp)
        test_cull_xmp_write_failures(shoot, tmp)
        test_decisional_fail_loud(shoot, tmp)
        test_render_sidecar(tmp)
        test_batch_xmp_fallback(tmp)
        test_match_styles(tmp)
        test_optional_live_decisional(shoot, tmp)
    print(f"\nP21 Wave 2 Track A CLI E2E: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
