#!/usr/bin/env python3
"""P21 Wave 1 Track B gate — portable .xmp sidecar codec, sidecar mode helper and
the queued P20 non-blocking follow-ups.

Contract proofs (CI-safe: no model weights, no rendered image):

  * SidecarMode parses "btgrade" / "xmp" / "both" case-insensitively and rejects
    everything else; sidecar_path_for appends the extension like <input>.btgrade.
  * XmpSidecarData round-trips through a real XMP packet (xmp:Rating, xmp:Label,
    bt:PickFlag, dc:subject keywords with XML specials, crs:Exposure2012,
    crs:WhiteBalance, crs:Temperature, crs:Tint, crs:HasCrop + crop rect bounds,
    crs:CropAngle) with the shipped codec compiled as plain C++17 under
    -Wall -Wextra -Werror -fno-fast-math -std=c++17.
  * Rejections are loud and typed (XMP_* prefixes): malformed XML, XXE
    <!DOCTYPE / <!ENTITY, unknown entities, NaN/Inf, inverted crop bounds,
    rating out of range, atomic write never truncating an existing file.
  * P20 follow-ups:
      - fold_exposure_stack refuses an s_acc that overflows to +inf (the shipped
        function is extracted verbatim and compiled; a guard-removed variant shows
        the old behaviour accepted the same stack);
      - sam31 unpack_multiarray_from_bytes refuses crafted dims whose element
        count / byte size overflows size_t (shipped TU compiled with
        -fsanitize=unsigned-integer-overflow: a guard-removed copy traps, the
        shipped one is clean);
      - studio_graph.mm boolean param validation rejects NSNumber 1/0 (JSON
        numbers) while accepting @YES/@NO / JSON true/false;
      - the four files that claimed the build compiles with fast-math no longer
        do, and no new/edited file carries an absolute workstation path.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = pathlib.Path("/tmp") / "bt_w1_b"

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


def run(cmd, timeout: int = 600):
    try:
        p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                           timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        return 124, "", f"timeout: {exc}"


XMP_DRIVER_SRC = r'''#include "core/sidecar_mode.h"
#include "core/xmp_sidecar.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

using namespace bt;

static int g_fails = 0;

static void expect(bool cond, const std::string& name, const std::string& detail = std::string()) {
  std::printf("%s %s%s%s\n", cond ? "PASS" : "FAIL", name.c_str(),
              detail.empty() ? "" : ": ", detail.c_str());
  if (!cond) ++g_fails;
}

static bool err_is(const std::string& err, const char* code) {
  return err.rfind(code, 0) == 0;
}

static bool same(const XmpSidecarData& a, const XmpSidecarData& b) {
  return a.rating == b.rating && a.label == b.label && a.pick_flag == b.pick_flag &&
         a.keywords == b.keywords && a.has_exposure == b.has_exposure &&
         a.exposure_ev == b.exposure_ev && a.has_white_balance == b.has_white_balance &&
         a.white_balance == b.white_balance && a.has_temperature == b.has_temperature &&
         a.temperature_kelvin == b.temperature_kelvin && a.has_tint == b.has_tint &&
         a.tint == b.tint && a.has_crop == b.has_crop && a.crop_top == b.crop_top &&
         a.crop_left == b.crop_left && a.crop_bottom == b.crop_bottom &&
         a.crop_right == b.crop_right && a.has_crop_angle == b.has_crop_angle &&
         a.crop_angle_deg == b.crop_angle_deg;
}

static bool contains(const std::string& hay, const std::string& needle) {
  return hay.find(needle) != std::string::npos;
}

// Minimal standards-shaped packet around a Description carrying the given attrs.
static std::string packet_with(const std::string& attrs, const std::string& body = std::string()) {
  std::string o;
  o += "<?xpacket begin=\"\xEF\xBB\xBF\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n";
  o += "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n";
  o += " <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n";
  o += "  <rdf:Description rdf:about=\"\"\n";
  o += "    xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n";
  o += "    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n";
  o += "    xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"\n";
  o += "    xmlns:bt=\"https://blazingtable.app/ns/1.0/\"";
  if (!attrs.empty()) o += "\n    " + attrs;
  o += ">\n";
  o += body;
  o += "  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n<?xpacket end=\"w\"?>\n";
  return o;
}

static std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

static XmpSidecarData full_data() {
  XmpSidecarData d;
  d.rating = 3;
  d.label = "Yellow";
  d.pick_flag = "pick";
  d.keywords = {"golden hour", "a & b <c> \"d\" 'e'", "\xc3\xbc" "ber caf\xc3\xa9"};
  d.has_exposure = true;
  d.exposure_ev = 1.35f;
  d.has_white_balance = true;
  d.white_balance = "Custom";
  d.has_temperature = true;
  d.temperature_kelvin = 5200.0f;
  d.has_tint = true;
  d.tint = 12.5f;
  d.has_crop = true;
  d.crop_top = 0.1f;
  d.crop_left = 0.05f;
  d.crop_bottom = 0.9f;
  d.crop_right = 0.95f;
  d.has_crop_angle = true;
  d.crop_angle_deg = -2.5f;
  return d;
}

static void test_sidecar_mode() {
  SidecarMode m = SidecarMode::Both;
  expect(parse_sidecar_mode("btgrade", m) && m == SidecarMode::BtGrade, "sidecar_mode_parse_btgrade");
  expect(parse_sidecar_mode("xmp", m) && m == SidecarMode::Xmp, "sidecar_mode_parse_xmp");
  expect(parse_sidecar_mode("both", m) && m == SidecarMode::Both, "sidecar_mode_parse_both");
  expect(parse_sidecar_mode("XMP", m) && m == SidecarMode::Xmp, "sidecar_mode_case_insensitive_xmp");
  expect(parse_sidecar_mode("BtGrade", m) && m == SidecarMode::BtGrade,
         "sidecar_mode_case_insensitive_btgrade");
  expect(parse_sidecar_mode("BOTH", m) && m == SidecarMode::Both,
         "sidecar_mode_case_insensitive_both");

  SidecarMode sentinel = SidecarMode::Xmp;
  expect(!parse_sidecar_mode("", sentinel) && sentinel == SidecarMode::Xmp,
         "sidecar_mode_reject_empty_out_untouched");
  expect(!parse_sidecar_mode("xpm", sentinel), "sidecar_mode_reject_typo");
  expect(!parse_sidecar_mode("xmp ", sentinel), "sidecar_mode_reject_trailing_space");
  expect(!parse_sidecar_mode(" both", sentinel), "sidecar_mode_reject_leading_space");
  expect(!parse_sidecar_mode("sidecar", sentinel), "sidecar_mode_reject_alias");
  expect(!parse_sidecar_mode("btgrade,xmp", sentinel), "sidecar_mode_reject_list");

  expect(std::string(sidecar_mode_name(SidecarMode::BtGrade)) == "btgrade" &&
             std::string(sidecar_mode_name(SidecarMode::Xmp)) == "xmp" &&
             std::string(sidecar_mode_name(SidecarMode::Both)) == "both",
         "sidecar_mode_names");

  expect(sidecar_path_for("DSC00950.ARW", ".btgrade") == "DSC00950.ARW.btgrade",
         "sidecar_path_appends_btgrade");
  expect(sidecar_path_for("DSC00950.ARW", ".xmp") == "DSC00950.ARW.xmp",
         "sidecar_path_appends_xmp");
  expect(sidecar_path_for("DSC00950.ARW", "xmp") == "DSC00950.ARW.xmp",
         "sidecar_path_ext_without_dot");
  expect(sidecar_path_for("DSC00950.ARW", "..xmp") == "DSC00950.ARW.xmp",
         "sidecar_path_collapses_leading_dots");
  expect(sidecar_path_for("dir/DSC00950.ARW", ".xmp") == "dir/DSC00950.ARW.xmp",
         "sidecar_path_keeps_directory");
  expect(sidecar_path_for("DSC00950.ARW", "") == "DSC00950.ARW",
         "sidecar_path_empty_ext_unchanged");
}

static void test_xmp_roundtrip() {
  const XmpSidecarData d = full_data();
  const std::string xml = serialize_xmp_packet(d);
  expect(contains(xml, "<x:xmpmeta"), "xmp_packet_has_xmpmeta");
  expect(contains(xml, "<rdf:RDF"), "xmp_packet_has_rdf");
  expect(contains(xml, "<rdf:Description"), "xmp_packet_has_description");
  expect(contains(xml, "xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\""),
         "xmp_packet_has_crs_namespace");
  expect(contains(xml, "xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\""),
         "xmp_packet_has_xmp_namespace");
  expect(contains(xml, "xmlns:dc=\"http://purl.org/dc/elements/1.1/\""),
         "xmp_packet_has_dc_namespace");
  expect(contains(xml, "xmp:Rating=\"3\""), "xmp_packet_rating_attribute");
  expect(contains(xml, "xmp:Label=\"Yellow\""), "xmp_packet_label_attribute");
  expect(contains(xml, "bt:PickFlag=\"pick\""), "xmp_packet_pick_flag_attribute");
  expect(contains(xml, "crs:Exposure2012=\"1.35\""), "xmp_packet_exposure_attribute");
  expect(contains(xml, "crs:WhiteBalance=\"Custom\""), "xmp_packet_whitebalance_attribute");
  expect(contains(xml, "crs:Temperature=\"5200\""), "xmp_packet_temperature_attribute");
  expect(contains(xml, "crs:Tint=\"12.5\""), "xmp_packet_tint_attribute");
  expect(contains(xml, "crs:HasCrop=\"True\""), "xmp_packet_hascrop_attribute");
  expect(contains(xml, "crs:CropAngle=\"-2.5\""), "xmp_packet_cropangle_attribute");
  expect(contains(xml, "<dc:subject>") && contains(xml, "<rdf:Bag>") && contains(xml, "<rdf:li>"),
         "xmp_packet_keyword_bag");
  expect(contains(xml, "a &amp; b &lt;c&gt; &quot;d&quot; &apos;e&apos;"),
         "xmp_packet_keyword_xml_escaped");

  XmpSidecarData back;
  std::string err;
  const bool parsed = parse_xmp_packet(xml, back, err);
  expect(parsed, "xmp_full_roundtrip_parses", err);
  if (parsed) {
    expect(same(d, back), "xmp_full_roundtrip_equal");
    expect(back.keywords.size() == 3 && back.keywords[1] == "a & b <c> \"d\" 'e'",
           "xmp_keyword_specials_decoded", back.keywords.size() > 1 ? back.keywords[1] : "");
    expect(back.keywords.size() == 3 && back.keywords[2] == "\xc3\xbc" "ber caf\xc3\xa9",
           "xmp_keyword_non_ascii_preserved");
  }

  // Nothing is fabricated when a field is unset.
  XmpSidecarData bare;
  const std::string bare_xml = serialize_xmp_packet(bare);
  expect(!contains(bare_xml, "crs:Exposure2012") && !contains(bare_xml, "crs:WhiteBalance") &&
             !contains(bare_xml, "crs:Temperature") && !contains(bare_xml, "crs:Tint") &&
             !contains(bare_xml, "crs:HasCrop") && !contains(bare_xml, "crs:CropAngle") &&
             !contains(bare_xml, "dc:subject") && !contains(bare_xml, "xmp:Label"),
         "xmp_unset_fields_not_fabricated");
  XmpSidecarData bare_back;
  expect(parse_xmp_packet(bare_xml, bare_back, err) && same(bare, bare_back),
         "xmp_default_packet_roundtrip", err);
  expect(bare_back.rating == 0 && bare_back.pick_flag == "unflagged" && bare_back.label.empty(),
         "xmp_default_metadata_defaults");
  expect(!bare_back.has_exposure && !bare_back.has_white_balance && !bare_back.has_temperature &&
             !bare_back.has_tint && !bare_back.has_crop && !bare_back.has_crop_angle,
         "xmp_default_has_flags_false");

  // Adobe reject convention: xmp:Rating="-1" on the wire, 0 stars in memory.
  XmpSidecarData rej;
  rej.pick_flag = "reject";
  const std::string rej_xml = serialize_xmp_packet(rej);
  expect(contains(rej_xml, "xmp:Rating=\"-1\""), "xmp_reject_writes_rating_minus_one");
  expect(contains(rej_xml, "bt:PickFlag=\"reject\""), "xmp_reject_writes_pick_flag");
  XmpSidecarData rej_back;
  expect(parse_xmp_packet(rej_xml, rej_back, err) && rej_back.pick_flag == "reject" &&
             rej_back.rating == 0,
         "xmp_reject_roundtrip", err);

  // A foreign packet with xmp:Rating="-1" but no bt:PickFlag still reads as reject.
  XmpSidecarData foreign_rej;
  expect(parse_xmp_packet(packet_with("xmp:Rating=\"-1\""), foreign_rej, err) &&
             foreign_rej.pick_flag == "reject" && foreign_rej.rating == 0,
         "xmp_foreign_reject_reads_as_reject", err);

  // Label canonicalisation and white-balance variants.
  XmpSidecarData lab;
  lab.label = "purple";
  const std::string lab_xml = serialize_xmp_packet(lab);
  expect(contains(lab_xml, "xmp:Label=\"Purple\""), "xmp_label_canonicalised_on_write");
  XmpSidecarData lab_back;
  expect(parse_xmp_packet(packet_with("xmp:Label=\"blue\""), lab_back, err) &&
             lab_back.label == "Blue",
         "xmp_label_canonicalised_on_read", err);

  for (const char* wb : {"As Shot", "Auto", "Custom"}) {
    XmpSidecarData w;
    w.has_white_balance = true;
    w.white_balance = wb;
    XmpSidecarData wb_back;
    expect(parse_xmp_packet(serialize_xmp_packet(w), wb_back, err) && wb_back.has_white_balance &&
               wb_back.white_balance == wb,
           std::string("xmp_white_balance_roundtrip_") + wb, err);
  }
}

static void test_xmp_rejections() {
  std::string err;
  XmpSidecarData out;
  (void)out;

  // ---- validation (serialize side) ----------------------------------------
  {
    XmpSidecarData d;
    d.rating = 6;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_RATING_RANGE"),
           "xmp_validate_rating_over_range", err);
    d.rating = -1;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_RATING_RANGE"),
           "xmp_validate_rating_negative", err);
    expect(serialize_xmp_packet(d).empty(), "xmp_serialize_refuses_invalid_rating");
  }
  {
    XmpSidecarData d;
    d.label = "Mauve";
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_LABEL_INVALID"),
           "xmp_validate_label_invalid", err);
    d.label = std::string("Red\x01");
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_LABEL_INVALID"),
           "xmp_validate_label_control_char", err);
  }
  {
    XmpSidecarData d;
    d.pick_flag = "maybe";
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_PICK_FLAG_INVALID"),
           "xmp_validate_pick_flag_invalid", err);
    d.pick_flag = "reject";
    d.rating = 2;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_PICK_FLAG_CONFLICT"),
           "xmp_validate_reject_with_stars_conflict", err);
  }
  {
    XmpSidecarData d;
    d.has_exposure = true;
    d.exposure_ev = 17.0f;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_EXPOSURE_RANGE"),
           "xmp_validate_exposure_range", err);
    d.exposure_ev = std::numeric_limits<float>::quiet_NaN();
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_NON_FINITE"),
           "xmp_validate_exposure_nan", err);
    d.exposure_ev = std::numeric_limits<float>::infinity();
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_NON_FINITE"),
           "xmp_validate_exposure_inf", err);
    expect(serialize_xmp_packet(d).empty(), "xmp_serialize_refuses_nan_exposure");
  }
  {
    XmpSidecarData d;
    d.has_temperature = true;
    d.temperature_kelvin = 1000.0f;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_TEMPERATURE_RANGE"),
           "xmp_validate_temperature_low", err);
    d.temperature_kelvin = 60000.0f;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_TEMPERATURE_RANGE"),
           "xmp_validate_temperature_high", err);
    d.temperature_kelvin = 5200.0f;
    expect(validate_xmp_data(d, err), "xmp_validate_temperature_ok", err);
    d.has_temperature = false;
    d.has_tint = true;
    d.tint = 200.0f;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_TINT_RANGE"),
           "xmp_validate_tint_range", err);
    d.tint = -150.0f;
    expect(validate_xmp_data(d, err), "xmp_validate_tint_boundary_ok", err);
  }
  {
    XmpSidecarData d;
    d.has_white_balance = true;
    d.white_balance = "Cloudy";
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_WHITE_BALANCE_INVALID"),
           "xmp_validate_white_balance_invalid", err);
  }
  {
    XmpSidecarData d;
    d.has_crop = true;
    d.crop_left = 0.8f;
    d.crop_right = 0.2f;  // inverted
    d.crop_top = 0.1f;
    d.crop_bottom = 0.9f;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_CROP_BOUNDS"),
           "xmp_validate_crop_inverted_left_right", err);
    expect(serialize_xmp_packet(d).empty(), "xmp_serialize_refuses_inverted_crop");
    d.crop_left = 0.2f;
    d.crop_right = 0.8f;
    d.crop_top = 0.6f;
    d.crop_bottom = 0.6f;  // degenerate
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_CROP_BOUNDS"),
           "xmp_validate_crop_inverted_top_bottom", err);
    d.crop_top = 0.1f;
    d.crop_bottom = 0.9f;
    d.crop_right = 1.5f;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_CROP_RANGE"),
           "xmp_validate_crop_outside_unit", err);
    d.crop_right = 0.8f;
    expect(validate_xmp_data(d, err), "xmp_validate_crop_ok", err);
  }
  {
    XmpSidecarData d;
    d.has_crop_angle = true;
    d.crop_angle_deg = 46.0f;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_CROP_ANGLE_RANGE"),
           "xmp_validate_crop_angle_over", err);
    d.crop_angle_deg = -45.5f;
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_CROP_ANGLE_RANGE"),
           "xmp_validate_crop_angle_under", err);
    d.crop_angle_deg = -45.0f;
    expect(validate_xmp_data(d, err), "xmp_validate_crop_angle_boundary_ok_low", err);
    d.crop_angle_deg = 45.0f;
    expect(validate_xmp_data(d, err), "xmp_validate_crop_angle_boundary_ok_high", err);
    d.crop_angle_deg = std::numeric_limits<float>::quiet_NaN();
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_NON_FINITE"),
           "xmp_validate_crop_angle_nan", err);
  }
  {
    XmpSidecarData d;
    d.keywords = {""};
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_KEYWORD_INVALID"),
           "xmp_validate_keyword_empty", err);
    d.keywords = {std::string("bad\x02word")};
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_KEYWORD_INVALID"),
           "xmp_validate_keyword_control_char", err);
    d.keywords = {std::string(1025, 'k')};
    expect(!validate_xmp_data(d, err) && err_is(err, "XMP_KEYWORD_INVALID"),
           "xmp_validate_keyword_too_long", err);
  }

  // ---- parse side ----------------------------------------------------------
  auto rejects = [&](const std::string& xml, const char* code, const std::string& name) {
    XmpSidecarData tmp;
    std::string e;
    const bool ok = parse_xmp_packet(xml, tmp, e);
    expect(!ok && err_is(e, code), name, e);
  };

  rejects("", "XMP_NOT_XMP_PACKET", "xmp_parse_empty_rejected");
  rejects("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"r\"></rdf:RDF>",
          "XMP_XML_MALFORMED", "xmp_parse_unclosed_xmpmeta");
  rejects("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"r\">"
          "<rdf:Description rdf:about=\"\"></rdf:XMPMETA></xmp:XMPMETA></rdf:RDF></x:xmpmeta>",
          "XMP_XML_MALFORMED", "xmp_parse_mismatched_end_tag");
  rejects("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF",
          "XMP_XML_MALFORMED", "xmp_parse_unterminated_start_tag");
  rejects("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF>"
          "<rdf:Description rdf:about=\"oops></rdf:Description></rdf:RDF></x:xmpmeta>",
          "XMP_XML_MALFORMED", "xmp_parse_unterminated_attribute_quote");
  rejects(packet_with("xmp:Rating=\"2\" xmp:Rating=\"3\""),
          "XMP_XML_MALFORMED", "xmp_parse_duplicate_attribute_rejected");
  rejects("<html><body>not xmp</body></html>", "XMP_NOT_XMP_PACKET",
          "xmp_parse_garbage_root_rejected");
  rejects("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"></x:xmpmeta>",
          "XMP_NO_RDF", "xmp_parse_missing_rdf_rejected");
  rejects("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"r\">"
          "<foo:Bar xmlns:foo=\"f\"/></rdf:RDF></x:xmpmeta>",
          "XMP_NO_DESCRIPTION", "xmp_parse_no_description_rejected");

  // XXE / DOCTYPE / ENTITY
  rejects(packet_with("", "  <!DOCTYPE foo [<!ENTITY xxe SYSTEM \"file:///etc/passwd\">]>\n"),
          "XMP_XXE_REJECTED", "xmp_parse_xxe_doctype_rejected");
  rejects(packet_with("", "  <!ENTITY xxe SYSTEM \"file:///etc/passwd\">\n"),
          "XMP_XXE_REJECTED", "xmp_parse_xxe_entity_rejected");
  rejects(packet_with("", "  <!doctype foo SYSTEM \"http://evil.example/x.dtd\">\n"),
          "XMP_XXE_REJECTED", "xmp_parse_xxe_lowercase_doctype_rejected");
  rejects(packet_with("xmp:Label=\"&xxe;\""), "XMP_XML_BAD_ENTITY",
          "xmp_parse_undeclared_entity_in_attribute_rejected");
  rejects(packet_with("", "   <dc:subject><rdf:Bag><rdf:li>&nbsp;</rdf:li></rdf:Bag></dc:subject>\n"),
          "XMP_XML_BAD_ENTITY", "xmp_parse_unknown_named_entity_rejected");
  rejects(packet_with("", "   <dc:subject><rdf:Bag><rdf:li>a & b</rdf:li></rdf:Bag></dc:subject>\n"),
          "XMP_XML_BAD_ENTITY", "xmp_parse_bare_ampersand_rejected");

  // non-finite / range values on the wire
  rejects(packet_with("crs:Exposure2012=\"nan\""), "XMP_NON_FINITE",
          "xmp_parse_exposure_nan_rejected");
  rejects(packet_with("crs:Exposure2012=\"inf\""), "XMP_NON_FINITE",
          "xmp_parse_exposure_inf_rejected");
  rejects(packet_with("crs:Exposure2012=\"-Infinity\""), "XMP_NON_FINITE",
          "xmp_parse_exposure_neg_infinity_rejected");
  rejects(packet_with("crs:Exposure2012=\"1e999\""), "XMP_NON_FINITE",
          "xmp_parse_exposure_huge_exponent_rejected");
  rejects(packet_with("crs:Exposure2012=\"17\""), "XMP_EXPOSURE_RANGE",
          "xmp_parse_exposure_out_of_range_rejected");
  rejects(packet_with("crs:Temperature=\"60000\""), "XMP_TEMPERATURE_RANGE",
          "xmp_parse_temperature_out_of_range_rejected");
  rejects(packet_with("crs:Tint=\"-151\""), "XMP_TINT_RANGE",
          "xmp_parse_tint_out_of_range_rejected");
  rejects(packet_with("crs:WhiteBalance=\"Fluorescent\""), "XMP_WHITE_BALANCE_INVALID",
          "xmp_parse_white_balance_invalid_rejected");
  rejects(packet_with("xmp:Rating=\"6\""), "XMP_RATING_RANGE",
          "xmp_parse_rating_over_range_rejected");
  rejects(packet_with("xmp:Rating=\"-2\""), "XMP_RATING_RANGE",
          "xmp_parse_rating_under_range_rejected");
  rejects(packet_with("xmp:Rating=\"3.5\""), "XMP_RATING_RANGE",
          "xmp_parse_rating_fraction_rejected");
  rejects(packet_with("xmp:Rating=\"three\""), "XMP_RATING_RANGE",
          "xmp_parse_rating_text_rejected");
  rejects(packet_with("xmp:Label=\"Chartreuse\""), "XMP_LABEL_INVALID",
          "xmp_parse_label_invalid_rejected");
  rejects(packet_with("bt:PickFlag=\"maybe\""), "XMP_PICK_FLAG_INVALID",
          "xmp_parse_pick_flag_invalid_rejected");
  rejects(packet_with("xmp:Rating=\"-1\" bt:PickFlag=\"pick\""), "XMP_PICK_FLAG_CONFLICT",
          "xmp_parse_pick_conflict_minus_one_vs_pick");
  rejects(packet_with("xmp:Rating=\"3\" bt:PickFlag=\"reject\""), "XMP_PICK_FLAG_CONFLICT",
          "xmp_parse_pick_conflict_reject_vs_stars");
  rejects(packet_with("crs:HasCrop=\"Yes\""), "XMP_CROP_RANGE",
          "xmp_parse_hascrop_bool_rejected");
  rejects(packet_with("crs:HasCrop=\"True\" crs:CropLeft=\"0.7\" crs:CropRight=\"0.3\""),
          "XMP_CROP_BOUNDS", "xmp_parse_crop_inverted_rejected");
  rejects(packet_with("crs:HasCrop=\"True\" crs:CropTop=\"0.5\" crs:CropBottom=\"0.5\""),
          "XMP_CROP_BOUNDS", "xmp_parse_crop_degenerate_rejected");
  rejects(packet_with("crs:CropLeft=\"1.5\""), "XMP_CROP_RANGE",
          "xmp_parse_crop_outside_unit_rejected");
  rejects(packet_with("crs:CropAngle=\"46\""), "XMP_CROP_ANGLE_RANGE",
          "xmp_parse_crop_angle_over_rejected");
  rejects(packet_with("crs:HasCrop=\"True\" crs:CropTop=\"0.1\" crs:CropBottom=\"0.9\" "
                      "crs:CropLeft=\"0.1\" crs:CropRight=\"0.9\" crs:CropAngle=\"-46\""),
          "XMP_CROP_ANGLE_RANGE", "xmp_parse_crop_angle_negative_over_rejected");
}

static void test_xmp_tolerance() {
  std::string err;
  XmpSidecarData out;

  // Unknown attributes / elements from other namespaces are ignored, not fatal.
  const std::string foreign = packet_with(
      "crs:Exposure2012=\"+0.5\" crs:Contrast2012=\"-10\" xmp:Rating=\"2\" xmp:Label=\"Red\" "
      "bt:PickFlag=\"unflagged\" photoshop:Urgency=\"1\"",
      "   <foo:baz xmlns:foo=\"urn:example:foo\">text</foo:baz>\n");
  expect(parse_xmp_packet(foreign, out, err), "xmp_parse_ignores_unknown_namespaces", err);
  if (err.empty()) {
    expect(out.has_exposure && out.exposure_ev == 0.5f && out.rating == 2 && out.label == "Red",
           "xmp_parse_foreign_packet_values");
  }

  // Prefix-independent: fields resolve by local name, so a packet that uses
  // different prefixes still reads.
  const std::string other_prefixes =
      "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n"
      " <r:RDF xmlns:r=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n"
      "  <r:Description r:about=\"\"\n"
      "    xmlns:p1=\"http://ns.adobe.com/xap/1.0/\"\n"
      "    xmlns:p2=\"http://ns.adobe.com/camera-raw-settings/1.0/\"\n"
      "    xmlns:p3=\"https://blazingtable.app/ns/1.0/\"\n"
      "    p1:Rating=\"4\" p1:Label=\"Green\" p3:PickFlag=\"pick\"\n"
      "    p2:HasCrop=\"True\" p2:CropTop=\"0.2\" p2:CropLeft=\"0.25\"\n"
      "    p2:CropBottom=\"0.8\" p2:CropRight=\"0.75\" p2:CropAngle=\"1.5\"/>\n"
      " </r:RDF>\n</x:xmpmeta>\n";
  expect(parse_xmp_packet(other_prefixes, out, err), "xmp_parse_prefix_independent", err);
  expect(out.rating == 4 && out.label == "Green" && out.pick_flag == "pick" && out.has_crop &&
             out.crop_top == 0.2f && out.crop_left == 0.25f && out.crop_bottom == 0.8f &&
             out.crop_right == 0.75f && out.has_crop_angle && out.crop_angle_deg == 1.5f,
         "xmp_parse_prefix_independent_values");

  // crs:HasCrop="False" keeps has_crop false; a rect without HasCrop implies a crop.
  XmpSidecarData nf;
  expect(parse_xmp_packet(packet_with("crs:HasCrop=\"False\" crs:CropTop=\"0\" crs:CropLeft=\"0\" "
                                      "crs:CropBottom=\"1\" crs:CropRight=\"1\""),
                          nf, err) && !nf.has_crop,
         "xmp_has_crop_false_keeps_has_crop_false", err);
  XmpSidecarData implied;
  expect(parse_xmp_packet(packet_with("crs:CropTop=\"0.1\" crs:CropBottom=\"0.9\" "
                                      "crs:CropLeft=\"0.1\" crs:CropRight=\"0.9\""),
                          implied, err) && implied.has_crop,
         "xmp_crop_rect_without_hascrop_implies_crop", err);

  // Numeric entity references decode; a self-closed li contributes no keyword.
  XmpSidecarData ents;
  const std::string ent_xml = packet_with(
      "", "   <dc:subject><rdf:Bag><rdf:li>&#65;&#x42;</rdf:li><rdf:li/><rdf:li>Caf&#233;</rdf:li>"
          "</rdf:Bag></dc:subject>\n");
  expect(parse_xmp_packet(ent_xml, ents, err), "xmp_parse_numeric_entities", err);
  expect(ents.keywords.size() == 2 && ents.keywords[0] == "AB" &&
             ents.keywords[1] == "Caf\xc3\xa9",
         "xmp_parse_numeric_entities_decoded",
         ents.keywords.size() == 2 ? ents.keywords[0] + "|" + ents.keywords[1] : "count mismatch");

  // Comments, CDATA and processing instructions are tolerated.
  XmpSidecarData tolerated;
  const std::string tolerated_xml = packet_with(
      "xmp:Rating=\"1\"",
      "   <!-- generated by another tool -->\n"
      "   <dc:subject><rdf:Bag><rdf:li><![CDATA[raw <tag> & text]]></rdf:li></rdf:Bag></dc:subject>\n");
  expect(parse_xmp_packet(tolerated_xml, tolerated, err) && tolerated.rating == 1 &&
             tolerated.keywords.size() == 1 && tolerated.keywords[0] == "raw <tag> & text",
         "xmp_parse_comment_and_cdata_tolerated", err);
}

static void test_xmp_files(const std::string& dir) {
  namespace fs = std::filesystem;
  std::string err;
  const std::string path = dir + "/atomic.xmp";
  const XmpSidecarData d = full_data();

  expect(write_xmp_file(path, d, err), "xmp_atomic_write_new_file", err);
  const std::string first = read_file(path);
  expect(!first.empty() && contains(first, "<x:xmpmeta"), "xmp_atomic_write_produced_packet");
  expect(!fs::exists(path + ".tmp"), "xmp_atomic_write_no_tmp_left");
  XmpSidecarData back;
  expect(load_xmp_file(path, back, err) && same(d, back), "xmp_atomic_write_file_roundtrip", err);

  // An invalid packet must never truncate or damage the existing sidecar.
  XmpSidecarData bad;
  bad.rating = 9;
  expect(!write_xmp_file(path, bad, err) && err_is(err, "XMP_WRITE_FAILED"),
         "xmp_atomic_refuse_invalid_data", err);
  expect(contains(err, "XMP_RATING_RANGE"), "xmp_atomic_refuse_reports_code", err);
  expect(read_file(path) == first, "xmp_atomic_invalid_left_existing_file_intact");
  expect(!fs::exists(path + ".tmp"), "xmp_atomic_invalid_no_tmp_left");

  XmpSidecarData bad_crop;
  bad_crop.has_crop = true;
  bad_crop.crop_left = 0.9f;
  bad_crop.crop_right = 0.1f;
  expect(!write_xmp_file(path, bad_crop, err) && err_is(err, "XMP_WRITE_FAILED"),
         "xmp_atomic_refuse_inverted_crop", err);
  expect(read_file(path) == first, "xmp_atomic_inverted_crop_left_file_intact");

  // Parent directories are created for a nested sidecar path.
  const std::string nested = dir + "/nested/deeper/DSC00950.ARW.xmp";
  expect(write_xmp_file(nested, d, err), "xmp_atomic_write_creates_parent_dirs", err);
  expect(fs::exists(nested), "xmp_atomic_nested_file_exists");

  // SAFETY: a pre-existing symlink sitting on the legacy `<target>.tmp` name must
  // SAFETY: never be followed or written through: the writer uniques its temp file.
  std::error_code ec;
  const std::string victim = dir + "/symlink_victim.txt";
  const std::string link_tmp = path + ".tmp";
  fs::remove(link_tmp, ec);
  fs::remove(victim, ec);
  fs::create_symlink(victim, link_tmp, ec);
  expect(!ec && fs::is_symlink(link_tmp), "xmp_atomic_tmp_symlink_created",
         ec ? ec.message() : "");
  expect(write_xmp_file(path, d, err), "xmp_atomic_write_with_tmp_symlink", err);
  expect(!fs::exists(victim), "xmp_atomic_tmp_symlink_not_followed");
  expect(fs::is_symlink(link_tmp), "xmp_atomic_tmp_symlink_untouched");
  XmpSidecarData after_link;
  expect(load_xmp_file(path, after_link, err) && same(d, after_link),
         "xmp_atomic_target_valid_after_tmp_symlink", err);
  bool leftover_unique_tmp = false;
  for (const auto& e : fs::directory_iterator(dir)) {
    const std::string nm = e.path().filename().string();
    if (nm.rfind("atomic.xmp.tmp.", 0) == 0 && nm != "atomic.xmp.tmp") leftover_unique_tmp = true;
  }
  expect(!leftover_unique_tmp, "xmp_atomic_no_unique_tmp_left");
  fs::remove(link_tmp, ec);

  XmpSidecarData missing;
  expect(!load_xmp_file(dir + "/does-not-exist.xmp", missing, err) &&
             err_is(err, "XMP_READ_FAILED"),
         "xmp_load_missing_file_fails", err);

  // A file whose content is not an XMP packet fails loudly.
  const std::string junk = dir + "/junk.xmp";
  {
    std::ofstream out(junk, std::ios::binary | std::ios::trunc);
    out << "<not-xmp/>";
  }
  expect(!load_xmp_file(junk, missing, err) && err_is(err, "XMP_NOT_XMP_PACKET"),
         "xmp_load_non_xmp_file_fails", err);
}

static void test_pipe_bridge() {
  std::string err;

  // Default PipeState: exposure enabled at 0 EV, WB as-shot, no crop, no rotation.
  PipeState def;
  const XmpSidecarData bridge = xmp_from_pipe_state(def, nullptr);
  expect(bridge.has_exposure && bridge.exposure_ev == 0.0f, "pipe_default_has_exposure_zero");
  expect(bridge.has_white_balance && bridge.white_balance == "As Shot",
         "pipe_default_white_balance_as_shot");
  expect(!bridge.has_crop && !bridge.has_crop_angle, "pipe_default_no_crop_no_angle");
  expect(bridge.rating == 0 && bridge.pick_flag == "unflagged" && bridge.label.empty() &&
             bridge.keywords.empty(),
         "pipe_default_metadata_empty");

  // Metadata passes through from the cull sidecar.
  XmpSidecarData meta;
  meta.rating = 5;
  meta.label = "Blue";
  meta.pick_flag = "pick";
  meta.keywords = {"bridal", "iso 3200"};
  const XmpSidecarData with_meta = xmp_from_pipe_state(def, &meta);
  expect(with_meta.rating == 5 && with_meta.label == "Blue" && with_meta.pick_flag == "pick" &&
             with_meta.keywords == meta.keywords,
         "pipe_metadata_passthrough");

  // Full round trip through a packet: pipe -> xmp -> packet -> xmp -> pipe.
  PipeState st;
  st.exposure.ev = 1.5f;
  st.temperature.enabled = true;
  st.temperature.override_wb = true;
  st.crop.enabled = true;
  st.crop.cx = 0.1f;
  st.crop.cy = 0.2f;
  st.crop.cw = 0.8f;
  st.crop.ch = 0.9f;
  st.ashift.enabled = true;
  st.ashift.rotation = -3.5f;
  const XmpSidecarData x = xmp_from_pipe_state(st, &meta);
  expect(x.has_exposure && x.exposure_ev == 1.5f, "pipe_exposure_exported");
  expect(x.has_white_balance && x.white_balance == "Custom", "pipe_override_wb_exported_custom");
  expect(x.has_crop && x.crop_left == 0.1f && x.crop_top == 0.2f && x.crop_right == 0.8f &&
             x.crop_bottom == 0.9f,
         "pipe_crop_exported_with_rect_semantics");
  expect(x.has_crop_angle && x.crop_angle_deg == -3.5f, "pipe_ashift_rotation_exported");

  XmpSidecarData parsed;
  expect(parse_xmp_packet(serialize_xmp_packet(x), parsed, err), "pipe_roundtrip_packet_parses", err);
  PipeState st2;
  expect(apply_xmp_to_pipe_state(parsed, st2), "pipe_apply_reports_applied");
  expect(st2.exposure.enabled && st2.exposure.ev == 1.5f, "pipe_apply_exposure");
  expect(st2.temperature.enabled && st2.temperature.override_wb, "pipe_apply_custom_white_balance");
  expect(st2.crop.enabled && st2.crop.cx == 0.1f && st2.crop.cy == 0.2f && st2.crop.cw == 0.8f &&
             st2.crop.ch == 0.9f,
         "pipe_apply_crop_rect_semantics");
  expect(st2.ashift.enabled && st2.ashift.rotation == -3.5f, "pipe_apply_ashift_rotation");

  // Unset fields must not touch the pipe; non-finite values are ignored.
  XmpSidecarData empty;
  PipeState kept;
  kept.exposure.enabled = false;
  kept.exposure.ev = 0.75f;
  kept.crop.enabled = false;
  kept.ashift.enabled = false;
  expect(!apply_xmp_to_pipe_state(empty, kept), "pipe_apply_empty_reports_nothing_applied");
  expect(!kept.exposure.enabled && kept.exposure.ev == 0.75f && !kept.crop.enabled &&
             !kept.ashift.enabled,
         "pipe_apply_empty_leaves_pipe_untouched");

  XmpSidecarData nan_x;
  nan_x.has_exposure = true;
  nan_x.exposure_ev = std::numeric_limits<float>::quiet_NaN();
  PipeState kept2;
  kept2.exposure.ev = 0.75f;
  expect(!apply_xmp_to_pipe_state(nan_x, kept2) && kept2.exposure.ev == 0.75f,
         "pipe_apply_nan_exposure_ignored");

  XmpSidecarData bad_crop;
  bad_crop.has_crop = true;
  bad_crop.crop_left = 0.9f;
  bad_crop.crop_right = 0.1f;
  PipeState kept3;
  expect(!apply_xmp_to_pipe_state(bad_crop, kept3) && !kept3.crop.enabled,
         "pipe_apply_inverted_crop_ignored");

  // "Auto" and "As Shot" both map to non-override white balance.
  XmpSidecarData auto_wb;
  auto_wb.has_white_balance = true;
  auto_wb.white_balance = "Auto";
  PipeState kept4;
  kept4.temperature.enabled = false;
  kept4.temperature.override_wb = true;
  expect(apply_xmp_to_pipe_state(auto_wb, kept4) && kept4.temperature.enabled &&
             !kept4.temperature.override_wb,
         "pipe_apply_auto_white_balance_not_override");
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("FAIL missing_temp_dir\n");
    return 2;
  }
  const std::string dir = argv[1];
  test_sidecar_mode();
  test_xmp_roundtrip();
  test_xmp_rejections();
  test_xmp_tolerance();
  test_xmp_files(dir);
  test_pipe_bridge();
  std::printf("driver_failures=%d\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
'''

FOLD_MAIN_SRC = r'''
int main() {
  // Two enabled, unmasked exposures at +100 EV each: s = 2^100 is finite, but the
  // accumulated s_acc = 2^200 overflows float32 to +inf. Before the P21 guard the
  // fold still reported foldable because !(inf > 0.0f) is false.
  std::vector<bt::ExposureParams> ov(2);
  for (auto& e : ov) {
    e.enabled = true;
    e.ev = 100.0f;
    e.black = 0.0f;
  }
  const auto folded = bt::me::fold_exposure_stack(ov, false);
  const bool pre = bt::me_prefix::fold_exposure_stack(ov, false).foldable;
  int fails = 0;
  auto expect = [&](bool cond, const char* name) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ++fails;
  };
  expect(!folded.foldable, "fold_refuses_overflowing_s_acc");
  expect(pre, "prefix_fold_accepted_overflowing_s_acc");

  // A finite stack still folds: ev 1 + ev 2 = ev 3, black 0.5 + 0.25/2 = 0.625.
  std::vector<bt::ExposureParams> ok(2);
  ok[0].enabled = true;
  ok[0].ev = 1.0f;
  ok[0].black = 0.5f;
  ok[1].enabled = true;
  ok[1].ev = 2.0f;
  ok[1].black = 0.25f;
  const auto good = bt::me::fold_exposure_stack(ok, false);
  expect(good.foldable && good.count == 2, "fold_finite_stack_foldable");
  expect(good.eff.ev == 3.0f, "fold_finite_stack_ev_sum");
  expect(good.eff.black == 0.625f, "fold_finite_stack_black_accumulated");

  // Masked, partial-opacity and export-mask stacks still refuse to fold.
  std::vector<bt::ExposureParams> masked(2);
  masked[0].enabled = true;
  masked[0].ev = 0.5f;
  masked[1].enabled = true;
  masked[1].ev = 0.5f;
  masked[1].mask.enabled = true;
  masked[1].mask.shapes.push_back(bt::MaskShape{});
  expect(!bt::me::fold_exposure_stack(masked, false).foldable, "fold_refuses_masked_stack");

  std::vector<bt::ExposureParams> partial(2);
  partial[0].enabled = true;
  partial[0].ev = 0.5f;
  partial[1].enabled = true;
  partial[1].ev = 0.5f;
  partial[1].mask.has_blend = true;
  partial[1].mask.blend.blend_mode = 0x18u;
  partial[1].mask.blend.opacity = 50.0f;
  expect(!bt::me::fold_exposure_stack(partial, false).foldable, "fold_refuses_partial_opacity");

  expect(!bt::me::fold_exposure_stack(ok, true).foldable, "fold_refuses_export_masks");
  expect(!bt::me::fold_exposure_stack(std::vector<bt::ExposureParams>{}, false).foldable,
         "fold_refuses_empty_stack");

  // One exposure is never folded (nothing to fold).
  std::vector<bt::ExposureParams> single(1);
  single[0].enabled = true;
  single[0].ev = 1.0f;
  expect(!bt::me::fold_exposure_stack(single, false).foldable, "fold_refuses_single_exposure");

  std::printf("fold_failures=%d\n", fails);
  return fails == 0 ? 0 : 1;
}
'''

STUDIO_PROBE_SRC = r'''#import <Foundation/Foundation.h>
#import <CoreFoundation/CoreFoundation.h>
#include <cstdio>

// The exact boolean guard from src/studio/studio_graph.mm (P21): NSNumber covers
// both JSON numbers and JSON booleans, so the CF type id is what tells them apart.
static bool json_boolean_guard(id v) {
  return [v isKindOfClass:[NSNumber class]] &&
         CFGetTypeID((__bridge CFTypeRef)v) == CFBooleanGetTypeID();
}

// The pre-P21 guard, kept only to show it accepted JSON numbers.
static bool legacy_guard(id v) { return [v isKindOfClass:[NSNumber class]]; }

int main() {
  int fails = 0;
  auto expect = [&](bool cond, const char* name) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ++fails;
  };
  NSError* e = nil;
  NSData* numeric = [@"{\"one\": 1, \"zero\": 0, \"onef\": 1.0}"
                     dataUsingEncoding:NSUTF8StringEncoding];
  NSDictionary* np = [NSJSONSerialization JSONObjectWithData:numeric options:0 error:&e];
  if (!np) {
    std::printf("FAIL studio_probe_json_numeric_parse\n");
    return 2;
  }
  expect(!json_boolean_guard(np[@"one"]), "studio_guard_rejects_json_number_1");
  expect(!json_boolean_guard(np[@"zero"]), "studio_guard_rejects_json_number_0");
  expect(!json_boolean_guard(np[@"onef"]), "studio_guard_rejects_json_number_1_float");
  expect(legacy_guard(np[@"one"]), "studio_legacy_guard_accepted_json_number_1");

  NSData* bools = [@"{\"t\": true, \"f\": false}" dataUsingEncoding:NSUTF8StringEncoding];
  NSDictionary* bp = [NSJSONSerialization JSONObjectWithData:bools options:0 error:&e];
  if (!bp) {
    std::printf("FAIL studio_probe_json_bool_parse\n");
    return 2;
  }
  expect(json_boolean_guard(bp[@"t"]), "studio_guard_accepts_json_true");
  expect(json_boolean_guard(bp[@"f"]), "studio_guard_accepts_json_false");
  expect(json_boolean_guard(@YES), "studio_guard_accepts_nsnumber_yes");
  expect(json_boolean_guard(@NO), "studio_guard_accepts_nsnumber_no");
  expect(!json_boolean_guard(@1), "studio_guard_rejects_nsnumber_int_1");
  expect(!json_boolean_guard([NSNumber numberWithDouble:1.0]),
         "studio_guard_rejects_nsnumber_double_1");
  expect(!json_boolean_guard((id)[@"x" dataUsingEncoding:NSUTF8StringEncoding]),
         "studio_guard_rejects_nsstring");

  std::printf("studio_failures=%d\n", fails);
  return fails == 0 ? 0 : 1;
}
'''

SAM31_PROBE_SRC = r'''#include "silicon/sam31_cache_codec.mm"

// The stream codec references one tensor utility defined in sam31_tensor_utils.mm;
// it is not on the unpack path this probe exercises.
namespace bt { namespace sam31_detail {
void vectorized_fast_sigmoid_inplace(float* data, size_t n, std::vector<float>& scratch_neg,
                                     std::vector<float>& scratch_exp) {
  (void)data; (void)n; (void)scratch_neg; (void)scratch_exp;
}
}  // namespace sam31_detail
}  // namespace bt

#include <cstdio>
#include <cstring>

int main() {
  using namespace bt::sam31_detail;
  const int32_t f32 = static_cast<int32_t>(MLMultiArrayDataTypeFloat32);
  uint8_t buf[64];
  std::memset(buf, 0, sizeof(buf));
  int fails = 0;
  auto expect = [&](bool cond, const char* name) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ++fails;
  };

  // 2^31 * 2^31 = 2^62 elements; 2^62 * 4 bytes wraps size_t to 0, which equals a
  // zero byte_len. Before the guard this passed the length check.
  uint32_t craft_elem_sz[8] = {2147483648u, 2147483648u, 0, 0, 0, 0, 0, 0};
  MLMultiArray* a = unpack_multiarray_from_bytes(2, craft_elem_sz, f32, buf, size_t(0));
  expect(a == nil, "sam31_reject_elem_sz_mul_overflow");

  // 65536^5 = 2^80 wraps total_elems to 0 on a 64-bit size_t.
  uint32_t craft_elems[8] = {65536u, 65536u, 65536u, 65536u, 65536u, 0, 0, 0};
  MLMultiArray* b = unpack_multiarray_from_bytes(5, craft_elems, f32, buf, size_t(0));
  expect(b == nil, "sam31_reject_total_elems_overflow");

  // 2^31 * 2^31 * 2 = 2^63 elements * 4 bytes also wraps to 0.
  uint32_t craft_elem_sz2[8] = {2147483648u, 2147483648u, 2u, 0, 0, 0, 0, 0};
  MLMultiArray* c = unpack_multiarray_from_bytes(3, craft_elem_sz2, f32, buf, size_t(0));
  expect(c == nil, "sam31_reject_elem_sz_mul_overflow_rank3");

  // A legitimate shape still unpacks.
  uint32_t ok_dims[8] = {2u, 3u, 0, 0, 0, 0, 0, 0};
  MLMultiArray* d = unpack_multiarray_from_bytes(2, ok_dims, f32, buf, size_t(24));
  expect(d != nil, "sam31_accept_valid_shape_2x3_f32");
  expect(d != nil && d.shape[0].integerValue == 2 && d.shape[1].integerValue == 3,
         "sam31_valid_shape_retained");
  expect(unpack_multiarray_from_bytes(2, ok_dims, f32, buf, size_t(23)) == nil,
         "sam31_reject_wrong_byte_len");

  std::printf("sam31_failures=%d\n", fails);
  return fails == 0 ? 0 : 1;
}
'''

SAM31_PREFIX_PATCH = [
    ("  if (total_elems > SIZE_MAX / size_t(dims[d])) return nil;\n", ""),
    ("  if (total_elems > SIZE_MAX / elem_sz || total_elems * elem_sz != byte_len) return nil;",
     "  if (total_elems * elem_sz != byte_len) return nil;"),
]


def extract_function(text: str, marker: str) -> str:
    i = text.index(marker)
    j = text.index("{", i)
    depth = 0
    k = j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[i:k + 1]
        k += 1
    raise AssertionError(f"unbalanced braces after {marker!r}")


def run_probe(name: str, r: subprocess.CompletedProcess, required: list[str]) -> None:
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("PASS ") or line.startswith("FAIL "):
            check(f"{name}_{line.split(' ', 1)[1]}", line.startswith("PASS "))
    for needle in required:
        check(f"{name}_printed_{needle}", needle in r.stdout, r.stdout[-200:])
    check(f"{name}_exit_zero", r.returncode == 0, (r.stderr or r.stdout)[-300:] or "clean")


def main() -> int:
    BASE.mkdir(parents=True, exist_ok=True)
    clang = shutil.which("clang++")
    check("clangxx_available", clang is not None, clang or "clang++ not on PATH")
    if not clang:
        print(f"P21 W1 B: passed={PASS} failed={FAIL}", flush=True)
        return 1

    # WHY: compile the shipped codec itself (not a replica) as plain C++17 + link a driver.
    driver = BASE / "xmp_driver.cpp"
    driver.write_text(XMP_DRIVER_SRC)
    common = ["-std=c++17", "-O1", "-fno-fast-math", "-Wall", "-Wextra", "-Werror",
              "-I", str(ROOT / "src")]
    objs = []
    for unit in ("core/sidecar_mode.cpp", "core/xmp_sidecar.cpp"):
        obj = BASE / (pathlib.Path(unit).stem + ".o")
        rc, out, err = run([clang, *common, "-c", str(ROOT / "src" / unit), "-o", str(obj)])
        check(f"source_compiles_clean_{pathlib.Path(unit).stem}", rc == 0 and "warning:" not in err,
              (err or out)[-300:] or "no warnings")
        objs.append(obj)
    binary = BASE / "xmp_driver"
    rc, out, err = run([clang, *common, str(driver), *[str(o) for o in objs], "-o", str(binary)])
    check("driver_compiles_clean", rc == 0 and "warning:" not in err,
          (err or out)[-400:] or "no warnings")
    if rc == 0:
        work = BASE / "files"
        work.mkdir(exist_ok=True)
        for stale in work.glob("*"):
            if stale.is_file():
                stale.unlink()
        r = subprocess.run([str(binary), str(work)], capture_output=True, text=True, timeout=300)
        run_probe("xmp", r, ["driver_failures=0"])

    # WHY: extract the shipped fold_exposure_stack verbatim; the prefix copy proves discrimination.
    helpers = (ROOT / "src/metal/metal_engine_helpers.mm").read_text()
    mask_fn = extract_function(helpers, "bool mask_has_active(const ModuleMask& m) {")
    fold_fn = extract_function(
        helpers, "ExposureFold fold_exposure_stack(const std::vector<ExposureParams>& list")
    check("fold_source_extracted", "std::exp2(ep.ev)" in fold_fn and "s_acc" in fold_fn)
    check("fold_source_has_isfinite_s_acc_guard", "!std::isfinite(s_acc)" in fold_fn,
          "guard must sit in the final acceptance condition")
    check("fold_source_guard_before_acceptance",
          fold_fn.index("!std::isfinite(s_acc)") < fold_fn.index("out.foldable = true"))
    prefix_fold = fold_fn.replace("|| !std::isfinite(s_acc) ||", "||")
    check("fold_prefix_variant_built", prefix_fold != fold_fn)

    fold_probe = BASE / "fold_probe.cpp"
    fold_probe.write_text(
        "#include \"core/types.h\"\n"
        "#include <cmath>\n#include <cstdio>\n#include <string>\n#include <vector>\n\n"
        "namespace bt { namespace me {\n"
        "struct ExposureFold { bool foldable = false; size_t count = 0; ExposureParams eff{}; };\n"
        + mask_fn + "\n" + fold_fn + "\n}  // namespace me\n}\n\n"
        "namespace bt { namespace me_prefix {\n"
        "struct ExposureFold { bool foldable = false; size_t count = 0; ExposureParams eff{}; };\n"
        + mask_fn + "\n" + prefix_fold + "\n}  // namespace me_prefix\n}\n"
        + FOLD_MAIN_SRC
    )
    fold_bin = BASE / "fold_probe"
    rc, out, err = run([clang, *common, str(fold_probe), "-o", str(fold_bin)])
    check("fold_probe_compiles_clean", rc == 0 and "warning:" not in err,
          (err or out)[-400:] or "no warnings")
    if rc == 0:
        r = subprocess.run([str(fold_bin)], capture_output=True, text=True, timeout=120)
        run_probe("fold", r, ["fold_failures=0"])

    # WHY: the shipped stream codec is compiled into the probe with UBSan overflow checking on.
    codec_src = (ROOT / "src/silicon/sam31_cache_codec.mm").read_text()
    check("sam31_source_has_elems_guard",
          "total_elems > SIZE_MAX / size_t(dims[d])" in codec_src)
    check("sam31_source_has_elem_sz_guard",
          "total_elems > SIZE_MAX / elem_sz || total_elems * elem_sz != byte_len" in codec_src)
    sam_probe = BASE / "sam31_probe.mm"
    sam_probe.write_text(SAM31_PROBE_SRC)
    ubsan = ["-fsanitize=unsigned-integer-overflow",
             "-fno-sanitize-recover=unsigned-integer-overflow"]
    sam_bin = BASE / "sam31_probe"
    sam_cmd = [clang, "-std=c++20", "-O1", "-fno-fast-math", "-fobjc-arc", *ubsan,
               "-I", str(ROOT / "src"), str(sam_probe),
               "-framework", "Foundation", "-framework", "CoreML", "-lz",
               "-o", str(sam_bin)]
    rc, out, err = run(sam_cmd)
    check("sam31_probe_compiles_clean", rc == 0, (err or out)[-400:] or "clean")
    if rc == 0:
        r = subprocess.run([str(sam_bin)], capture_output=True, text=True, timeout=300)
        run_probe("sam31", r, ["sam31_failures=0"])
        check("sam31_probe_no_unsigned_overflow", "unsigned integer overflow" not in r.stderr,
              r.stderr[-300:] or "clean")

        # WHY: a guard-stripped copy must trap, proving the new SIZE_MAX guards are the fix.
        pre_dir = BASE / "sam31_prefix"
        pre_dir.mkdir(exist_ok=True)
        patched = codec_src
        for idx, (old, new) in enumerate(SAM31_PREFIX_PATCH):
            check(f"sam31_prefix_patch_{idx}_applied", old in patched)
            patched = patched.replace(old, new)
        pre_codec = pre_dir / "sam31_cache_codec.mm"
        pre_codec.write_text(patched)
        pre_probe = pre_dir / "sam31_probe.mm"
        pre_probe.write_text(SAM31_PROBE_SRC.replace(
            "#include \"silicon/sam31_cache_codec.mm\"", f"#include \"{pre_codec}\""))
        pre_bin = pre_dir / "sam31_probe"
        pre_cmd = [clang, "-std=c++20", "-O1", "-fno-fast-math", "-fobjc-arc", *ubsan,
                   "-I", str(ROOT / "src"), str(pre_probe),
                   "-framework", "Foundation", "-framework", "CoreML", "-lz",
                   "-o", str(pre_bin)]
        rc2, out2, err2 = run(pre_cmd)
        check("sam31_prefix_probe_compiles", rc2 == 0, (err2 or out2)[-400:] or "clean")
        if rc2 == 0:
            r2 = subprocess.run([str(pre_bin)], capture_output=True, text=True, timeout=300)
            check("sam31_prefix_probe_traps_unsigned_overflow",
                  "unsigned integer overflow" in r2.stderr, r2.stderr[-300:])

    # WHY: the CF type-id guard is checked in source and exercised against real JSON booleans.
    graph_src = (ROOT / "src/studio/studio_graph.mm").read_text()
    bool_guard = "CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID()"
    start = (graph_src.index('if (pm.type == "boolean") {')
             if 'if (pm.type == "boolean") {' in graph_src else -1)
    bool_body = graph_src[start:start + 1000] if start >= 0 else ""
    check("studio_graph_boolean_branch_found", bool(bool_body), bool_body[:120])
    check("studio_graph_boolean_guard_present",
          bool_guard in bool_body and "isKindOfClass:[NSNumber class]" in bool_body)
    check("studio_graph_boolean_guard_rejects_before_boolvalue",
          bool_guard in bool_body and "boolValue" in bool_body and
          bool_body.index(bool_guard) < bool_body.index("boolValue"))
    probe = BASE / "studio_probe.mm"
    probe.write_text(STUDIO_PROBE_SRC)
    studio_bin = BASE / "studio_probe"
    studio_cmd = [clang, "-std=c++20", "-O1", "-fno-fast-math", "-fobjc-arc",
                  "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "src"), str(probe),
                  "-framework", "Foundation", "-framework", "CoreFoundation",
                  "-o", str(studio_bin)]
    rc, out, err = run(studio_cmd)
    check("studio_probe_compiles_clean", rc == 0, (err or out)[-400:] or "clean")
    if rc == 0:
        r = subprocess.run([str(studio_bin)], capture_output=True, text=True, timeout=120)
        run_probe("studio", r, ["studio_failures=0"])

    # WHY: none of the touched files may still claim the build enables fast-math.
    comment_files = ["src/core/module_catalog_codec.cpp", "src/core/module_catalog_lower.cpp",
                     "src/silicon/neural_denoise_sr.mm", "src/studio/grade_graph.cpp"]
    fast_rx = re.compile(r"fast[- ]math|finite[- ]math")
    for rel in comment_files:
        text = (ROOT / rel).read_text()
        bad = fast_rx.findall(text)
        check(f"no_fast_math_claim_{pathlib.Path(rel).stem}", not bad, str(bad[:3]))

    # WHY: no tracked file may carry an absolute workstation path.
    touched = [
        "src/core/sidecar_mode.h", "src/core/sidecar_mode.cpp",
        "src/core/xmp_sidecar.h", "src/core/xmp_sidecar.cpp",
        "src/metal/metal_engine_helpers.mm", "src/silicon/sam31_cache_codec.mm",
        "src/studio/studio_graph.mm",
        *comment_files,
        "tests/test_p21_xmp_and_p20_fixes.py",
    ]
    path_rx = re.compile("/" + "Users/|/" + "Volumes/|/" + "home/[A-Za-z]|/" + "root/")
    for rel in touched:
        p = ROOT / rel
        check(f"touched_file_exists_{p.name}", p.is_file())
        found = path_rx.findall(p.read_text())
        check(f"no_workstation_path_{p.name}", not found, str(found[:3]))

    print(f"P21 W1 B xmp + p20 fixes: passed={PASS} failed={FAIL}", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
