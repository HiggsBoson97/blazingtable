#include "core/decisional_crop_styles.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace bt {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Step 0 hs-decide-1-flash (MLX Q8) unresolved noul band (kept local so this TU
// stays free of any cull_policy.h dependency).
constexpr float kNoulBandLow = 0.35f;
constexpr float kNoulBandHigh = 0.65f;

float finite_or(float v, float fallback) { return std::isfinite(v) ? v : fallback; }
float clampf(float v, float lo, float hi) {
  if (!std::isfinite(v)) return lo;
  return v < lo ? lo : (v > hi ? hi : v);
}
float clamp01(float v) { return clampf(v, 0.0f, 1.0f); }

std::string fmt2(float v) {
  if (!std::isfinite(v)) v = 0.0f;
  if (std::fabs(v) < 5e-5f) v = 0.0f;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(v));
  return std::string(buf);
}

std::string fmt3(float v) {
  if (!std::isfinite(v)) v = 0.0f;
  if (std::fabs(v) < 5e-4f) v = 0.0f;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.3f", static_cast<double>(v));
  return std::string(buf);
}

std::string fmt4(float v) {
  if (!std::isfinite(v)) v = 0.0f;
  if (std::fabs(v) < 5e-5f) v = 0.0f;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.4f", static_cast<double>(v));
  return std::string(buf);
}

std::string json_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else if (c == '\n') {
      o += "\\n";
    } else if (c == '\r') {
      o += "\\r";
    } else if (c == '\t') {
      o += "\\t";
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
      o += buf;
    } else {
      o += c;
    }
  }
  return o;
}

uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ULL;
  for (char c : s) {
    h ^= static_cast<unsigned char>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

struct Box {
  float x0 = 0.0f;
  float y0 = 0.0f;
  float x1 = 1.0f;
  float y1 = 1.0f;
  bool valid() const { return x1 - x0 > 1e-4f && y1 - y0 > 1e-4f; }
};

// Normalizes an x/y/w/h box into [0,1]; returns false when it carries no area.
bool sanitize_box(const float* xywh, Box& out) {
  if (xywh == nullptr) return false;
  const float x = finite_or(xywh[0], 0.0f);
  const float y = finite_or(xywh[1], 0.0f);
  const float w = finite_or(xywh[2], 0.0f);
  const float h = finite_or(xywh[3], 0.0f);
  if (!(w > 0.0f) || !(h > 0.0f)) return false;
  const float x0 = clamp01(std::min(x, x + w));
  const float y0 = clamp01(std::min(y, y + h));
  const float x1 = clamp01(std::max(x, x + w));
  const float y1 = clamp01(std::max(y, y + h));
  if (x1 - x0 <= 1e-4f || y1 - y0 <= 1e-4f) return false;
  out = Box{x0, y0, x1, y1};
  return true;
}

CropRect finalize_rect(const CropRect& in) {
  CropRect r;
  r.x0 = clamp01(finite_or(in.x0, 0.0f));
  r.y0 = clamp01(finite_or(in.y0, 0.0f));
  r.x1 = clamp01(finite_or(in.x1, 1.0f));
  r.y1 = clamp01(finite_or(in.y1, 1.0f));
  if (r.x1 < r.x0) std::swap(r.x0, r.x1);
  if (r.y1 < r.y0) std::swap(r.y0, r.y1);
  const float min_span = 0.02f;
  if (r.x1 - r.x0 < min_span) {
    const float c = 0.5f * (r.x0 + r.x1);
    r.x0 = clampf(c - 0.5f * min_span, 0.0f, 1.0f - min_span);
    r.x1 = r.x0 + min_span;
  }
  if (r.y1 - r.y0 < min_span) {
    const float c = 0.5f * (r.y0 + r.y1);
    r.y0 = clampf(c - 0.5f * min_span, 0.0f, 1.0f - min_span);
    r.y1 = r.y0 + min_span;
  }
  return r;
}

std::string aspect_label(float ar) {
  struct Known {
    float ratio;
    const char* label;
  };
  static const Known kKnown[] = {
      {1.0f, "1:1"},        {1.5f, "3:2"},        {2.0f / 3.0f, "2:3"}, {4.0f / 3.0f, "4:3"},
      {3.0f / 4.0f, "3:4"}, {0.8f, "4:5"},        {1.25f, "5:4"},       {16.0f / 9.0f, "16:9"},
      {9.0f / 16.0f, "9:16"},
  };
  for (const auto& k : kKnown) {
    if (std::fabs(ar - k.ratio) <= 0.015f * std::max(1.0f, k.ratio)) return k.label;
  }
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.3f", static_cast<double>(ar));
  return std::string(buf);
}

// Largest same-aspect safe rectangle inside a frame rotated by tilt_deg:
// guarantees zero black corners after straightening. For a crop a x b mapped
// into the rotated source, a*c + b*s <= W and a*s + b*c <= H. With the frame
// aspect r = W/H and fx = fy = f (fractions of W and H) this gives
//   f <= r / (r*c + s)  and  f <= 1 / (r*s + c).
Box inscribed_safe_box(float tilt_deg, float frame_aspect) {
  if (tilt_deg <= 0.0f) return Box{0.0f, 0.0f, 1.0f, 1.0f};
  const double th = static_cast<double>(tilt_deg) * kPi / 180.0;
  const double c = std::cos(th);
  const double s = std::sin(th);
  const double r = static_cast<double>(frame_aspect);
  const double f = std::min(r / (r * c + s), 1.0 / (r * s + c));
  const float ff = clampf(static_cast<float>(f), 0.05f, 1.0f);
  return Box{0.5f - 0.5f * ff, 0.5f - 0.5f * ff, 0.5f + 0.5f * ff, 0.5f + 0.5f * ff};
}

// Places an aspect_ar crop inside the safe box, anchored so the focus box sits
// at (anchor_x, anchor_y) of the crop, growing the zoom just enough that faces
// fit with a safety margin.
CropRect place_crop(float aspect_ar, float zoom, float anchor_x, float anchor_y,
                    const Box& focus, const Box& safe, float W, float H) {
  const float safe_w_px = std::max(1.0f, (safe.x1 - safe.x0) * W);
  const float safe_h_px = std::max(1.0f, (safe.y1 - safe.y0) * H);
  float max_w, max_h;
  if (safe_w_px / safe_h_px >= aspect_ar) {
    max_h = safe_h_px;
    max_w = aspect_ar * max_h;
  } else {
    max_w = safe_w_px;
    max_h = max_w / aspect_ar;
  }
  zoom = clampf(zoom, 0.05f, 1.0f);
  const float margin = 0.06f;
  const float fw_px = std::max(1e-3f, (focus.x1 - focus.x0) * W);
  const float fh_px = std::max(1e-3f, (focus.y1 - focus.y0) * H);
  const float need_w = fw_px / std::max(0.1f, 1.0f - 2.0f * margin);
  const float need_h = fh_px / std::max(0.1f, 1.0f - 2.0f * margin);
  const float fit_zoom = std::max(need_w / std::max(1.0f, max_w), need_h / std::max(1.0f, max_h));
  zoom = clampf(std::max(zoom, fit_zoom), 0.05f, 1.0f);
  const float pw = std::max(1.0f, max_w * zoom);
  const float ph = std::max(1.0f, max_h * zoom);
  const float fcx = 0.5f * (focus.x0 + focus.x1) * W;
  const float fcy = 0.5f * (focus.y0 + focus.y1) * H;
  float left = fcx - anchor_x * pw;
  float top = fcy - anchor_y * ph;
  const float min_left = safe.x0 * W;
  const float max_left = safe.x1 * W - pw;
  const float min_top = safe.y0 * H;
  const float max_top = safe.y1 * H - ph;
  if (max_left >= min_left) left = clampf(left, min_left, max_left); else left = min_left;
  if (max_top >= min_top) top = clampf(top, min_top, max_top); else top = min_top;
  return finalize_rect(CropRect{left / W, top / H, (left + pw) / W, (top + ph) / H});
}

float focus_margin_score(const CropRect& r, const Box& f) {
  const float area = std::max(1e-6f, (f.x1 - f.x0) * (f.y1 - f.y0));
  const float ix = std::max(0.0f, std::min(r.x1, f.x1) - std::max(r.x0, f.x0));
  const float iy = std::max(0.0f, std::min(r.y1, f.y1) - std::max(r.y0, f.y0));
  const float inside = clamp01((ix * iy) / area);
  const float m_left = f.x0 - r.x0;
  const float m_right = r.x1 - f.x1;
  const float m_top = f.y0 - r.y0;
  const float m_bottom = r.y1 - f.y1;
  const float min_margin = std::min(std::min(m_left, m_right), std::min(m_top, m_bottom));
  const float min_dim = std::max(1e-4f, std::min(crop_rect_width(r), crop_rect_height(r)));
  const float m_norm = clamp01(min_margin / (0.06f * min_dim));
  return clampf(0.7f * inside + 0.3f * m_norm, 0.0f, 1.0f);
}

std::string make_criteria_json(const std::string& text, const std::string& asset, bool asset_slots) {
  std::string s = "[{\"type\": \"text\", \"text\": \"" + json_escape(text) + "\"}";
  if (asset_slots) s += ", {\"type\": \"image\", \"asset\": \"" + json_escape(asset) + "\"}";
  s += "]";
  return s;
}

}  // namespace

float crop_rect_width(const CropRect& r) { return r.x1 - r.x0; }
float crop_rect_height(const CropRect& r) { return r.y1 - r.y0; }

bool crop_rect_valid(const CropRect& r) {
  return std::isfinite(r.x0) && std::isfinite(r.y0) && std::isfinite(r.x1) && std::isfinite(r.y1) &&
         r.x0 >= 0.0f && r.y0 >= 0.0f && r.x1 <= 1.0f + 1e-5f && r.y1 <= 1.0f + 1e-5f &&
         r.x1 - r.x0 > 1e-4f && r.y1 - r.y0 > 1e-4f;
}

float horizon_straighten_correction_deg(float horizon_angle_deg) {
  const float angle = finite_or(horizon_angle_deg, 0.0f);
  const float tilt = std::fabs(angle);
  if (tilt <= kHorizonDeadbandDeg) return 0.0f;
  const float bounded = clampf(tilt, 0.0f, 15.0f);
  return angle > 0.0f ? -bounded : bounded;
}

std::string crop_op_json_for_rect(const CropRect& rect) {
  const CropRect r = finalize_rect(rect);
  return "{\"op\":\"crop\",\"enabled\":true,\"params\":{\"cx\":" + fmt4(r.x0) +
         ",\"cy\":" + fmt4(r.y0) + ",\"cw\":" + fmt4(r.x1) + ",\"ch\":" + fmt4(r.y1) + "}}";
}

std::string crop_option_image_asset(const std::string& frame_id, const std::string& option_id) {
  const std::string f = frame_id.empty() ? std::string("frame") : frame_id;
  const std::string o = option_id.empty() ? std::string("original") : option_id;
  return "asset://frame/" + f + "/crop/" + o + ".png";
}

std::vector<CropCandidate> generate_crop_candidates(const CropCandidateRequest& req) {
  std::vector<CropCandidate> out;
  if (req.image_w <= 0 || req.image_h <= 0) return out;
  const float W = static_cast<float>(req.image_w);
  const float H = static_cast<float>(req.image_h);
  const float frame_aspect = W / H;
  const bool landscape = W >= H;

  // Focus box: union of face boxes when present, else the subject box, else a
  // neutral centre box so composition candidates still exist.
  Box focus;
  bool have_focus = false;
  if (!req.face_boxes.empty()) {
    Box uni;
    bool first = true;
    for (const auto& fb : req.face_boxes) {
      Box b;
      if (!sanitize_box(fb.data(), b)) continue;
      if (first) {
        uni = b;
        first = false;
      } else {
        uni.x0 = std::min(uni.x0, b.x0);
        uni.y0 = std::min(uni.y0, b.y0);
        uni.x1 = std::max(uni.x1, b.x1);
        uni.y1 = std::max(uni.y1, b.y1);
      }
    }
    if (!first && uni.valid()) {
      focus = uni;
      have_focus = true;
    }
  }
  Box subject;
  const bool have_subject =
      req.has_subject_box && sanitize_box(req.subject_box, subject) && subject.valid();
  if (!have_focus && have_subject) {
    focus = subject;
    have_focus = true;
  }
  if (!have_focus) {
    focus = Box{0.35f, 0.34f, 0.65f, 0.68f};
    have_focus = true;
  }
  const Box& subj = have_subject ? subject : focus;

  // Horizon straighten: bounded counter-rotation and its inscribed safe frame.
  const float angle_deg = finite_or(req.horizon_angle_deg, 0.0f);
  const float correction = horizon_straighten_correction_deg(angle_deg);
  const float tilt = std::fabs(correction);
  const Box safe = inscribed_safe_box(tilt, frame_aspect);
  const bool leveled = tilt > 0.0f;

  const float subj_cx = 0.5f * (subj.x0 + subj.x1);
  const float subj_cy = 0.5f * (subj.y0 + subj.y1);

  auto emit = [&](const std::string& id, const std::string& label, float aspect_ar, float zoom,
                  float anchor_x, float anchor_y, const std::string& aspect_override,
                  const std::string& rationale) {
    CropCandidate c;
    c.id = id;
    c.label = label;
    c.aspect_ratio = aspect_ar;
    c.aspect = aspect_override.empty() ? aspect_label(aspect_ar) : aspect_override;
    c.rect = place_crop(aspect_ar, zoom, anchor_x, anchor_y, focus, safe, W, H);
    c.safe_margin_score = focus_margin_score(c.rect, focus);
    c.horizon_straightened = leveled;
    c.applied_angle_deg = correction;
    c.rationale = rationale;
    c.crop_op_json = crop_op_json_for_rect(c.rect);
    out.push_back(std::move(c));
  };

  // 1. Original framing (re-leveled inside the inscribed safe rect when tilted).
  emit("original_leveled", "Original framing (leveled)", frame_aspect, 1.0f, 0.5f, 0.5f,
       aspect_label(frame_aspect),
       leveled ? "full original framing re-leveled inside the inscribed safe rectangle"
               : "full original framing kept untouched");

  // 2. Rule-of-thirds subject placement.
  {
    const float aspect_ar = landscape ? 3.0f / 2.0f : 2.0f / 3.0f;
    const float ax = subj_cx < 0.5f ? 1.0f / 3.0f : 2.0f / 3.0f;
    const float ay = subj_cy < 0.5f ? 1.0f / 3.0f : 2.0f / 3.0f;
    emit("rule_of_thirds_subject", "Rule-of-thirds subject", aspect_ar, 0.90f, ax, ay,
         aspect_label(aspect_ar),
         "subject anchored on the nearest rule-of-thirds intersection");
  }

  // 3. Tight portrait / hero crop (grows the zoom until faces fit with margin).
  {
    const float aspect_ar = landscape ? 4.0f / 3.0f : 4.0f / 5.0f;
    const bool has_faces = !req.face_boxes.empty();
    emit("tight_portrait_or_hero", landscape ? "Tight hero crop" : "Tight portrait", aspect_ar,
         0.62f, 0.5f, 0.5f, aspect_label(aspect_ar),
         has_faces ? "tight crop fitted to the face union so no head is clipped"
                   : "tight crop centred on the subject with a safety margin");
  }

  // 4. Orientation-matched editorial crop: 16:9 wide or classic 4:5.
  if (landscape) {
    emit("wide_editorial_16x9", "Wide editorial 16:9", 16.0f / 9.0f, 0.95f, 0.5f, 0.46f, "16:9",
         "cinematic 16:9 editorial frame with headroom above the subject");
  } else {
    emit("classic_4x5", "Classic 4:5", 4.0f / 5.0f, 0.94f, 0.5f, 0.5f, "4:5",
         "classic 4:5 portrait frame centred on the subject");
  }

  // 5. Square social crop only when a subject box was supplied (3–5 candidates).
  if (have_subject) {
    emit("square_social_1x1", "Square social 1:1", 1.0f, 0.88f, 0.5f, 0.5f, "1:1",
         "square 1:1 social frame centred on the given subject box");
  }
  return out;
}

bool crop_candidates_all_valid(const std::vector<CropCandidate>& candidates) {
  for (const auto& c : candidates) {
    if (!crop_rect_valid(c.rect)) return false;
    if (!(c.safe_margin_score >= 0.0f && c.safe_margin_score <= 1.0f)) return false;
  }
  return true;
}

std::string build_crop_choice_question_json(const std::string& frame_id,
                                            const std::string& question_id,
                                            const std::vector<CropCandidate>& candidates,
                                            bool include_asset_slots) {
  const size_t n = candidates.size();
  const size_t rotation =
      n > 0 ? static_cast<size_t>(fnv1a(question_id.empty() ? frame_id : question_id) % n) : 0;

  std::string os;
  os.reserve(512 + n * 460);
  os += "{\n";
  os += "  \"schema\": \"bt.jev.choice.v1\",\n";
  os += "  \"question_id\": \"" +
        json_escape(question_id.empty() ? std::string("crop.choice") : question_id) + "\",\n";
  os += "  \"frame_id\": \"" + json_escape(frame_id) + "\",\n";
  os += "  \"type\": \"choice\",\n";
  os += "  \"prompt\": \"Which crop composition best serves this frame? Reply with one option id, or \\\"none\\\" to keep the original framing.\",\n";
  os += "  \"asset_slots\": " + std::string(include_asset_slots ? "true" : "false") + ",\n";
  os += "  \"options\": [\n";
  for (size_t k = 0; k < n; ++k) {
    const CropCandidate& c = candidates[(k + rotation) % n];
    os += "    {\"id\": \"" + json_escape(c.id) + "\", \"label\": \"" + json_escape(c.label) + "\"";
    os += ", \"aspect\": \"" + json_escape(c.aspect) + "\"";
    os += ", \"aspect_ratio\": " + fmt3(c.aspect_ratio);
    os += ", \"safe_margin_score\": " + fmt3(c.safe_margin_score);
    os += ", \"horizon_straightened\": " + std::string(c.horizon_straightened ? "true" : "false");
    os += ", \"applied_angle_deg\": " + fmt3(c.applied_angle_deg);
    os += ", \"rationale\": \"" + json_escape(c.rationale) + "\"";
    const std::string asset = crop_option_image_asset(frame_id, c.id);
    const std::string text = c.label + " (" + c.aspect + "): " + c.rationale;
    os += ", \"criteria\": " + make_criteria_json(text, asset, include_asset_slots);
    os += ", \"crop_op\": " + c.crop_op_json + "}";
    os += ",\n";
  }
  {
    const std::string asset =
        "asset://frame/" + (frame_id.empty() ? std::string("frame") : frame_id) + "/original.png";
    const std::string text = "Keep the original framing (no crop)";
    os += "    {\"id\": \"none\", \"label\": \"" + text + "\", \"is_escape\": true";
    os += ", \"criteria\": " + make_criteria_json(text, asset, include_asset_slots);
    os += ", \"crop_op\": null}\n";
  }
  os += "  ],\n";
  os += "  \"escape_option\": \"none\",\n";
  os += "  \"escape_appended_last\": true,\n";
  os += "  \"ordering\": {\"policy\": \"embedded_image_criteria\", \"rotation\": " +
        std::to_string(rotation) + "},\n";
  os += "  \"consume_by\": \"explicit_option_id\"\n";
  os += "}\n";
  return os;
}

// ---------------------------------------------------------------------------
// Curated parametric style library.
// ---------------------------------------------------------------------------

const std::vector<CuratedStyle>& curated_styles() {
  static const std::vector<CuratedStyle> styles = {
      {"clean-natural", "Clean Natural",
       "True-to-life colour with a gentle vibrance lift and light capture sharpening.",
       {"portrait", "landscape", "editorial", "golden"}, 0.50f, true,
       "["
       "{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":0.05}},"
       "{\"op\":\"colorbalancergb\",\"enabled\":true,\"params\":{\"contrast\":0.06,\"vibrance\":0.10}},"
       "{\"op\":\"sharpen\",\"enabled\":true,\"params\":{\"amount\":0.22,\"threshold\":0.45}}"
       "]"},
      {"warm-editorial", "Warm Editorial",
       "Warm highlights, cool shadows and a muted contrast curve for editorial portraits.",
       {"portrait", "editorial", "golden"}, 0.55f, true,
       "["
       "{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":0.10}},"
       "{\"op\":\"colorbalancergb\",\"enabled\":true,\"params\":{\"highlights_Y\":0.03,\"highlights_C\":0.04,\"highlights_H\":45.0,\"midtones_C\":0.03,\"midtones_H\":38.0,\"contrast\":0.08,\"vibrance\":0.10}},"
       "{\"op\":\"splittoning\",\"enabled\":true,\"params\":{\"shadow_hue\":0.60,\"shadow_saturation\":0.08,\"highlight_hue\":0.12,\"highlight_saturation\":0.14,\"balance\":0.55}},"
       "{\"op\":\"sharpen\",\"enabled\":true,\"params\":{\"amount\":0.20,\"threshold\":0.45}}"
       "]"},
      {"crisp-bw", "Crisp Black & White",
       "Neutral monochrome with local contrast, crisp sharpening and fine grain.",
       {"bw", "portrait", "editorial"}, 0.45f, true,
       "["
       "{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":0.05}},"
       "{\"op\":\"monochrome\",\"enabled\":true,\"params\":{\"a\":0.0,\"b\":0.0}},"
       "{\"op\":\"colorbalancergb\",\"enabled\":true,\"params\":{\"contrast\":0.18}},"
       "{\"op\":\"contrastntexture\",\"enabled\":true,\"params\":{\"gain_coarse\":1.08,\"gain_fine\":1.06}},"
       "{\"op\":\"sharpen\",\"enabled\":true,\"params\":{\"amount\":0.35,\"threshold\":0.35}},"
       "{\"op\":\"grain\",\"enabled\":true,\"params\":{\"strength\":14.0,\"scale\":1600.0,\"midtones_bias\":1.0}}"
       "]"},
      {"moody-cinema", "Moody Cinema",
       "Low-key contrast, cool shadows, warm highlights and a subtle vignette.",
       {"night", "portrait", "editorial"}, 0.50f, true,
       "["
       "{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":-0.15}},"
       "{\"op\":\"colorbalancergb\",\"enabled\":true,\"params\":{\"contrast\":0.22,\"brilliance_shadows\":-0.06,\"brilliance_highlights\":0.04,\"saturation_global\":-0.08,\"chroma_shadows\":-0.10}},"
       "{\"op\":\"splittoning\",\"enabled\":true,\"params\":{\"shadow_hue\":0.60,\"shadow_saturation\":0.12,\"highlight_hue\":0.11,\"highlight_saturation\":0.10,\"balance\":0.50}},"
       "{\"op\":\"vignette\",\"enabled\":true,\"params\":{\"scale\":75.0,\"falloff_scale\":55.0,\"brightness\":-1.0}},"
       "{\"op\":\"grain\",\"enabled\":true,\"params\":{\"strength\":18.0,\"scale\":1400.0,\"midtones_bias\":0.8}}"
       "]"},
      {"bright-airy", "Bright & Airy",
       "Open shadows, lifted exposure and gentle contrast for luminous portraits.",
       {"portrait", "landscape", "editorial"}, 0.55f, true,
       "["
       "{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":0.35}},"
       "{\"op\":\"toneequal\",\"enabled\":true,\"params\":{\"ev\":[0.12,0.12,0.10,0.08,0.05,0.02,0.0,0.0,0.0]}},"
       "{\"op\":\"colorbalancergb\",\"enabled\":true,\"params\":{\"contrast\":0.06,\"brilliance_highlights\":0.08,\"vibrance\":0.10,\"saturation_global\":0.04}},"
       "{\"op\":\"sharpen\",\"enabled\":true,\"params\":{\"amount\":0.18,\"threshold\":0.50}}"
       "]"},
      {"golden-hour", "Golden Hour",
       "Warm highlight tint, gentle sky density and soft halation bloom.",
       {"golden", "landscape", "portrait"}, 0.50f, true,
       "["
       "{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":0.10}},"
       "{\"op\":\"colorbalancergb\",\"enabled\":true,\"params\":{\"highlights_Y\":0.04,\"highlights_C\":0.05,\"highlights_H\":42.0,\"midtones_C\":0.04,\"midtones_H\":38.0,\"vibrance\":0.16,\"contrast\":0.10}},"
       "{\"op\":\"splittoning\",\"enabled\":true,\"params\":{\"shadow_hue\":0.64,\"shadow_saturation\":0.06,\"highlight_hue\":0.12,\"highlight_saturation\":0.18,\"balance\":0.60}},"
       "{\"op\":\"graduatednd\",\"enabled\":true,\"params\":{\"density\":0.6,\"hardness\":30.0,\"rotation\":10.0,\"offset\":35.0}},"
       "{\"op\":\"halation\",\"enabled\":true,\"params\":{\"halation_strength\":0.25,\"bloom_strength\":0.10,\"threshold\":0.82,\"halation_radius\":10.0,\"halation_hue\":14.0,\"bloom_radius\":20.0}}"
       "]"},
      {"vivid-landscape", "Vivid Landscape",
       "Punchy greens and blues, crisp texture and a subtle corner vignette.",
       {"landscape", "golden"}, 0.25f, true,
       "["
       "{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":0.05}},"
       "{\"op\":\"colorbalancergb\",\"enabled\":true,\"params\":{\"contrast\":0.16,\"vibrance\":0.25,\"saturation_global\":0.06,\"brilliance_shadows\":0.05}},"
       "{\"op\":\"colorequal\",\"enabled\":true,\"params\":{\"sat\":[1.05,1.04,1.05,1.10,1.06,1.08,1.0,1.0]}},"
       "{\"op\":\"contrastntexture\",\"enabled\":true,\"params\":{\"gain_coarse\":1.06,\"gain_fine\":1.04}},"
       "{\"op\":\"sharpen\",\"enabled\":true,\"params\":{\"amount\":0.40,\"threshold\":0.35}},"
       "{\"op\":\"vignette\",\"enabled\":true,\"params\":{\"scale\":85.0,\"falloff_scale\":45.0,\"brightness\":-1.0}}"
       "]"},
      {"film-matte", "Film Matte",
       "Lifted toe, rolled shoulder, soft halation and tactile grain for a matte print look.",
       {"editorial", "portrait", "golden", "night"}, 0.50f, true,
       "["
       "{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":0.02}},"
       "{\"op\":\"colorbalancergb\",\"enabled\":true,\"params\":{\"contrast\":0.10,\"brilliance_shadows\":0.10,\"saturation_global\":-0.10,\"chroma_global\":0.04}},"
       "{\"op\":\"curves\",\"enabled\":true,\"params\":{\"luma\":[0.03,0.10,0.20,0.33,0.50,0.66,0.78,0.87,0.94]}},"
       "{\"op\":\"halation\",\"enabled\":true,\"params\":{\"halation_strength\":0.18,\"bloom_strength\":0.12,\"threshold\":0.80,\"halation_radius\":14.0,\"halation_hue\":16.0,\"bloom_radius\":26.0}},"
       "{\"op\":\"grain\",\"enabled\":true,\"params\":{\"strength\":22.0,\"scale\":1200.0,\"midtones_bias\":0.9}},"
       "{\"op\":\"vignette\",\"enabled\":true,\"params\":{\"scale\":82.0,\"falloff_scale\":50.0,\"brightness\":-1.0}}"
       "]"},
  };
  return styles;
}

const CuratedStyle* find_curated_style(const std::string& slug) {
  for (const auto& s : curated_styles()) {
    if (s.slug == slug) return &s;
  }
  return nullptr;
}

std::string build_style_choice_question_json(const std::string& frame_id,
                                             const std::string& question_id,
                                             const std::vector<std::string>& scene_tags_hint) {
  const auto& styles = curated_styles();
  std::vector<size_t> order(styles.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  auto overlap = [&](const CuratedStyle& s) {
    int n = 0;
    for (const auto& tag : s.scene_tags) {
      for (const auto& hint : scene_tags_hint) {
        if (tag == hint) {
          ++n;
          break;
        }
      }
    }
    return n;
  };
  std::stable_sort(order.begin(), order.end(),
                   [&](size_t a, size_t b) { return overlap(styles[a]) > overlap(styles[b]); });

  std::string os;
  os.reserve(1024 + styles.size() * 560);
  os += "{\n";
  os += "  \"schema\": \"bt.jev.choice.v1\",\n";
  os += "  \"question_id\": \"" +
        json_escape(question_id.empty() ? std::string("style.choice") : question_id) + "\",\n";
  os += "  \"frame_id\": \"" + json_escape(frame_id) + "\",\n";
  os += "  \"type\": \"choice\",\n";
  os += "  \"prompt\": \"Which curated style best serves this frame? Reply with one style slug, or \\\"none\\\" to keep the current look.\",\n";
  os += "  \"options\": [\n";
  for (size_t k = 0; k < order.size(); ++k) {
    const CuratedStyle& s = styles[order[k]];
    const std::string asset = "asset://frame/" +
                              (frame_id.empty() ? std::string("frame") : frame_id) + "/style/" +
                              s.slug + ".png";
    os += "    {\"id\": \"" + json_escape(s.slug) + "\", \"label\": \"" + json_escape(s.name) + "\"";
    os += ", \"description\": \"" + json_escape(s.description) + "\"";
    os += ", \"scene_tags\": [";
    for (size_t t = 0; t < s.scene_tags.size(); ++t) {
      if (t) os += ", ";
      os += "\"" + json_escape(s.scene_tags[t]) + "\"";
    }
    os += "]";
    os += ", \"ops\": " + s.ops_array_json;
    const std::string text = s.name + ": " + s.description;
    os += ", \"criteria\": " + make_criteria_json(text, asset, true);
    os += "}";
    os += ",\n";
  }
  {
    const std::string asset = "asset://frame/" +
                              (frame_id.empty() ? std::string("frame") : frame_id) +
                              "/style/none.png";
    const std::string text = "Keep the current look (no style)";
    os += "    {\"id\": \"none\", \"label\": \"" + text + "\", \"is_escape\": true";
    os += ", \"criteria\": " + make_criteria_json(text, asset, true);
    os += ", \"ops\": []}\n";
  }
  os += "  ],\n";
  os += "  \"escape_option\": \"none\",\n";
  os += "  \"escape_appended_last\": true,\n";
  os += "  \"ordering\": {\"policy\": \"embedded_image_criteria_and_scene_tags\", \"hint_count\": " +
        std::to_string(scene_tags_hint.size()) + "},\n";
  os += "  \"consume_by\": \"explicit_option_id\"\n";
  os += "}\n";
  return os;
}

AdaptiveStylePlan plan_adaptive_style(const std::string& choice, const std::string& source,
                                      const std::vector<std::string>& references,
                                      const std::vector<std::string>& scene_tags_hint) {
  AdaptiveStylePlan plan;
  plan.source = source;
  plan.references = references;

  std::string slug = choice;
  if (slug.empty() || slug == "none") {
    plan.escaped_none = true;
    plan.chosen_style_slug.clear();
    plan.chosen_style_name = "none";
    plan.ops_array_json = "[]";
    plan.edit_spec_json = "{\"ops\":[]}";
    plan.normalize_wb = false;
    plan.normalize_exposure = true;
    plan.match_flags = {"--skin-weight", "0.00"};
    plan.rationale =
        "operator escaped the style choice; only deterministic exposure normalization is proposed";
    return plan;
  }

  const CuratedStyle* style = find_curated_style(slug);
  if (style == nullptr) {
    plan.rationale = "unknown style slug '" + slug + "' fell back to clean-natural";
    slug = "clean-natural";
    style = find_curated_style(slug);
  } else {
    plan.rationale = "curated style '" + slug + "' selected";
  }
  if (style == nullptr) {
    plan.escaped_none = true;
    plan.ops_array_json = "[]";
    plan.edit_spec_json = "{\"ops\":[]}";
    return plan;
  }
  plan.chosen_style_slug = style->slug;
  plan.chosen_style_name = style->name;
  plan.ops_array_json = style->ops_array_json;
  plan.edit_spec_json = "{\"ops\":" + style->ops_array_json + "}";
  plan.normalize_wb = style->match_normalize_temperature;
  plan.normalize_exposure = true;
  plan.match_flags.clear();
  plan.match_flags.push_back("--skin-weight");
  plan.match_flags.push_back(fmt2(style->match_skin_weight));
  if (!plan.normalize_wb) plan.match_flags.push_back("--no-temperature");
  if (!plan.normalize_exposure) plan.match_flags.push_back("--no-curves");
  for (const auto& hint : scene_tags_hint) {
    for (const auto& tag : style->scene_tags) {
      if (tag == hint) {
        plan.rationale += "; scene tag '" + hint + "' matches";
        break;
      }
    }
  }
  return plan;
}

// ---------------------------------------------------------------------------
// Smart pipeline auto-triggers.
// ---------------------------------------------------------------------------

AutoTriggerPlan evaluate_auto_triggers(const AutoTriggerInput& in) {
  AutoTriggerPlan plan;
  const float denoise_noul = clamp01(finite_or(in.denoise_noul, 0.0f));
  const float hiclip_noul = clamp01(finite_or(in.hiclip_noul, 0.0f));
  const float under_noul = clamp01(finite_or(in.under_noul, 0.0f));
  auto in_band = [](float v) {
    return v >= kNoulBandLow - 1e-6f && v <= kNoulBandHigh + 1e-6f;
  };

  // --- Ansel raw denoise: the ISO/noise telemetry gate. The decisional head is
  // flat (0.13-0.17) across ISO 320-25,600 on 512 px thumbs, so it only
  // reinforces outside the unresolved band and never gates on its own below it.
  bool fire_denoise = false;
  float strength = 0.0f;
  const int32_t iso = std::max<int32_t>(0, in.iso);
  if (iso >= 3200) {
    fire_denoise = true;
    if (iso < 6400) strength = 0.25f;
    else if (iso < 12800) strength = 0.35f;
    else if (iso < 25600) strength = 0.50f;
    else if (iso < 51200) strength = 0.65f;
    else strength = 0.80f;
    plan.reasons.push_back("iso_telemetry_gate:iso=" + std::to_string(iso));
  }
  if (in.has_decisional) {
    if (in_band(denoise_noul)) {
      plan.reasons.push_back("denoise_noul_unresolved_band_ignored:" + fmt3(denoise_noul));
    } else if (denoise_noul >= kNoulBandHigh) {
      if (!fire_denoise) {
        fire_denoise = true;
        strength = 0.30f;
        plan.reasons.push_back("decisional_denoise_noul_reinforced:" + fmt3(denoise_noul));
      } else {
        strength += 0.10f * denoise_noul;
        plan.reasons.push_back("decisional_denoise_noul_boost:" + fmt3(denoise_noul));
      }
    } else if (fire_denoise && denoise_noul > 0.0f) {
      strength += 0.10f * denoise_noul;
    }
  }
  if (fire_denoise) {
    plan.ansel_raw_denoise = true;
    plan.ansel_raw_denoise_strength = clampf(strength, 0.10f, 0.90f);
  }

  // --- Highlight recovery: clipping telemetry gate, decisional hiclip as a
  // reinforced pull only outside the unresolved band.
  const float clip_hi = std::max(0.0f, finite_or(in.clip_hi_pct, 0.0f));
  bool fire_hl = false;
  float ev_pull = 0.0f;
  if (clip_hi >= 2.0f) {
    fire_hl = true;
    ev_pull = -(0.2f + 0.04f * (clip_hi - 2.0f));
    plan.reasons.push_back("highlight_clip_telemetry_gate:clip_hi_pct=" + fmt3(clip_hi));
  }
  if (in.has_decisional) {
    if (in_band(hiclip_noul)) {
      plan.reasons.push_back("hiclip_noul_unresolved_band_ignored:" + fmt3(hiclip_noul));
    } else if (hiclip_noul >= kNoulBandHigh) {
      const float noul_pull = -(0.2f + 0.3f * hiclip_noul);
      if (!fire_hl) {
        fire_hl = true;
        ev_pull = noul_pull;
        plan.reasons.push_back("decisional_hiclip_noul_reinforced:" + fmt3(hiclip_noul));
      } else {
        ev_pull = std::min(ev_pull, noul_pull);
      }
    }
  }
  if (fire_hl) {
    plan.highlight_recovery = true;
    plan.highlight_recovery_ev = clampf(ev_pull, -1.5f, -0.10f);
  }

  // --- Subject lift: underexposed mean luma with a subject box.
  const float luma = finite_or(in.mean_luma, 0.0f);
  bool fire_lift = false;
  float lift_ev = 0.0f;
  if (luma > 0.0f && luma < 0.32f && in.has_subject_box) {
    fire_lift = true;
    lift_ev = 0.2f + 0.6f * (0.32f - luma);
    plan.reasons.push_back("under_exposure_telemetry_gate:mean_luma=" + fmt3(luma));
  }
  if (in.has_decisional && in.has_subject_box) {
    if (in_band(under_noul)) {
      plan.reasons.push_back("under_noul_unresolved_band_ignored:" + fmt3(under_noul));
    } else if (under_noul >= kNoulBandHigh) {
      const float noul_ev = 0.2f + 0.2f * under_noul;
      if (!fire_lift) {
        fire_lift = true;
        lift_ev = noul_ev;
        plan.reasons.push_back("decisional_under_noul_reinforced:" + fmt3(under_noul));
      } else {
        lift_ev = std::max(lift_ev, noul_ev);
      }
    }
  }
  if (fire_lift) {
    plan.subject_lift = true;
    plan.subject_lift_ev = clampf(lift_ev, 0.10f, 0.80f);
  }

  // --- Horizon straighten: bounded counter-rotation when the tilt clears 0.4 deg.
  const float horizon_angle = finite_or(in.horizon_angle_deg, 0.0f);
  const float correction = horizon_straighten_correction_deg(horizon_angle);
  if (correction != 0.0f) {
    if (std::fabs(horizon_angle) > 15.0f) {
      plan.reasons.push_back("horizon_angle_clamped_to_15deg:raw=" + fmt3(horizon_angle));
    }
    plan.horizon_straighten = true;
    plan.horizon_straighten_deg = correction;
    plan.reasons.push_back("horizon_tilt_telemetry_gate:angle_deg=" + fmt3(horizon_angle));
  }

  // --- Declarative op array for the triggered actions.
  std::string arr = "[";
  bool first = true;
  auto add = [&](const std::string& s) {
    if (!first) arr += ",";
    first = false;
    arr += s;
  };
  if (plan.ansel_raw_denoise) {
    const float blend = clampf(0.40f + 0.40f * plan.ansel_raw_denoise_strength, 0.40f, 0.95f);
    add("{\"op\":\"ai_raw_denoise\",\"enabled\":true,\"params\":{\"strength\":" +
        fmt3(plan.ansel_raw_denoise_strength) + ",\"blend\":" + fmt3(blend) + "}}");
  }
  if (plan.horizon_straighten) {
    add("{\"op\":\"ashift\",\"enabled\":true,\"params\":{\"rotation\":" +
        fmt3(plan.horizon_straighten_deg) + "}}");
  }
  if (plan.highlight_recovery) {
    add("{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":" +
        fmt3(plan.highlight_recovery_ev) + "}}");
    const float k = clampf(-plan.highlight_recovery_ev, 0.10f, 1.50f);
    add("{\"op\":\"toneequal\",\"enabled\":true,\"params\":{\"ev\":[0.000,0.000,0.000,0.000,0.000," +
        fmt3(-0.05f * k) + "," + fmt3(-0.15f * k) + "," + fmt3(-0.30f * k) + "," +
        fmt3(-0.50f * k) + "]}}");
  }
  if (plan.subject_lift && in.has_subject_box) {
    Box subject;
    if (sanitize_box(in.subject_box, subject)) {
      const float cx = 0.5f * (subject.x0 + subject.x1);
      const float cy = 0.5f * (subject.y0 + subject.y1);
      const float rx = clampf(0.5f * (subject.x1 - subject.x0) * 1.35f, 0.04f, 0.55f);
      const float ry = clampf(0.5f * (subject.y1 - subject.y0) * 1.35f, 0.04f, 0.55f);
      add("{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":" +
          fmt3(plan.subject_lift_ev) + "},\"mask\":{\"shapes\":[{\"kind\":0,\"cx\":" + fmt3(cx) +
          ",\"cy\":" + fmt3(cy) + ",\"rx\":" + fmt3(rx) + ",\"ry\":" + fmt3(ry) +
          ",\"feather\":0.200,\"opacity\":100.000,\"state\":3}]}}");
    }
  }
  arr += "]";
  plan.ops_array_json = arr;
  plan.edit_spec_json = "{\"ops\":" + arr + "}";
  return plan;
}

}  // namespace bt
