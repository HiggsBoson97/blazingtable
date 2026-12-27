#import "core/daemon.h"
#import "core/btgrade_codec.h"
#import "core/module_catalog.h"
#import "core/scene_intel.h"
#import "core/time_util.h"
#import "core/version.h"
#import "metal/metal_engine.h"
#import "silicon/ai_residency.h"
#import "silicon/media_export.h"

#import <Foundation/Foundation.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mach-o/dyld.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace bt {

static std::string sanitize_session(const std::string& s) {
  std::string out;
  for (char c : s) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_' || c == '-') {
      out.push_back(c);
    }
  }
  if (out.empty()) out = "default";
  if (out.size() > 32) out.resize(32);
  return out;
}

std::string daemon_socket_path(const std::string& session_name) {
  return "/tmp/blazingtable_" + std::to_string(unsigned(getuid())) + "_" +
         sanitize_session(session_name) + ".sock";
}

static bool write_all(int fd, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, data + off, len - off, 0);
    if (n <= 0) {
      if (errno == EINTR) continue;
      return false;
    }
    off += size_t(n);
  }
  return true;
}

static bool read_line(int fd, std::string& out, int timeout_ms = 30000) {
  out.clear();
  char buf[4096];
  while (true) {
    struct pollfd pfd { fd, POLLIN, 0 };
    int pr = ::poll(&pfd, 1, timeout_ms);
    if (pr <= 0) return false;
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return !out.empty();
    }
    for (ssize_t i = 0; i < n; ++i) {
      if (buf[i] == '\n') return true;
      out.push_back(buf[i]);
    }
    if (out.size() > 16 * 1024 * 1024) return false;
  }
}

static int connect_unix(const std::string& path) {
  int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  struct sockaddr_un addr {};
  addr.sun_family = AF_UNIX;
  if (path.size() >= sizeof(addr.sun_path)) {
    ::close(fd);
    return -1;
  }
  std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
  if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

// A warm session is just `blazingtable agent --serve --session <name>`: the
// binary re-executes ITSELF (no second executable exists on disk).
static std::string locate_daemon_binary() {
  uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  std::string exe(sz, '\0');
  if (_NSGetExecutablePath(exe.data(), &sz) == 0 && !exe.empty()) return exe;
  return "blazingtable";
}

bool daemon_request(const std::string& session_name,
                    const std::string& request_json_line,
                    std::string& response_json_line,
                    std::string& err,
                    bool auto_spawn) {
  const std::string spath = daemon_socket_path(session_name);
  int fd = connect_unix(spath);
  if (fd < 0 && auto_spawn) {
    const std::string dbin = locate_daemon_binary();
    pid_t pid = ::fork();
    if (pid == 0) {
      ::setsid();
      int devnull = ::open("/dev/null", O_RDWR);
      if (devnull >= 0) {
        ::dup2(devnull, STDIN_FILENO);
        ::dup2(devnull, STDOUT_FILENO);
        ::dup2(devnull, STDERR_FILENO);
        if (devnull > 2) ::close(devnull);
      }
      // ONE binary: the warm session is `blazingtable render --serve-session`,
      // which owns the resident MetalEngine + PipeState. There is no
      // `blazingtabled` executable to install, ship or keep in sync.
      ::execlp(dbin.c_str(), dbin.c_str(), "render", "--serve-session",
               session_name.c_str(), nullptr);
      _exit(127);
    }
    // Wait up to 4 seconds for the warm session to initialize Metal & bind socket
    for (int i = 0; i < 400; ++i) {
      usleep(10000);
      fd = connect_unix(spath);
      if (fd >= 0) break;
    }
  }
  if (fd < 0) {
    err = "Failed to connect to warm session '" + session_name + "' (" + spath + ")";
    return false;
  }

  std::string payload = request_json_line;
  while (!payload.empty() && (payload.back() == '\n' || payload.back() == '\r')) payload.pop_back();
  payload.push_back('\n');

  if (!write_all(fd, payload.data(), payload.size())) {
    ::close(fd);
    err = "Failed to write request to the warm session";
    return false;
  }
  if (!read_line(fd, response_json_line, 60000)) {
    ::close(fd);
    err = "Timeout or EOF reading response from the warm session";
    return false;
  }
  ::close(fd);
  return true;
}

DaemonServer::DaemonServer(MetalEngine* engine,
                           PipeState* shared_state,
                           std::string* shared_raw_path,
                           std::mutex* shared_mutex,
                           std::function<void()> on_state_updated)
    : engine_(engine),
      state_(shared_state),
      raw_path_(shared_raw_path),
      mu_(shared_mutex),
      on_updated_(std::move(on_state_updated)) {}

DaemonServer::~DaemonServer() { stop(); }

bool DaemonServer::start(const std::string& session_name, std::string& err) {
  if (running_.load()) return true;
  sock_path_ = daemon_socket_path(session_name);
  ::unlink(sock_path_.c_str());

  listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    err = "socket(AF_UNIX) failed";
    return false;
  }
  struct sockaddr_un addr {};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock_path_.c_str(), sizeof(addr.sun_path) - 1);
  if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    err = "bind(" + sock_path_ + ") failed: " + std::strerror(errno);
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  ::chmod(sock_path_.c_str(), 0600);
  if (::listen(listen_fd_, 32) != 0) {
    err = "listen failed";
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  running_.store(true);
  thread_ = std::thread([this]() { accept_loop(); });
  return true;
}

void DaemonServer::run_blocking() {
  if (thread_.joinable()) thread_.join();
}

void DaemonServer::stop() {
  if (!running_.exchange(false)) return;
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (thread_.joinable()) {
    if (std::this_thread::get_id() != thread_.get_id()) {
      thread_.join();
    } else {
      thread_.detach();
    }
  }
  if (!sock_path_.empty()) ::unlink(sock_path_.c_str());
}

static std::string ns_str(NSDictionary* d, NSString* k, const std::string& def = "") {
  id v = d[k];
  if ([v isKindOfClass:[NSString class]]) return std::string([(NSString*)v UTF8String]);
  return def;
}
static int32_t ns_int(NSDictionary* d, NSString* k, int32_t def = 0) {
  id v = d[k];
  if ([v isKindOfClass:[NSNumber class]]) return [(NSNumber*)v intValue];
  return def;
}
static float ns_float(NSDictionary* d, NSString* k, float def = 0.0f) {
  id v = d[k];
  if ([v isKindOfClass:[NSNumber class]]) return [(NSNumber*)v floatValue];
  return def;
}
static bool ns_bool(NSDictionary* d, NSString* k, bool def = false) {
  id v = d[k];
  if ([v isKindOfClass:[NSNumber class]]) return [(NSNumber*)v boolValue];
  return def;
}

std::string DaemonServer::handle_request(const std::string& line, bool& out_should_shutdown) {
  @autoreleasepool {
    const double t0 = now_ms();
    NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
    NSError* jerr = nil;
    id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
    if (![parsed isKindOfClass:[NSDictionary class]]) {
      return "{\"ok\":false,\"code\":\"BAD_JSON\",\"error\":\"Invalid JSON-RPC request\"}";
    }
    NSDictionary* req = (NSDictionary*)parsed;
    const std::string cmd = ns_str(req, @"cmd");

    std::lock_guard<std::mutex> lk(*mu_);

    if (cmd == "ping") {
      std::ostringstream os;
      os << "{\"ok\":true,\"version\":\"" << BLAZINGTABLE_VERSION
         << "\",\"pid\":" << int(getpid())
         << ",\"raw_loaded\":" << (engine_->has_raw() ? "true" : "false")
         << ",\"raw_path\":\"" << json_escape(*raw_path_) << "\"}";
      return os.str();
    }

    if (cmd == "shutdown") {
      out_should_shutdown = true;
      return "{\"ok\":true,\"shutdown\":true}";
    }

    if (cmd == "get_state") {
      std::string st_json = serialize_pipestate_to_json(*state_);
      // Strip newlines for NDJSON framing
      for (char& c : st_json) if (c == '\n' || c == '\r') c = ' ';
      std::ostringstream os;
      os << "{\"ok\":true,\"raw_path\":\"" << json_escape(*raw_path_)
         << "\",\"state\":" << st_json << "}";
      return os.str();
    }

    if (cmd == "apply_patch") {
      const std::string input = ns_str(req, @"input");
      if (!input.empty() && input != *raw_path_) {
        std::string err;
        if (!engine_->load_raw(input, err)) {
          return "{\"ok\":false,\"code\":\"RAW_LOAD_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
        }
        *raw_path_ = input;
      }
      const std::string edit_json_text = ns_str(req, @"edit_json_text");
      if (!edit_json_text.empty()) {
        PipeState next;
        std::string err;
        if (!lower_edit_spec(edit_json_text,
                             engine_->has_raw() ? &engine_->raw_info() : nullptr,
                             next, err)) {
          return "{\"ok\":false,\"code\":\"EDIT_JSON_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
        }
        *state_ = std::move(next);
      }
      if (on_updated_) on_updated_();
      const double wall_ms = now_ms() - t0;
      std::ostringstream os;
      os << "{\"ok\":true,\"version\":\"" << BLAZINGTABLE_VERSION
         << "\",\"live_pushed\":true,\"timing_ms\":{\"total\":" << wall_ms << "}}";
      return os.str();
    }

    if (cmd == "render") {
      const std::string input = ns_str(req, @"input");
      const std::string output = ns_str(req, @"output");
      const std::string edit_json_text = ns_str(req, @"edit_json_text");
      const std::string grade_path = ns_str(req, @"grade_path");
      const uint32_t vp_w = uint32_t(std::max(0, ns_int(req, @"width", 0)));
      const uint32_t vp_h = uint32_t(std::max(0, ns_int(req, @"height", 0)));
      const int quality = std::clamp(ns_int(req, @"quality", 95), 1, 100);
      const bool pack_16bit = ns_bool(req, @"pack_16bit", false);
      const bool no_disk_write = ns_bool(req, @"no_disk_write", false);
      const bool live_sync = ns_bool(req, @"live_sync", false);
      const bool use_session_state = ns_bool(req, @"use_session_state", false);

      double t_load = 0.0;
      bool raw_cache_hit = false;
      if (!input.empty()) {
        if (input == *raw_path_ && engine_->has_raw()) {
          raw_cache_hit = true;
        } else {
          const double tl0 = now_ms();
          std::string err;
          if (!engine_->load_raw(input, err)) {
            return "{\"ok\":false,\"code\":\"RAW_LOAD_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
          }
          *raw_path_ = input;
          t_load = now_ms() - tl0;
        }
      }
      if (!engine_->has_raw()) {
        return "{\"ok\":false,\"code\":\"NO_RAW\",\"error\":\"No RAW image loaded in session\"}";
      }

      PipeState st;
      if (!edit_json_text.empty()) {
        std::string err;
        if (!lower_edit_spec(edit_json_text, &engine_->raw_info(), st, err)) {
          return "{\"ok\":false,\"code\":\"EDIT_JSON_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
        }
      } else if (!grade_path.empty()) {
        std::string err;
        BtGradeMeta gmeta;
        if (!load_btgrade_file(grade_path, &engine_->raw_info(), st, gmeta, err)) {
          return "{\"ok\":false,\"code\":\"GRADE_PARSE_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
        }
      } else if (use_session_state) {
        st = *state_;
      } else {
        st = PipeState{};
      }

      // Render requests are self-contained: per-request flags never leak into
      // the next photo or request.
      st.upscale = ns_bool(req, @"upscale", false);
      st.enable_fusion = !ns_bool(req, @"no_fusion", false);

      const std::string match_refs_text = ns_str(req, @"match_refs");
      if (!match_refs_text.empty()) {
        std::vector<std::string> refs;
        std::stringstream rss(match_refs_text);
        std::string line_item;
        while (std::getline(rss, line_item)) if (!line_item.empty()) refs.push_back(line_item);
        if (!refs.empty()) {
          MatchLookOptions ml_opts;
          ml_opts.impact = ns_float(req, @"look_impact", 1.0f);
          ml_opts.force_match = ns_bool(req, @"force_match", false);
          std::string mg = ns_str(req, @"match_groups");
          std::transform(mg.begin(), mg.end(), mg.begin(), ::tolower);
          ml_opts.group_normalize = (mg.find("normalize") != std::string::npos || mg == "all");
          ml_opts.group_tone = (mg.find("tone") != std::string::npos || mg == "all");
          ml_opts.group_color = (mg.find("color") != std::string::npos || mg == "all");
          MatchLookReport ml_rep;
          if (!solve_match_look(refs, input, ml_opts, st, ml_rep, engine_)) {
            return "{\"ok\":false,\"code\":\"MATCH_LOOK_FAILED\",\"error\":\"" + json_escape(ml_rep.error) + "\"}";
          }
        }
      } else if (ns_bool(req, @"auto_grade", false)) {
        MatchLookReport ml_rep;
        if (!solve_auto_grade(input, ns_float(req, @"look_impact", 1.0f), st, ml_rep)) {
          return "{\"ok\":false,\"code\":\"AUTO_GRADE_FAILED\",\"error\":\"" + json_escape(ml_rep.error) + "\"}";
        }
      }
      if (ns_bool(req, @"display_p3", false)) {
        st.colorout.color_space = OutputColorSpace::DisplayP3;
        st.colorout.display_p3 = true;
      }
      const std::string icc_type = ns_str(req, @"icc_type");
      if (!icc_type.empty()) {
        std::string up = icc_type;
        std::transform(up.begin(), up.end(), up.begin(), ::toupper);
        if (up == "DISPLAYP3" || up == "DISPLAY_P3" || up == "P3") {
          st.colorout.color_space = OutputColorSpace::DisplayP3; st.colorout.display_p3 = true;
        } else if (up == "ADOBERGB" || up == "ADOBE_RGB") {
          st.colorout.color_space = OutputColorSpace::AdobeRGB; st.colorout.display_p3 = false;
        } else if (up == "REC2020" || up == "LIN_REC2020") {
          st.colorout.color_space = OutputColorSpace::Rec2020; st.colorout.display_p3 = false;
        } else if (up == "SRGB") {
          st.colorout.color_space = OutputColorSpace::SRGB; st.colorout.display_p3 = false;
        }
      }
      const std::string icc_file = ns_str(req, @"icc_file");
      if (!icc_file.empty()) st.colorout.icc_file = icc_file;
      const std::string icc_intent = ns_str(req, @"icc_intent");
      if (!icc_intent.empty()) {
        std::string il = icc_intent;
        std::transform(il.begin(), il.end(), il.begin(), ::tolower);
        if (il == "relative" || il == "relative_colorimetric") st.colorout.intent = 1;
        else if (il == "saturation") st.colorout.intent = 2;
        else if (il == "absolute" || il == "absolute_colorimetric") st.colorout.intent = 3;
        else st.colorout.intent = 0;
      }
      if (ns_bool(req, @"hdr_gainmap", false)) {
        st.colorout.hdr_gainmap = true;
        st.colorout.hdr_headroom_ev = ns_float(req, @"hdr_headroom", 2.0f);
      }
      if (ns_bool(req, @"hdr_pq", false)) {
        st.colorout.hdr_pq = true;
        st.colorout.hdr_headroom_ev = ns_float(req, @"hdr_headroom", 2.0f);
      }
      if (ns_bool(req, @"auto_lens", false)) st.lens.auto_lens = true;
      if (ns_bool(req, @"export_masks", false)) {
        st.export_masks = true;
        fs::path op(output);
        st.export_masks_prefix = (op.parent_path() / op.stem()).string();
      }
      if (ns_bool(req, @"ai_raw_denoise", false)) {
        st.ane.enabled = true; st.ane.raw_denoise.enabled = true;
        st.ane.raw_denoise.strength = ns_float(req, @"ai_raw_denoise_strength", 0.30f);
        st.ane.raw_denoise.blend = ns_float(req, @"ai_raw_denoise_blend", 0.70f);
      }
      if (ns_bool(req, @"ai_rgb_denoise", false)) {
        st.ane.enabled = true; st.ane.rgb_denoise.enabled = true;
        st.ane.rgb_denoise.strength = ns_float(req, @"ai_rgb_denoise_strength", 0.65f);
        st.ane.rgb_denoise.detail_recovery = ns_float(req, @"ai_detail", 0.35f);
        st.ane.rgb_denoise.chroma_strength = ns_float(req, @"ai_chroma", 0.85f);
      }
      const uint32_t ai_upscale = uint32_t(ns_int(req, @"ai_upscale", 0));
      if (ai_upscale == 2u || ai_upscale == 4u) {
        st.ane.enabled = true; st.ane.upscale.enabled = true; st.ane.upscale.scale = ai_upscale;
        st.ane.upscale.sharpness = ns_float(req, @"ai_upscale_sharpness", 0.0f);
      }
      const std::string ai_mask_arg = ns_str(req, @"ai_mask_arg");
      const std::string ai_mask_out = ns_str(req, @"ai_mask_out");
      const std::string ai_mask_overlay = ns_str(req, @"ai_mask_overlay");
      if (!ai_mask_arg.empty() || !ai_mask_out.empty() || !ai_mask_overlay.empty()) {
        st.ane.enabled = true; st.ane.mask.enabled = true;
        st.ane.mask.export_png_path = ai_mask_out;
        st.ane.mask.export_overlay_path = ai_mask_overlay;
        st.ane.mask.export_match_output_size = (vp_w > 0 || vp_h > 0);
        if (!ai_mask_arg.empty()) {
          AiMaskSpec parsed{};
          std::string ai_code, ai_err;
          if (!parse_cli_ai_mask_arg(ai_mask_arg, parsed, ai_code, ai_err)) {
            return "{\"ok\":false,\"code\":\"" + json_escape(ai_code) + "\",\"error\":\"" +
                   json_escape("[" + ai_code + "] " + ai_err) + "\"}";
          }
          st.ane.mask.mode = parsed.mode;
          st.ane.mask.prompt = parsed.prompt;
          st.ane.mask.points = parsed.points;
          st.ane.mask.has_box = parsed.has_box;
          for (int i = 0; i < 4; ++i) st.ane.mask.box[i] = parsed.box[i];
        } else {
          st.ane.mask.mode = "subject";
        }
      }

      if (live_sync) {
        *state_ = st;
      }

      // Geometry and packing are derived exactly like the cold CLI path
      // (src/cli/main.mm). The requested viewport is handed straight to the
      // engine, which applies rawprepare crop + EXIF flip and only clamps the
      // scale to 1:1 when `state.upscale` is false. Re-deriving an
      // aspect-preserving bounding box here unconditionally clamped the scale
      // to <= 1.0, so a requested 1280x960 upscale of a 640x480 frame came out
      // 640x480 and the session output diverged from cold CLI output.
      const std::string fmt_probe_path = output.empty() ? std::string("out.png") : output;
      const ExportFormat fmt = detect_export_format(fmt_probe_path, pack_16bit ? 16 : 8);
      // HDR-PQ HEIC reads its source pixels as native uint16 PQ samples, so the
      // pack stage must emit 16-bit even when the requested container is HEIC
      // and `pack_16bit` was derived from png/tiff bpp alone. Packing 8-bit here
      // fed byte-garbage into the PQ writer and the decoded HDR output differed
      // from cold CLI output, which ORs in `state.colorout.hdr_pq`.
      const bool pack16 = st.colorout.hdr_pq || pack_16bit ||
                          fmt == ExportFormat::PNG16 || fmt == ExportFormat::TIFF16;

      PipeStats stats;
      std::string err;
      if (!engine_->process(st, vp_w, vp_h, pack16, stats, err)) {
        const char* code_str = (err.find("[MODEL_NOT_INSTALLED]") != std::string::npos)
            ? "MODEL_NOT_INSTALLED" : "GPU_FAILED";
        return std::string("{\"ok\":false,\"code\":\"") + code_str + "\",\"error\":\"" + json_escape(err) + "\"}";
      }

      const std::string cli_write_grade = ns_str(req, @"write_grade");
      if (!cli_write_grade.empty()) {
        BtGradeMeta gmeta = make_btgrade_meta(engine_->raw_info(), output, quality, pack16 ? 16 : 8);
        std::string werr;
        if (!write_btgrade_file(cli_write_grade, st, gmeta, werr)) {
          return "{\"ok\":false,\"code\":\"WRITE_GRADE_FAILED\",\"error\":\"" + json_escape(werr) + "\"}";
        }
      }

      double export_ms = 0.0;
      if (!no_disk_write && !output.empty()) {
        const OutputColorSpace effective_ocs =
            (st.colorout.display_p3 && st.colorout.color_space == OutputColorSpace::SRGB)
                ? OutputColorSpace::DisplayP3
                : st.colorout.color_space;
        bool export_ok = false;
        if (st.colorout.hdr_gainmap) {
          export_ok = export_hdr_gainmap_media_engine(
              output, fmt, static_cast<const uint8_t*>(engine_->output_pixels()),
              engine_->linear_hdr_pixels(), engine_->output_width(), engine_->output_height(),
              effective_ocs, st.colorout.hdr_headroom_ev, float(quality) / 100.0f,
              export_ms, err, engine_->hdr_gainmap_pixels());
        } else if (st.colorout.hdr_pq) {
          export_ok = export_hdr_pq10_media_engine(
              output, static_cast<const uint16_t*>(engine_->output_pixels()),
              engine_->output_width(), engine_->output_height(), float(quality) / 100.0f,
              export_ms, err);
        } else {
          bt::ExportMetadata meta;
          if (engine_->has_raw()) {
            const bt::RawImageInfo& ri = engine_->raw_info();
            meta.make = ri.make;
            meta.model = ri.model;
            meta.lens = ri.lens_name;
            meta.iso = ri.iso;
            meta.aperture = ri.aperture;
            meta.shutter = ri.shutter;
            meta.orientation = 1;
            meta.timestamp = ri.capture_datetime;
            meta.software = std::string("Blazingtable ") + BLAZINGTABLE_VERSION;
          }
          export_ok = export_image_media_engine(
              output, fmt, engine_->output_pixels(), engine_->output_width(), engine_->output_height(),
              effective_ocs, float(quality) / 100.0f, export_ms, err,
              st.colorout.icc_file, st.colorout.intent, &meta);
        }
        if (!export_ok) {
          return "{\"ok\":false,\"code\":\"EXPORT_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
        }
      }

      if (on_updated_ && live_sync) on_updated_();

      const double wall_ms = now_ms() - t0;
      std::ostringstream os;
      os << "{\"ok\":true,\"version\":\"" << BLAZINGTABLE_VERSION << "\""
         << ",\"session_warm\":true,\"raw_cache_hit\":" << (raw_cache_hit ? "true" : "false")
         << ",\"input\":\"" << json_escape(*raw_path_) << "\""
         << ",\"output\":\"" << json_escape(output) << "\""
         << ",\"fp32_pipeline\":true"
         << ",\"pack_16bit\":" << (pack16 ? "true" : "false")
         << ",\"geometry\":{\"out_width\":" << engine_->output_width()
         << ",\"out_height\":" << engine_->output_height() << "}"
         << ",\"audit\":{\"nan_count\":" << stats.nan_count
         << ",\"inf_count\":" << stats.inf_count << "}"
         << ",\"timing_ms\":{\"load\":" << t_load
         << ",\"gpu\":" << stats.gpu_ms
         << ",\"export\":" << export_ms
         << ",\"total\":" << wall_ms << "}"
         << ",\"dispatches\":" << stats.dispatch_count
         << ",\"fused_ops\":" << stats.fused_ops_count
         << ",\"mask_passes\":" << stats.mask_passes
           // The warm session shares the ONE process-wide Warm-AI residency
         // cache, so the caller can see model hits/loads/evictions per frame.
         << ",\"ai\":{\"mask_ms\":" << stats.ai_mask_ms
         << ",\"mask_image_encoder_ms\":" << stats.ai_mask_image_encoder_ms
         << ",\"mask_prompt_ms\":" << stats.ai_mask_prompt_ms
         << ",\"mask_birefnet_ms\":" << stats.ai_mask_birefnet_ms
         << ",\"mask_disk_cache_hit\":" << (stats.ai_mask_disk_cache_hit ? "true" : "false")
         << ",\"mask_birefnet_disk_cache_hit\":" << (stats.ai_mask_birefnet_disk_cache_hit ? "true" : "false")
         << ",\"mask_disk_load_ms\":" << stats.ai_mask_disk_load_ms
         << ",\"raw_denoise_ms\":" << stats.ai_raw_denoise_ms
         << ",\"rgb_denoise_ms\":" << stats.ai_rgb_denoise_ms
         << ",\"upscale_ms\":" << stats.ai_upscale_ms << "}"
         << ",\"ai_cache\":" << ai_cache_stats_json(true) << "}";
      return os.str();
    }

    return "{\"ok\":false,\"code\":\"UNKNOWN_CMD\",\"error\":\"Unknown daemon cmd: " + json_escape(cmd) + "\"}";
  }
}

void DaemonServer::accept_loop() {
  while (running_.load()) {
    struct pollfd pfd { listen_fd_, POLLIN, 0 };
    int pr = ::poll(&pfd, 1, 250);
    if (pr <= 0) continue;
    int cfd = ::accept(listen_fd_, nullptr, nullptr);
    if (cfd < 0) continue;

    std::string req_line;
    if (read_line(cfd, req_line, 15000)) {
      bool should_shutdown = false;
      std::string resp = handle_request(req_line, should_shutdown);
      resp.push_back('\n');
      write_all(cfd, resp.data(), resp.size());
      ::close(cfd);
      if (should_shutdown) {
        running_.store(false);
        break;
      }
    } else {
      ::close(cfd);
    }
  }
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (!sock_path_.empty()) ::unlink(sock_path_.c_str());
}

}  // namespace bt
