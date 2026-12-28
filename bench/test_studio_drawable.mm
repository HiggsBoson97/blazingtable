// Live-drawable probe: proves ViewOptions only touch a drawable render.
//
// It renders the same commit three ways into real MTLTextures — no view at all,
// an all-false view, and EDR + zebras + soft-proof enabled — and asserts:
//   * a null view and an all-false view are pixel-identical (defaults match),
//   * the display options DO reach the drawable (they are real display features),
//   * the commit's render/pixels hashes are unaffected by any of it.
//
// Usage: test_studio_drawable <store_dir> <raw_path>

#include "studio/studio_capi.h"
#include "bridge/bt_capi.h"
#include "core/raw_loader.h"
#include "metal/metal_engine.h"

#import <Metal/Metal.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;

static void check(const char* name, bool ok, const std::string& detail = "") {
  std::printf("%s %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
  if (!ok) ++failures;
}

static std::string field(const std::string& body, const char* key) {
  const std::string pat = std::string("\"") + key + "\":";
  const size_t p = body.find(pat);
  if (p == std::string::npos) return std::string();
  size_t i = p + pat.size();
  if (i < body.size() && body[i] == '"') {
    const size_t start = ++i;
    while (i < body.size() && body[i] != '"') ++i;
    return body.substr(start, i - start);
  }
  const size_t start = i;
  while (i < body.size() && std::strchr("0123456789-", body[i])) ++i;
  return body.substr(start, i - start);
}

// Reads back an RGBA16Float / RGBA8 texture and hashes it with FNV-1a so the
// comparison does not depend on any host-side float formatting.
static std::string texture_fingerprint(id<MTLTexture> tex, id<MTLCommandQueue> q) {
  const NSUInteger w = tex.width, h = tex.height;
  const NSUInteger bpr = w * 8;  // RGBA16Float
  id<MTLBuffer> buf = [tex.device newBufferWithLength:bpr * h options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  [blit copyFromTexture:tex
            sourceSlice:0
            sourceLevel:0
           sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(w, h, 1)
               toBuffer:buf
      destinationOffset:0
 destinationBytesPerRow:bpr
destinationBytesPerImage:bpr * h];
  [blit endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  const uint8_t* p = (const uint8_t*)[buf contents];
  uint64_t hsh = 1469598103934665603ull;
  for (NSUInteger i = 0; i < bpr * h; ++i) {
    hsh ^= p[i];
    hsh *= 1099511628211ull;
  }
  char out[32];
  std::snprintf(out, sizeof(out), "%016llx", (unsigned long long)hsh);
  return std::string(out);
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 3) {
      std::fprintf(stderr, "usage: %s <store_dir> <raw_path>\n", argv[0]);
      return 2;
    }
    bt_studio_t* s = bt_studio_create(nullptr, argv[1]);
    check("DRAW_1_create", s != nullptr);
    if (!s) return 1;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];

    const std::string open_req =
        std::string("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"doc.open\",\"params\":{\"doc\":\"d1\","
                    "\"path\":\"") + argv[2] + "\"}}";
    char* r = bt_studio_rpc(s, open_req.c_str());
    const std::string open_resp = r ? r : "";
    if (r) bt_studio_free_string(r);
    check("DRAW_2_open", open_resp.find("\"result\"") != std::string::npos, open_resp.substr(0, 100));
    const std::string w = field(open_resp, "width");
    const std::string h = field(open_resp, "height");
    const NSUInteger tw = NSUInteger(std::stoul(w.empty() ? "0" : w));
    const NSUInteger th = NSUInteger(std::stoul(h.empty() ? "0" : h));

    const char* apply =
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"grade.apply\",\"params\":{\"doc\":\"d1\","
        "\"expect_head\":\"*\",\"ops\":[{\"op\":\"exposure\",\"params\":{\"exposure\":0.4}}],"
        "\"actor\":{\"kind\":\"human\",\"id\":\"drawable\"}}}";
    char* ra = bt_studio_rpc(s, apply);
    const std::string apply_resp = ra ? ra : "";
    if (ra) bt_studio_free_string(ra);
    check("DRAW_3_apply", apply_resp.find("\"commit\"") != std::string::npos, apply_resp.substr(0, 100));

    char* rr = bt_studio_rpc(s, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"render\",\"params\":"
                                "{\"doc\":\"d1\",\"branch\":\"main\",\"cache_only\":true}}");
    const std::string render_resp = rr ? rr : "";
    if (rr) bt_studio_free_string(rr);
    const std::string pixels = field(render_resp, "pixels_sha256");
    check("DRAW_4_render_hash", pixels.size() == 64, render_resp.substr(0, 100));

    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
                                                                   MTLPixelFormatRGBA16Float
                                                                                width:tw
                                                                               height:th
                                                                            mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;

    id<MTLTexture> tex_plain = [dev newTextureWithDescriptor:d];
    bt_studio_stats_c st_plain{};
    char err1[512] = {0};
    const bool ok1 = bt_studio_render_to_texture(s, "d1", "main", (__bridge void*)tex_plain, nullptr,
                                                 &st_plain, err1, sizeof(err1));
    check("DRAW_5_drawable_plain", ok1, err1);

    id<MTLTexture> tex_view = [dev newTextureWithDescriptor:d];
    bt_studio_view_opts_c view{};
    view.edr = true;
    view.zebras = true;
    view.soft_proof = true;
    view.soft_proof_color_space = 1;  // Display P3
    view.zoom = 4.0f;
    bt_studio_stats_c st_view{};
    char err2[512] = {0};
    const bool ok2 = bt_studio_render_to_texture(s, "d1", "main", (__bridge void*)tex_view, &view,
                                                 &st_view, err2, sizeof(err2));
    check("DRAW_6_drawable_with_view", ok2, err2);

    // Second drawable: an explicitly all-false view must equal the null view.
    id<MTLTexture> tex_off = [dev newTextureWithDescriptor:d];
    bt_studio_view_opts_c view_off{};
    view_off.zoom = 1.0f;
    bt_studio_stats_c st_off{};
    char err3[512] = {0};
    const bool ok3 = bt_studio_render_to_texture(s, "d1", "main", (__bridge void*)tex_off, &view_off,
                                                 &st_off, err3, sizeof(err3));
    check("DRAW_6b_drawable_view_off", ok3, err3);

    if (ok1 && ok2 && ok3) {
      const std::string fp_plain = texture_fingerprint(tex_plain, q);
      const std::string fp_off = texture_fingerprint(tex_off, q);
      const std::string fp_view = texture_fingerprint(tex_view, q);
      check("DRAW_7_null_view_equals_all_false_view", fp_plain == fp_off,
            fp_plain + " vs " + fp_off);
      // Display options are real: they must visibly affect the live drawable.
      check("DRAW_7b_view_opts_reach_drawable", fp_view != fp_off,
            fp_off + " vs " + fp_view);
      check("DRAW_8_stats_geometry", st_plain.out_width == st_view.out_width &&
                                         st_plain.out_height == st_view.out_height &&
                                         st_plain.out_width > 0,
            std::to_string(st_plain.out_width) + "x" + std::to_string(st_plain.out_height));
      check("DRAW_9_no_nan_inf", st_view.nan_count == 0 && st_view.inf_count == 0,
            std::to_string(st_view.nan_count) + "/" + std::to_string(st_view.inf_count));
      check("DRAW_10_fusion_used", st_view.dispatches > 0,
            "dispatches=" + std::to_string(st_view.dispatches));
    }

    char* rr2 = bt_studio_rpc(s, "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"render\",\"params\":"
                                 "{\"doc\":\"d1\",\"branch\":\"main\",\"cache_only\":true}}");
    const std::string render2 = rr2 ? rr2 : "";
    if (rr2) bt_studio_free_string(rr2);
    check("DRAW_11_view_never_touches_commit_pixels",
          field(render2, "pixels_sha256") == pixels,
          field(render2, "pixels_sha256") + " vs " + pixels);
    check("DRAW_12_still_one_decode", bt_studio_decode_count(s) == 1,
          std::to_string(bt_studio_decode_count(s)));

    // WHY: P22 R2 #8 — bt_wait_for_drawable_completion() with no frame in flight must leave the
    // WHY: caller's telemetry untouched instead of fabricating nan_count == 0 / inf_count == 0.
    MTLTextureDescriptor* ad = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                     width:tw
                                    height:th
                                 mipmapped:NO];
    ad.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ad.storageMode = MTLStorageModePrivate;
    bt_engine_t* eng = bt_create(nullptr);
    check("DRAW_13_bt_create", eng != nullptr);
    if (eng) {
      char eb[512] = {0};
      check("DRAW_13a_bt_load_raw", bt_load_raw(eng, argv[2], eb, sizeof(eb)), eb);
      id<MTLTexture> tex_async = [dev newTextureWithDescriptor:ad];

      // WHY: baseline sync render from the same engine + state for the post-swap parity check.
      bt_stats_c st_sync{};
      const bool sync_ok = bt_render_to_texture(eng, (__bridge void*)tex_async, &st_sync);
      check("DRAW_13b_sync_reference_render",
            sync_ok && st_sync.nan_count == 0 && st_sync.inf_count == 0,
            std::to_string(st_sync.nan_count) + "/" + std::to_string(st_sync.inf_count));
      const std::string fp_sync = texture_fingerprint(tex_async, q);

      // WHY: R2 #8 — no async frame pending: sentinel telemetry must survive verbatim.
      bt_stats_c sentinel{};
      sentinel.nan_count = 0x00C0FFEEu;
      sentinel.inf_count = 0x0BADF00Du;
      sentinel.gpu_ms = 42.5;
      sentinel.dispatches = 7;
      eb[0] = 0;
      const bool idle_ok = bt_wait_for_drawable_completion(eng, &sentinel, eb, sizeof(eb));
      check("DRAW_13c_no_frame_wait_leaves_stats_untouched",
            idle_ok && sentinel.nan_count == 0x00C0FFEEu && sentinel.inf_count == 0x0BADF00Du &&
                sentinel.gpu_ms == 42.5 && sentinel.dispatches == 7,
            std::to_string(sentinel.nan_count) + "/" + std::to_string(sentinel.inf_count) +
                " gpu=" + std::to_string(sentinel.gpu_ms) + " ok=" + std::to_string(int(idle_ok)));

      // WHY: R2 #8 — a real in-flight frame IS folded into the caller stats.
      bt_stats_c submit_st{};
      const bool sub_ok = bt_render_to_texture_async(eng, (__bridge void*)tex_async, &submit_st);
      check("DRAW_14_async_submit", sub_ok);
      if (sub_ok) {
        bt_stats_c drained{};
        drained.nan_count = 0x00C0FFEEu;
        drained.inf_count = 0x00C0FFEEu;
        eb[0] = 0;
        const bool drain_ok =
            bt_wait_for_drawable_completion(eng, &drained, eb, sizeof(eb));
        check("DRAW_14b_pending_frame_wait_folds_honest_telemetry",
              drain_ok && drained.nan_count == 0 && drained.inf_count == 0,
              std::to_string(drained.nan_count) + "/" + std::to_string(drained.inf_count) + " " + eb);
      }

      // WHY: R2 #10 — submit an async drawable frame, then reload the RAW underneath it.
      // WHY: load_raw() must drain the in-flight frame before swapping buffers; the slot is
      // WHY: consumed and the next render is clean and pixel-identical to the pre-swap drawable.
      bt_stats_c pre_swap{};
      const bool pre_ok = bt_render_to_texture_async(eng, (__bridge void*)tex_async, &pre_swap);
      eb[0] = 0;
      const bool reload_ok = bt_load_raw(eng, argv[2], eb, sizeof(eb));
      check("DRAW_15_load_raw_drains_in_flight_drawable", pre_ok && reload_ok, eb);
      bt_stats_c after_swap{};
      after_swap.nan_count = 0xBEEFu;
      after_swap.inf_count = 0xBEEFu;
      after_swap.gpu_ms = 9.25;
      eb[0] = 0;
      const bool idle2 = bt_wait_for_drawable_completion(eng, &after_swap, eb, sizeof(eb));
      check("DRAW_15b_swap_left_no_frame_in_flight",
            idle2 && after_swap.nan_count == 0xBEEFu && after_swap.inf_count == 0xBEEFu &&
                after_swap.gpu_ms == 9.25,
            std::to_string(after_swap.nan_count) + "/" + std::to_string(after_swap.inf_count));
      bt_stats_c swapped_st{};
      const bool post_ok = bt_render_to_texture(eng, (__bridge void*)tex_async, &swapped_st);
      const std::string fp_after = texture_fingerprint(tex_async, q);
      check("DRAW_15c_render_after_swap_is_clean_and_pixel_exact",
            post_ok && swapped_st.nan_count == 0 && swapped_st.inf_count == 0 &&
                fp_after == fp_sync,
            std::to_string(swapped_st.nan_count) + "/" + std::to_string(swapped_st.inf_count) +
                " " + fp_after + " vs " + fp_sync);
      bt_destroy(eng);
    }

    // WHY: P22 R2 #10 — MetalEngine::set_preloaded_raw() must drain an in-flight async drawable
    // WHY: frame before it swaps the RAW state.
    {
      bt::MetalEngine swap_eng;
      std::string merr;
      check("DRAW_16_engine_init", swap_eng.init(bt::resolve_metallib_path(), merr), merr);
      check("DRAW_16a_engine_load_raw", swap_eng.load_raw(argv[2], merr), merr);
      bt::PipeState es{};
      es.agx.enabled = true;
      es.exposure.enabled = true;
      es.colorout.display_p3 = true;
      es.colorout.color_space = bt::OutputColorSpace::DisplayP3;
      id<MTLTexture> tex_engine = [dev newTextureWithDescriptor:ad];
      bt::PipeStats pstats{};
      const bool asub = swap_eng.render_to_drawable(es, tex_engine, false, pstats, merr);
      check("DRAW_16b_async_drawable_submit", asub, merr);
      bt::LoadedRaw reloaded;
      const bool lro = bt::load_raw_zero_copy(dev, argv[2], reloaded, merr);
      check("DRAW_16c_second_raw_decode", lro, merr);
      swap_eng.set_preloaded_raw(std::move(reloaded));
      bt::PipeStats sentinel{};
      sentinel.nan_count = 4321;
      sentinel.inf_count = 8765;
      bool had_frame = true;
      const bool wok = swap_eng.wait_for_drawable_completion(&sentinel, merr, &had_frame);
      check("DRAW_16d_set_preloaded_raw_drained_slot",
            wok && !had_frame && sentinel.nan_count == 4321 && sentinel.inf_count == 8765,
            std::string("had=") + (had_frame ? "1" : "0") + " " + std::to_string(sentinel.nan_count));
      bt::PipeStats post{};
      const bool pok = swap_eng.render_to_drawable(es, tex_engine, post, merr);
      check("DRAW_16e_render_after_preload_swap_is_clean",
            pok && post.nan_count == 0 && post.inf_count == 0, merr);
    }

    bt_studio_destroy(s);
  }
  if (failures) {
    std::printf("FAILED %d drawable check(s)\n", failures);
    return 1;
  }
  std::printf("ALL STUDIO DRAWABLE CHECKS PASSED\n");
  return 0;
}
