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

    bt_studio_destroy(s);
  }
  if (failures) {
    std::printf("FAILED %d drawable check(s)\n", failures);
    return 1;
  }
  std::printf("ALL STUDIO DRAWABLE CHECKS PASSED\n");
  return 0;
}
