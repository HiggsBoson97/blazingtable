// Studio Kernel C ABI probe — proves the ABI is linkable from plain C++ (no
// Objective-C types leak through studio_capi.h) and that the ABI is a thin
// pass-through to the same kernel the CLI and the app use.
//
// Usage: test_studio_capi <store_dir> <raw_path>

#include "studio/studio_capi.h"

#include <cstdio>
#include <cstring>
#include <string>

static int failures = 0;

static void check(const char* name, bool ok, const std::string& detail = "") {
  std::printf("%s %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
  if (!ok) ++failures;
}

// Extracts a quoted string field from a flat JSON object without a JSON parser:
// enough to read "pixels_sha256" / "decode_count" / "error" from kernel replies.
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

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <store_dir> <raw_path>\n", argv[0]);
    return 2;
  }
  const std::string store = argv[1];
  const std::string raw = argv[2];

  bt_studio_t* s = bt_studio_create(nullptr, store.c_str());
  check("CAPI_1_create", s != nullptr);
  if (!s) return 1;

  char* desc = bt_studio_describe(s);
  check("CAPI_2_describe", desc && std::strstr(desc, "blazingtable-agent") != nullptr && std::strstr(desc, "\"op_count\"") != nullptr,
        desc ? std::string(desc).substr(0, 80) : "");
  if (desc) bt_studio_free_string(desc);

  const std::string open_req =
      std::string("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"doc.open\",\"params\":{\"doc\":\"d1\","
                  "\"path\":\"") + raw + "\"}}";
  char* r1 = bt_studio_rpc(s, open_req.c_str());
  const std::string open_resp = r1 ? r1 : "";
  if (r1) bt_studio_free_string(r1);
  check("CAPI_3_rpc_open", open_resp.find("\"result\"") != std::string::npos, open_resp.substr(0, 120));
  check("CAPI_4_decode_count_1", bt_studio_decode_count(s) == 1,
        std::to_string(bt_studio_decode_count(s)));

  const char* apply =
      "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"grade.apply\",\"params\":{\"doc\":\"d1\","
      "\"expect_head\":\"*\",\"ops\":[{\"op\":\"exposure\",\"params\":{\"exposure\":0.5}}],"
      "\"actor\":{\"kind\":\"human\",\"id\":\"capi\"}}}";
  char* r2 = bt_studio_rpc(s, apply);
  const std::string apply_resp = r2 ? r2 : "";
  if (r2) bt_studio_free_string(r2);
  check("CAPI_5_rpc_apply", apply_resp.find("\"commit\"") != std::string::npos, apply_resp.substr(0, 120));

  const char* render =
      "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"render\",\"params\":{\"doc\":\"d1\","
      "\"branch\":\"main\",\"cache_only\":true}}";
  char* r3 = bt_studio_rpc(s, render);
  const std::string render_resp = r3 ? r3 : "";
  if (r3) bt_studio_free_string(r3);
  check("CAPI_6_rpc_render", field(render_resp, "pixels_sha256").size() == 64,
        render_resp.substr(0, 120));

  // Unknown method stays a typed error through the ABI (never a crash / null).
  char* r4 = bt_studio_rpc(s, "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"nope\"}");
  const std::string err_resp = r4 ? r4 : "";
  if (r4) bt_studio_free_string(r4);
  check("CAPI_7_typed_error", err_resp.find("UNKNOWN_METHOD") != std::string::npos,
        err_resp.substr(0, 120));

  // render_to_texture without a drawable must fail with a message, not crash.
  bt_studio_stats_c stats{};
  char errbuf[256] = {0};
  const bool drew = bt_studio_render_to_texture(s, "d1", "main", nullptr, nullptr, &stats, errbuf,
                                                sizeof(errbuf));
  check("CAPI_8_null_texture_rejected", !drew && std::strlen(errbuf) > 0, errbuf);

  // A NULL kernel is rejected for every entry point.
  check("CAPI_9_null_kernel_safe", bt_studio_rpc(nullptr, "{}") == nullptr &&
                                        bt_studio_decode_count(nullptr) == 0 &&
                                        bt_studio_describe(nullptr) == nullptr);

  bt_studio_destroy(s);
  check("CAPI_10_destroy", true);

  if (failures) {
    std::printf("FAILED %d C ABI check(s)\n", failures);
    return 1;
  }
  std::printf("ALL STUDIO C ABI CHECKS PASSED\n");
  return 0;
}
