#include "bridge/bt_capi.h"
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

static std::vector<char> read_all(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<char>(std::istreambuf_iterator<char>(f), {});
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: p1_bridge_probe <raw> <metallib> <out_prefix>\n";
    return 2;
  }
  char err[1024] = {};
  bt_engine_t* eng = bt_create(argv[2]);
  if (!eng) { std::cerr << "bt_create failed\n"; return 2; }
  if (!bt_load_raw(eng, argv[1], err, sizeof(err))) { std::cerr << err << "\n"; return 3; }
  const char* spec = "{\"ops\":[{\"op\":\"exposure\",\"params\":{\"exposure\":0.35}},{\"op\":\"agx\",\"params\":{\"curve_contrast_around_pivot\":2.4}}]}";
  if (!bt_apply_json(eng, spec, ".", err, sizeof(err))) { std::cerr << err << "\n"; return 4; }
  double ms = 0.0;
  const std::string base = argv[3];
  const std::string off = base + "_edr_off.png";
  const std::string on = base + "_edr_on.png";
  bt_set_display_options(eng, false, 2.0f, false, 0, false);
  if (!bt_export_full(eng, off.c_str(), 95, 8, &ms, err, sizeof(err))) { std::cerr << err << "\n"; return 5; }
  bt_set_display_options(eng, true, 2.0f, false, 0, false);
  if (!bt_export_full(eng, on.c_str(), 95, 8, &ms, err, sizeof(err))) { std::cerr << err << "\n"; return 6; }
  bt_destroy(eng);
  const auto a = read_all(off), b = read_all(on);
  if (a.empty() || a != b) {
    std::cerr << "EDR display state changed export bytes\n";
    return 7;
  }
  std::cout << "edr_export_byte_identical=1 bytes=" << a.size() << "\n";
  return 0;
}
