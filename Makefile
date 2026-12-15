VERSION    := $(shell awk '/project.*VERSION/{for(i=1;i<=NF;i++)if($$i=="VERSION"){print $$(i+1);exit}}' CMakeLists.txt)
PREFIX     ?= $(HOME)/.local
APP_DIR    ?= /Applications
BUILD      ?= build
NATIVE     ?= ON
JOBS       ?= $(shell n=$$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 2); if [ $$n -gt 1 ]; then echo $$((n - 1)); else echo 1; fi)
BUILD_JOBS := -j$(JOBS)

BT   := ./$(BUILD)/blazingtable
GEN  := ./$(BUILD)/gen_torture_dng
APP  := $(BUILD)/Blazingtable.app/Contents/MacOS/Blazingtable
STACK := bench/stacks/torture_multi_tier.json

# Every dynamic dependency this list forbids. Checked by `make forbidden-libs`
# and re-checked from Python in tests/test_p6_independent_blazingtable.py.
FORBIDDEN := gtk|gdk|cairo|pango|glib|X11|OpenGL|OpenCL|onnx|lensfun|gphoto|flickcurl|colord|libraw|MetalFX
LEGACY_FALLBACKS := apple_vision_accurate_ane|metalfx_spatial_hw|metal4_bayer_vst_fp32|metal4_opponent_dwt_fp32|sam21_encoder|nind_rgb|MetalFX

PY_SUITES := \
	tests/test_p5_track1b.py \
	tests/test_p5_fieldtest_fixes.py \
	tests/test_p5b_residual_fixes.py \
	bench/test_p1_engine_correctness.py \
	bench/test_p1b_rendering_parity.py \
	bench/test_p2_studio_kernel.py \
	bench/test_p3_ui_overhaul.py \
	bench/test_v030.py \
	bench/test_v050.py \
	bench/test_v060.py \
	bench/test_v070.py \
	bench/test_v071_visual_invariants.py \
	bench/test_skin_color_truth.py \
	bench/test_arw6_parity.py \
	bench/test_warmg_masks.py \
	bench/test_v090_ai_and_arw.py \
	bench/test_v091_stress_fixes.py \
	bench/test_v092_qa_polish.py \
	tests/test_v094_mask_validation_and_perf.py \
	tests/test_v095_silicon_leap.py \
	tests/test_p6_independent_blazingtable.py

.PHONY: all build install install-app install-skill forbidden-libs privacy no-legacy-fallbacks audit test bench-smoke package clean

all: build

# Reuses an existing build directory (whatever generator it already uses) and
# only configures when there is no cache yet, so `make audit` / `make test`
# never reconfigure or rebuild behind your back.
build:
	@if [ ! -f "$(BUILD)/CMakeCache.txt" ]; then \
	  cmake -S . -B "$(BUILD)" -DBLAZINGTABLE_NATIVE_CPU=$(NATIVE); \
	fi
	cmake --build "$(BUILD)" $(BUILD_JOBS)

install: build
	cmake --install "$(BUILD)" --prefix "$(PREFIX)"
	@echo "Installed blazingtable $(VERSION) (one binary) to $(PREFIX)/bin"

install-app: build
	rm -rf "$(APP_DIR)/Blazingtable.app"
	cp -R "$(BUILD)/Blazingtable.app" "$(APP_DIR)/Blazingtable.app"
	@echo "Installed $(APP_DIR)/Blazingtable.app"

# ONE skill, ONE binary surface.
install-skill:
	@mkdir -p "$(HOME)/.empryo/skills"
	rm -rf "$(HOME)/.empryo/skills/blazingtable-cli" "$(HOME)/.empryo/skills/blazingtable-studio" "$(HOME)/.empryo/skills/blazingtable"
	cp -R "skills/blazingtable" "$(HOME)/.empryo/skills/blazingtable"
	@echo "Installed $(HOME)/.empryo/skills/blazingtable"

forbidden-libs:
	@missing=0; checked=0; \
	for b in "$(BUILD)/blazingtable" "$(APP)"; do \
	  if [ ! -f "$$b" ]; then echo "SKIP $$b (not built)"; missing=1; continue; fi; \
	  hits=$$(otool -L "$$b" | grep -iE '$(FORBIDDEN)' || true); \
	  if [ -n "$$hits" ]; then echo "FAIL $$b: forbidden libraries"; echo "$$hits"; exit 1; fi; \
	  echo "PASS $$b: 0 forbidden libraries"; checked=$$((checked+1)); \
	done; \
	if [ "$$checked" -eq 0 ]; then echo "FAIL: no binary checked (run make build)"; exit 1; fi; \
	exit 0

# No absolute local path may ever be committed (privacy invariant).
privacy:
	@pat="/Use""rs/|/Volu""mes/"; \
	hits=$$(git ls-files -z | xargs -0 grep -nE "$$pat" 2>/dev/null || true); \
	if [ -n "$$hits" ]; then echo "FAIL tracked files contain absolute local paths:"; echo "$$hits"; exit 1; fi; \
	echo "PASS tracked files: 0 absolute local paths"

no-legacy-fallbacks:
	@hits=$$(git grep -nE '$(LEGACY_FALLBACKS)' -- src/ 2>/dev/null || true); \
	if [ -n "$$hits" ]; then echo "FAIL src/ contains deleted legacy fallback symbols:"; echo "$$hits"; exit 1; fi; \
	echo "PASS src/: 0 legacy fallback symbols"

audit: forbidden-libs privacy no-legacy-fallbacks

test: audit
	$(BT) version
	$(BT) help > /dev/null
	$(BT) schema all > /dev/null
	$(BT) docs > /dev/null
	$(BT) agent --describe > /dev/null
	$(BT) list-ai-models > /dev/null
	$(GEN) /tmp/bt_capi_probe.dng 320 240
	$(BUILD)/test_studio_core
	rm -rf /tmp/bt_capi_store && $(BUILD)/test_studio_capi /tmp/bt_capi_store /tmp/bt_capi_probe.dng
	rm -rf /tmp/bt_draw_store && $(BUILD)/test_studio_drawable /tmp/bt_draw_store /tmp/bt_capi_probe.dng
	rm -rf /tmp/bt_capi_store /tmp/bt_draw_store /tmp/bt_capi_probe.dng
	for s in $(PY_SUITES); do echo "== $$s"; python3 "$$s" || exit 1; done
	$(MAKE) bench-smoke

# Real benchmark path on a generated DNG + a native .btgrade written by the CLI.
bench-smoke:
	@tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	$(GEN) "$$tmp/smoke.dng" 1600 1200 > /dev/null || exit 1; \
	$(BT) render "$$tmp/smoke.dng" "$$tmp/smoke.png" --edit-json $(STACK) \
	  --overwrite --write-grade "$$tmp/smoke.btgrade" --log-json > "$$tmp/render.json" || exit 1; \
	$(BT) render "$$tmp/smoke.dng" "$$tmp/smoke.btgrade" "$$tmp/replay.png" \
	  --overwrite --log-json > "$$tmp/replay.json" || exit 1; \
	$(BT) bench "$$tmp/smoke.dng" "$$tmp/smoke.btgrade" --frames 8 --out-dir "$$tmp" --json > "$$tmp/bench.json" || exit 1; \
	python3 -c "import json; r=json.load(open('$$tmp/render.json')); p=json.load(open('$$tmp/replay.json')); b=json.load(open('$$tmp/bench.json')); assert r['ok'] and p['ok'], (r, p); assert r['audit']['nan_count'] == 0 and p['audit']['nan_count'] == 0; print('PASS bench-smoke: render %.1f ms, replay %.1f ms, scrub p50 %.2f ms, export %.1f ms' % (r['timing_ms']['total'], p['timing_ms']['total'], b['retina_2560_fused']['p50_ms'], b['full_res_fused']['gpu_ms']))"

package:
	rm -rf "$(BUILD)-release" dist/stage "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz"*
	cmake -S . -B "$(BUILD)-release" -DBLAZINGTABLE_NATIVE_CPU=OFF
	cmake --build "$(BUILD)-release" $(BUILD_JOBS)
	cmake --install "$(BUILD)-release" --prefix "$(CURDIR)/dist/stage"
	@mkdir -p dist
	tar -C dist/stage -czf "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz" .
	shasum -a 256 "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz" > "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz.sha256"
	cat "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz.sha256"

clean:
	rm -rf "$(BUILD)" "$(BUILD)-release" dist
