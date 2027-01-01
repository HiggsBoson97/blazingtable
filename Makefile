VERSION    := $(shell awk '/project.*VERSION/{for(i=1;i<=NF;i++)if($$i=="VERSION"){print $$(i+1);exit}}' CMakeLists.txt)
PREFIX     ?= $(HOME)/.local
APP_DIR    ?= /Applications
BUILD      ?= build
NATIVE     ?= ON
JOBS       ?= $(shell n=$$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 2); if [ $$n -gt 1 ]; then echo $$((n - 1)); else echo 1; fi)
BUILD_JOBS := -j$(JOBS)
# WHY: the parallel suite runner defaults to 4 workers so a local `make check-fast`
# WHY: stops paying the serial 71-suite wall; SUITE_SHARD=<i>/<n> runs one balanced bin.
SUITE_JOBS ?= 4
SUITE_SHARD ?=
SUITE_SHARD_FLAG := $(if $(strip $(SUITE_SHARD)),--shard $(SUITE_SHARD),)

BT   := ./$(BUILD)/blazingtable
GEN  := ./$(BUILD)/gen_torture_dng
APP  := $(BUILD)/Blazingtable.app/Contents/MacOS/Blazingtable
STACK := bench/stacks/torture_multi_tier.json

# Every dynamic dependency this list forbids. Checked by `make forbidden-libs`
# and re-checked from Python in tests/test_p6_independent_blazingtable.py.
FORBIDDEN := gtk|gdk|cairo|pango|glib|X11|OpenGL|OpenCL|onnx|lensfun|gphoto|flickcurl|colord|libraw|MetalFX
# Same gate for Linux, expressed against `ldd` sonames. A static libblazingtable_libraw.a never
# appears in ldd, and the HIP runtime (libamdhip64.so, libhsa-runtime64.so) is the sanctioned
# AMD compute dependency, so neither matches here.
FORBIDDEN_LINUX := libgtk|libgdk|libcairo|libpango|libglib|libX11|libGL|libOpenGL|libOpenCL|libonnx|liblensfun|libgphoto|libflickcurl|libcolord|libraw\.so
LEGACY_FALLBACKS := apple_vision_accurate_ane|metalfx_spatial_hw|metal4_bayer_vst_fp32|metal4_opponent_dwt_fp32|sam21_encoder|nind_rgb|MetalFX

# Two tiers: `check-fast` runs on every PR with no CoreML weights installed;
# `test` adds the AI suites below, which need the canonical models
# (`blazingtable models install`) and render <= 2 images concurrently.
PY_SUITES_FAST := \
	tests/test_p15_hardening.py \
	bench/test_arw6_parity.py \
	bench/test_p1b_rendering_parity.py \
	bench/test_p2_studio_kernel.py \
	bench/test_p3_ui_overhaul.py \
	bench/test_v050.py \
	tests/test_p5_track1b.py \
	tests/test_v094_mask_validation_and_perf.py \
	tests/test_p16_warm_ai.py \
	tests/test_p16_wave2_oracles.py \
	tests/test_p18_track_a_retouch.py \
	tests/test_p18_track_b_color.py \
	tests/test_p18_track_c_scopes_softproof.py \
	tests/test_p18_integrated.py \
	tests/test_p19_track_b_layer_dag.py \
	tests/test_p19_track_c_diff_grading.py \
	tests/test_p20_metamorphic_fuzz.py \
	tests/test_p20_session_host.py \
	tests/test_p20_multi_instance_fusion.py \
	tests/test_p20_mmap_fpn_cache.py \
	tests/test_ci_and_comment_gate.py \
	tests/test_p21_survey_ui.py \
	tests/test_p21_cull_crop_styles.py \
	tests/test_p21_xmp_and_p20_fixes.py \
	tests/test_p21_decide_runtime.py \
	tests/test_p21_120hz_and_ui_wiring.py \
	tests/test_p21_cli_e2e.py \
	tests/test_p22_warm_residency.py \
	tests/test_p22_mlx_batching_100arw.py \
	tests/test_p22_survey_live_wiring.py \
	tests/test_p22_bench_smoke_and_drawable.py \
	tests/test_p23_models_install.py \
	tests/test_p23_batch_and_engine_lock.py \
	tests/test_p23_app_warm_and_drain.py \
	tests/test_p23_theme_scrub_and_scopes.py \
	tests/test_p24_json_int_and_batch.py \
	tests/test_p24_residency_and_scrub_sync.py \
	tests/test_p24_shell_quoted_hints.py \
	tests/test_p24_survey_decisional_wiring.py \
	tests/test_p25_first_cull_determinism.py \
	tests/test_p25_survey_reliability.py \
	tests/test_p25_100arw_soak.py \
	tests/test_p25_survey_scrub_gate.py \
	tests/test_p26_scene_intel_ordering.py \
	tests/test_p26_survey_control_bar.py \
	tests/test_p28_decision_backend.py \
	tests/test_p28b_b1_platform_cmake.py \
	tests/test_p28b_b2_portable_io.py \
	tests/test_p28b_b3_uniforms_abi.py \
	tests/test_p28b_b4a_hip_p0.py \
	tests/test_p28b_b4b_hip_core.py \
	tests/test_p28b_b4c_hip_aux.py \
	tests/test_p28b_b5a_hip_engine.py \
	tests/test_p28b_b5b_linux_silicon.py \
	tests/test_p28b_b6a_linux_studio.py \
	tests/test_p28b_b6b_linux_cli.py \
	tests/test_p29_bilat_perf_parity.py \
	tests/test_p29_compact_cull_prompt.py \
	tests/test_p29_zerocopy_libraw.py \
	tests/test_p29b_cli_decision_backend.py \
	tests/test_p29c_bilat_15ms.py \
	tests/test_p30_m4_sol_fusion.py \
	tests/test_p30_hip_elf_spills.py \
	tests/test_p30_hip_sdma_tmu.py \
	tests/test_p31_hip_demosaic_pack.py \
	tests/test_p31_hip_spatial_sol.py \
	tests/test_p32_jev_assets_multimodal.py \
	tests/test_p33_hip_rcd_denoise.py \
	tests/test_p33_hip_spatial_parity.py \
	tests/test_p33_hip_toneequal_parity.py \
	tests/test_p33_m4_pack_scopes.py

PY_SUITES_AI := \
	bench/edit_contract.py \
	bench/test_p1_engine_correctness.py \
	bench/test_v030.py \
	bench/test_v060.py \
	bench/test_v070.py \
	bench/test_v071_visual_invariants.py \
	bench/test_skin_color_truth.py \
	bench/test_warmg_masks.py \
	bench/test_v090_ai_and_arw.py \
	bench/test_v091_stress_fixes.py \
	bench/test_v092_qa_polish.py \
	tests/test_p15_batch_ai_upscale.py \
	tests/test_p5_fieldtest_fixes.py \
	tests/test_p5b_residual_fixes.py \
	tests/test_p6_independent_blazingtable.py \
	tests/test_v093_field_polish.py \
	tests/test_v095_silicon_leap.py \
	tests/test_p16_warm_ai_coreml.py \
	tests/test_p16_tile_seams.py \
	tests/test_p17_heterogeneous_overlap.py \
	tests/test_p19_track_a_fpn_cache.py \
	tests/test_p20_sam31_metal_post.py

PY_SUITES := $(PY_SUITES_FAST) $(PY_SUITES_AI)

.PHONY: all build install install-app install-skill forbidden-libs privacy no-legacy-fallbacks parity audit native-smoke check-fast check-fast-no-build test bench-smoke package clean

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
	@if [ "$$(uname -s)" = "Darwin" ]; then scan='otool -L'; pat='$(FORBIDDEN)'; \
	else scan='ldd'; pat='$(FORBIDDEN_LINUX)'; fi; \
	missing=0; checked=0; \
	for b in "$(BUILD)/blazingtable" "$(APP)"; do \
	  if [ ! -f "$$b" ]; then echo "SKIP $$b (not built)"; missing=1; continue; fi; \
	  hits=$$($$scan "$$b" 2>/dev/null | grep -iE "$$pat" || true); \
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

# Docs/contract/repo-structure parity: AGENTS.md size + folder index, markdown links,
# version agreement, test wiring, no -ffast-math, no workstation paths in the binaries.
parity:
	@python3 scripts/check_repo_parity.py

audit: forbidden-libs privacy no-legacy-fallbacks parity

# CI-safe gate (no CoreML weights): build + audit + C++ Studio proofs + fast suites.
check-fast: build check-fast-no-build

# WHY: one CI build job owns the CLI smoke + Studio C++ proofs, so the sharded suite
# WHY: jobs download the binaries and never reconfigure or rebuild the tree.
native-smoke:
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

# Same gate without the build step, for CI jobs that already own the build artifact.
# WHY: SUITE_JOBS=1 keeps the original serial loop (and its contract pin in
# WHY: bench/test_v092_qa_polish.py M7) reachable without a shard flag.
check-fast-no-build: audit native-smoke
	@if [ "$(SUITE_JOBS)" = "1" ] && [ -z "$(strip $(SUITE_SHARD))" ]; then \
	  for s in $(PY_SUITES_FAST); do echo "== $$s"; python3 "$$s" || exit 1; done; \
	else \
	  python3 scripts/run_suites_parallel.py --jobs $(SUITE_JOBS) $(SUITE_SHARD_FLAG) --fail-fast -- $(PY_SUITES_FAST); \
	fi
	$(MAKE) bench-smoke

# Full local gate: check-fast plus every CoreML AI suite.
test: check-fast
	for s in $(PY_SUITES_AI); do echo "== $$s"; python3 "$$s" || exit 1; done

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

# WHY: REUSE_BUILD=1 packages the tree the gate just built instead of paying a second
# WHY: cold -DBLAZINGTABLE_NATIVE_CPU=OFF build into build-release/ (release.yml saves ~200 s).
PACKAGE_BUILD := $(if $(filter 1,$(REUSE_BUILD)),$(BUILD),$(BUILD)-release)

package:
	rm -rf dist/stage "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz"*
	@if [ "$(REUSE_BUILD)" = "1" ] && [ -f "$(PACKAGE_BUILD)/CMakeCache.txt" ]; then \
	  echo "REUSE_BUILD=1: packaging the existing $(PACKAGE_BUILD) tree"; \
	else \
	  echo "package: clean $(PACKAGE_BUILD) build (NATIVE=OFF)"; \
	  rm -rf "$(PACKAGE_BUILD)"; \
	  cmake -S . -B "$(PACKAGE_BUILD)" -DBLAZINGTABLE_NATIVE_CPU=OFF; \
	  cmake --build "$(PACKAGE_BUILD)" $(BUILD_JOBS); \
	fi
	cmake --install "$(PACKAGE_BUILD)" --prefix "$(CURDIR)/dist/stage"
	@mkdir -p dist
	tar -C dist/stage -czf "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz" .
	shasum -a 256 "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz" > "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz.sha256"
	cat "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz.sha256"

clean:
	rm -rf "$(BUILD)" "$(BUILD)-release" dist
