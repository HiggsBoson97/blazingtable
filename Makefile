VERSION := $(shell awk '/project.*VERSION/{for(i=1;i<=NF;i++)if($$i=="VERSION"){print $$(i+1);exit}}' CMakeLists.txt)
PREFIX  ?= $(HOME)/.local
APP_DIR ?= /Applications
BUILD   ?= build
NATIVE  ?= ON

.PHONY: all build install install-app install-skill test audit package clean

all: build

build:
	cmake -S . -B $(BUILD) -G Ninja -DBLAZINGTABLE_NATIVE_CPU=$(NATIVE)
	cmake --build $(BUILD)

install: build
	cmake --install $(BUILD) --prefix "$(PREFIX)"
	@echo "Installed blazingtable $(VERSION) to $(PREFIX)/bin"

install-app: build
	rm -rf "$(APP_DIR)/Blazingtable.app"
	cp -R "$(BUILD)/Blazingtable.app" "$(APP_DIR)/Blazingtable.app"
	@echo "Installed $(APP_DIR)/Blazingtable.app"

install-skill:
	mkdir -p "$(HOME)/.empryo/skills"
	rm -rf "$(HOME)/.empryo/skills/blazingtable-cli" "$(HOME)/.empryo/skills/blazingtable-studio"
	cp -R "skills/blazingtable-cli" "$(HOME)/.empryo/skills/blazingtable-cli"
	cp -R "skills/blazingtable-studio" "$(HOME)/.empryo/skills/blazingtable-studio"
	@echo "Installed skills to $(HOME)/.empryo/skills/blazingtable-cli and $(HOME)/.empryo/skills/blazingtable-studio"

audit: build
	@for b in blazingtable Blazingtable.app/Contents/MacOS/Blazingtable; do \
	  if [ ! -f "$(BUILD)/$$b" ]; then echo "SKIP $$b (not built)"; continue; fi; \
	  hits=$$(otool -L "$(BUILD)/$$b" | grep -iE 'gtk|gdk|cairo|pango|glib|X11|OpenGL|OpenCL|onnx|lensfun|gphoto|flickcurl|colord' || true); \
	  if [ -n "$$hits" ]; then echo "FAIL $$b: $$hits"; exit 1; else echo "PASS $$b: 0 forbidden libraries"; fi; \
	done

test: audit
	./$(BUILD)/blazingtable-cli --version
	./$(BUILD)/blazingtable-cli --list-ai-models
	python3 bench/test_v020.py
	python3 bench/test_v030.py
	python3 bench/test_oracle_matrix.py
	python3 bench/test_v050.py
	python3 bench/test_v060.py
	python3 bench/test_v070.py
	python3 bench/test_v071_visual_invariants.py
	python3 bench/test_p1_engine_correctness.py
	python3 bench/test_p1b_rendering_parity.py
	./$(BUILD)/test_studio_core
	python3 tests/test_p5_track1b.py
	python3 tests/test_p5_fieldtest_fixes.py
	python3 tests/test_p5b_residual_fixes.py
	./$(BUILD)/blazingtable-studio --version
	./$(BUILD)/gen_torture_dng /tmp/bt_capi_probe.dng 320 240
	rm -rf /tmp/bt_capi_store && ./$(BUILD)/test_studio_capi /tmp/bt_capi_store /tmp/bt_capi_probe.dng
	rm -rf /tmp/bt_draw_store && ./$(BUILD)/test_studio_drawable /tmp/bt_draw_store /tmp/bt_capi_probe.dng
	rm -rf /tmp/bt_capi_store /tmp/bt_draw_store /tmp/bt_capi_probe.dng
	python3 bench/test_p2_studio_kernel.py
	./$(BUILD)/gen_torture_dng /tmp/bt_make_test.dng 6000 4000
	./$(BUILD)/blazingtable-bench /tmp/bt_make_test.dng bench/stacks/torture_multi_tier.xmp /tmp 15
	rm -f /tmp/bt_make_test.dng

package:
	cmake -S . -B $(BUILD)-release -G Ninja -DBLAZINGTABLE_NATIVE_CPU=OFF
	cmake --build $(BUILD)-release
	rm -rf dist/stage dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz*
	cmake --install $(BUILD)-release --prefix "$(CURDIR)/dist/stage"
	mkdir -p dist
	tar -C dist/stage -czf "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz" .
	shasum -a 256 "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz" > "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz.sha256"
	cat "dist/blazingtable-v$(VERSION)-macos-arm64.tar.gz.sha256"

clean:
	rm -rf $(BUILD) $(BUILD)-release dist
