cmake_minimum_required(VERSION 3.25)
project(blazingtable VERSION 0.9.0 LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Native Apple Silicon M-series tuning (opt-in via -DBLAZINGTABLE_NATIVE_CPU=ON for local builds;
# portable Apple Silicon arm64 default for distributable bottles / release tarballs)
option(BLAZINGTABLE_NATIVE_CPU "Tune for host CPU (-mcpu=native)" OFF)
set(COMMON_FLAGS -O3 -ffast-math -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
if(BLAZINGTABLE_NATIVE_CPU)
  list(APPEND COMMON_FLAGS -mcpu=native)
else()
  list(APPEND COMMON_FLAGS -mcpu=apple-m1)
endif()

execute_process(
  COMMAND brew --prefix
  OUTPUT_VARIABLE HOMEBREW_PREFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT HOMEBREW_PREFIX)
  set(HOMEBREW_PREFIX "/opt/homebrew")
endif()

# Vendored upstream LibRaw 0.23+ (native Sony A7 V ARW 6.0 / compression 32766)
# Include BEFORE Homebrew headers so vendored <libraw/libraw.h> shadows any older keg.
add_subdirectory(third_party/libraw)
include_directories(BEFORE ${CMAKE_SOURCE_DIR}/third_party/libraw)

# Locate individual keg prefixes (Homebrew builds sandboxed formulas cleanly with these)
foreach(_pkg jpeg-turbo)
  execute_process(
    COMMAND brew --prefix ${_pkg}
    OUTPUT_VARIABLE _pkg_prefix
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(_pkg_prefix AND EXISTS "${_pkg_prefix}/include")
    include_directories("${_pkg_prefix}/include")
  endif()
  if(_pkg_prefix AND EXISTS "${_pkg_prefix}/lib")
    link_directories("${_pkg_prefix}/lib")
  endif()
endforeach()

include_directories(
  ${CMAKE_SOURCE_DIR}/src
  ${HOMEBREW_PREFIX}/include
)
link_directories(${HOMEBREW_PREFIX}/lib)

# Compile ALL Metal 4 compute kernels (spatial + P0 FP32 + AI FP32 + modern IOPs FP32) into spatial_kernels.metallib
set(METAL_SPATIAL_SRC ${CMAKE_SOURCE_DIR}/src/metal/spatial_kernels.metal)
set(METAL_P0_SRC      ${CMAKE_SOURCE_DIR}/src/metal/p0_fp32_kernels.metal)
set(METAL_AI_SRC      ${CMAKE_SOURCE_DIR}/src/metal/ai_fp32_kernels.metal)
set(METAL_MOD_SRC     ${CMAKE_SOURCE_DIR}/src/metal/modern_iops_fp32.metal)
set(METAL_XTRANS_SRC  ${CMAKE_SOURCE_DIR}/src/metal/xtrans_demosaic.metal)
set(METAL_SPATIAL_AIR ${CMAKE_BINARY_DIR}/spatial_kernels.air)
set(METAL_P0_AIR      ${CMAKE_BINARY_DIR}/p0_fp32_kernels.air)
set(METAL_AI_AIR      ${CMAKE_BINARY_DIR}/ai_fp32_kernels.air)
set(METAL_MOD_AIR     ${CMAKE_BINARY_DIR}/modern_iops_fp32.air)
set(METAL_XTRANS_AIR  ${CMAKE_BINARY_DIR}/xtrans_demosaic.air)
set(METAL_LIB         ${CMAKE_BINARY_DIR}/spatial_kernels.metallib)

add_custom_command(
  OUTPUT ${METAL_SPATIAL_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 -c ${METAL_SPATIAL_SRC} -o ${METAL_SPATIAL_AIR}
  DEPENDS ${METAL_SPATIAL_SRC}
  COMMENT "Compiling Metal compute kernels (spatial_kernels.metal)"
)

add_custom_command(
  OUTPUT ${METAL_P0_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 -c ${METAL_P0_SRC} -o ${METAL_P0_AIR}
  DEPENDS ${METAL_P0_SRC}
  COMMENT "Compiling Metal FP32 P0 kernels (p0_fp32_kernels.metal)"
)

add_custom_command(
  OUTPUT ${METAL_AI_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 -c ${METAL_AI_SRC} -o ${METAL_AI_AIR}
  DEPENDS ${METAL_AI_SRC}
  COMMENT "Compiling Metal FP32 AI kernels (ai_fp32_kernels.metal)"
)

add_custom_command(
  OUTPUT ${METAL_MOD_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 -c ${METAL_MOD_SRC} -o ${METAL_MOD_AIR}
  DEPENDS ${METAL_MOD_SRC}
  COMMENT "Compiling Metal FP32 Modern IOP kernels (modern_iops_fp32.metal)"
)

add_custom_command(
  OUTPUT ${METAL_XTRANS_AIR}
  COMMAND xcrun metal -O3 -std=metal3.2 -c ${METAL_XTRANS_SRC} -o ${METAL_XTRANS_AIR}
  DEPENDS ${METAL_XTRANS_SRC}
  COMMENT "Compiling Metal FP32 X-Trans demosaic kernel (xtrans_demosaic.metal)"
)

add_custom_command(
  OUTPUT ${METAL_LIB}
  COMMAND xcrun metallib ${METAL_SPATIAL_AIR} ${METAL_P0_AIR} ${METAL_AI_AIR} ${METAL_MOD_AIR} ${METAL_XTRANS_AIR} -o ${METAL_LIB}
  DEPENDS ${METAL_SPATIAL_AIR} ${METAL_P0_AIR} ${METAL_AI_AIR} ${METAL_MOD_AIR} ${METAL_XTRANS_AIR}
  COMMENT "Linking spatial_kernels.metallib"
)

add_custom_target(metal_shaders ALL DEPENDS ${METAL_LIB})

# Core Apple Silicon engine static library
add_library(blazingtable_core STATIC
  src/core/raw_loader.mm
  src/core/camera_profiles.cpp
  src/core/raster_mask_loader.mm
  src/core/dng_color.cpp
  src/core/module_catalog.cpp
  src/core/btgrade_codec.cpp
  src/core/json.h
  src/core/lut_loader.cpp
  src/core/daemon.mm
  src/core/scene_intel.mm
  src/studio/grade_graph.cpp
  src/studio/edit_ledger.cpp
  src/studio/studio_store.cpp
  src/studio/btgrade_boundary.cpp
  src/studio/studio_kernel.mm
  src/studio/studio_capi.mm
  src/metal/shader_fuser.mm
  src/metal/metal_engine.mm
  src/silicon/ane_engine.mm
  src/silicon/clip_bpe_tokenizer.cpp
  src/silicon/sam31_mask_engine.mm
  src/silicon/model_manager.mm
  src/silicon/neural_denoise_sr.mm
  src/silicon/media_export.mm
  src/bridge/bt_capi.mm
)
target_compile_options(blazingtable_core PRIVATE ${COMMON_FLAGS})
# DNG color calibration, built-in camera profiles & LUT parser/bakers run once per frame on CPU
# and rely on IEEE-754 NaN/Inf detection (`std::isfinite`, spline validation).
# Disable -ffast-math on these TUs so -ffinite-math-only cannot strip guards.
set_source_files_properties(src/core/dng_color.cpp src/core/camera_profiles.cpp PROPERTIES COMPILE_OPTIONS "-fno-fast-math")
# PUBLIC: every target that links the core (CLIs, app, tests) must report the SAME
# version, so the macro travels with the library.
target_compile_definitions(blazingtable_core PUBLIC BLAZINGTABLE_VERSION="${PROJECT_VERSION}")
add_dependencies(blazingtable_core metal_shaders)

set(APPLE_FRAMEWORKS
  "-framework Foundation"
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework MetalKit"
  "-framework CoreGraphics"
  "-framework ImageIO"
  "-framework CoreImage"
  "-framework CoreVideo"
  "-framework CoreML"
  "-framework Vision"
  "-framework Accelerate"
  "-framework UniformTypeIdentifiers"
  "-framework QuartzCore"
  "-framework AppKit"
)

target_link_libraries(blazingtable_core PUBLIC
  blazingtable_libraw
  turbojpeg
  z
  ${APPLE_FRAMEWORKS}
)

# ONE binary: `blazingtable` dispatches to render / batch / agent / cull / bench /
# models / schema / docs. Every adapter links the same core, so there is no second
# executable to install, ship or keep in sync.
add_executable(blazingtable
  src/cli/main.mm
  src/cli/render_cli.mm
  src/cli/batch_cli.mm
  src/cli/agent_cli.mm
  src/cli/bench_cli.mm
  src/cli/models_cli.mm
)
target_compile_options(blazingtable PRIVATE ${COMMON_FLAGS})
target_link_libraries(blazingtable PRIVATE blazingtable_core)

# Synthetic torture DNG generator (regression fixture for the decode/render gate)
add_executable(gen_torture_dng bench/gen_torture_dng.cpp)
target_compile_options(gen_torture_dng PRIVATE -O3)

add_executable(p1_bridge_probe bench/p1_bridge_probe.mm)
target_compile_options(p1_bridge_probe PRIVATE ${COMMON_FLAGS})
target_link_libraries(p1_bridge_probe PRIVATE blazingtable_core)

# Studio Kernel core proofs (hashes, ledger, store CAS, .btgrade boundary)
add_executable(test_studio_core bench/test_studio_core.cpp)
target_compile_options(test_studio_core PRIVATE ${COMMON_FLAGS})
set_source_files_properties(bench/test_studio_core.cpp PROPERTIES COMPILE_OPTIONS "-fno-fast-math")
target_link_libraries(test_studio_core PRIVATE blazingtable_core)

# Studio Kernel C ABI probe (proves the header is plain C/C++, and the ABI is a
# thin pass-through to the same kernel `blazingtable agent` uses)
add_executable(test_studio_capi bench/test_studio_capi.cpp)
target_compile_options(test_studio_capi PRIVATE ${COMMON_FLAGS})
target_link_libraries(test_studio_capi PRIVATE blazingtable_core)

# Live-drawable probe: ViewOptions must never alter a rendered drawable
add_executable(test_studio_drawable bench/test_studio_drawable.mm)
target_compile_options(test_studio_drawable PRIVATE ${COMMON_FLAGS})
target_link_libraries(test_studio_drawable PRIVATE blazingtable_core)

# Native Swift + MetalKit GUI + macOS .app bundle
set(APP_BIN    ${CMAKE_BINARY_DIR}/blazingtable-app)
set(APP_BUNDLE ${CMAKE_BINARY_DIR}/Blazingtable.app)
set(INFO_PLIST ${CMAKE_BINARY_DIR}/Info.plist)
configure_file(${CMAKE_SOURCE_DIR}/src/app/Info.plist.in ${INFO_PLIST} @ONLY)

# Every SwiftUI source under src/app/ (Canvas, Core incl. StudioKernelClient.swift,
# Prototypes, Theme, main.swift). CONFIGURE_DEPENDS re-globs when files are added.
file(GLOB_RECURSE APP_SWIFT_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/app/*.swift)
list(SORT APP_SWIFT_SOURCES)
set(APP_BRIDGING_HEADER ${CMAKE_SOURCE_DIR}/src/bridge/bt_desktop_bridging.h)

add_custom_command(
  OUTPUT ${APP_BIN} ${APP_BUNDLE}/Contents/MacOS/Blazingtable
  COMMAND swiftc -O -swift-version 6
    -I ${CMAKE_SOURCE_DIR}/src
    -import-objc-header ${APP_BRIDGING_HEADER}
    ${APP_SWIFT_SOURCES}
    ${CMAKE_BINARY_DIR}/libblazingtable_core.a
    ${CMAKE_BINARY_DIR}/third_party/libraw/libblazingtable_libraw.a
    -L${HOMEBREW_PREFIX}/lib -lturbojpeg -lz -lc++
    -framework Foundation -framework Metal -framework MetalPerformanceShaders
    -framework MetalKit -framework CoreGraphics -framework ImageIO
    -framework CoreImage -framework CoreVideo -framework CoreML
    -framework Vision -framework Accelerate -framework UniformTypeIdentifiers
    -framework QuartzCore -framework AppKit -framework SwiftUI
    -o ${APP_BIN}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${APP_BUNDLE}/Contents/MacOS ${APP_BUNDLE}/Contents/Resources
  COMMAND ${CMAKE_COMMAND} -E copy ${APP_BIN} ${APP_BUNDLE}/Contents/MacOS/Blazingtable
  COMMAND ${CMAKE_COMMAND} -E copy ${INFO_PLIST} ${APP_BUNDLE}/Contents/Info.plist
  COMMAND ${CMAKE_COMMAND} -E copy ${METAL_LIB} ${APP_BUNDLE}/Contents/Resources/spatial_kernels.metallib
  DEPENDS blazingtable_core blazingtable_libraw metal_shaders ${APP_SWIFT_SOURCES} ${APP_BRIDGING_HEADER} ${CMAKE_SOURCE_DIR}/src/bridge/bt_capi.h ${CMAKE_SOURCE_DIR}/src/studio/studio_capi.h ${INFO_PLIST}
  COMMENT "Building native Swift + MetalKit Blazingtable.app bundle"
)
add_custom_target(blazingtable-app-target ALL DEPENDS ${APP_BIN} ${APP_BUNDLE}/Contents/MacOS/Blazingtable)

# Standard install layout (Homebrew & tarball ready)
include(GNUInstallDirs)
install(TARGETS blazingtable
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(PROGRAMS ${APP_BIN}
  DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(FILES ${METAL_LIB}
  DESTINATION ${CMAKE_INSTALL_DATADIR}/blazingtable
)
install(DIRECTORY ${APP_BUNDLE}
  DESTINATION ${CMAKE_INSTALL_DATADIR}/blazingtable
  USE_SOURCE_PERMISSIONS
)
